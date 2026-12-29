"""A small RAG tool that answers questions about the PDFs in data/.

Built one step at a time. Steps so far: loading, chunking, embeddings and the index,
retrieval and the prompt, and the answer from Claude.
"""

import argparse
import csv
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import sys
import textwrap

import anthropic
import faiss
import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pypdf import PdfReader

# Folder that holds the PDFs.
DATA_FOLDER = "data"

# Embedding model (runs locally, free).
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Claude model that writes the answer, and the longest answer it may write (in tokens).
ANSWER_MODEL = "claude-haiku-5-5"
ANSWER_MAX_TOKENS = 500

# Where the index is saved between runs.
INDEX_FOLDER = ".rag_index"
INDEX_FILE = os.path.join(INDEX_FOLDER, "index.faiss")
CHUNKS_FILE = os.path.join(INDEX_FOLDER, "chunks.json")
FINGERPRINT_FILE = os.path.join(INDEX_FOLDER, "fingerprint.txt")

# Chunking settings, in characters.
CHUNK_SIZE = 500     # longest a chunk's text may be (not counting its "title, page" line)
CHUNK_OVERLAP = 50   # about this much text is repeated between neighbouring chunks

# Readable titles for each PDF file name.
# Any PDF not listed here falls back to its file name.
TITLES = {
    "2603.11006v2.pdf": "Layered Performance Analysis of TLS 1.3 Handshakes",
    "main (2).pdf": "Post-Quantum TLS 1.3 on Slow and Lossy Networks",
    "paper_revised.pdf": "Portfolio Optimization of Indian Equities and Cryptocurrencies",
}

# pypdf prints noisy font warnings for some PDFs; hide everything below errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def clean_text(text):
    """Lightly clean the text of one page."""
    # Rejoin words split by a hyphen at the end of a line: "infor-\nmation" -> "information".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse runs of spaces and tabs into a single space.
    text = re.sub(r"[ \t]+", " ", text)
    # Remove spaces left at the start or end of each line.
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def load_documents(folder):
    """Read every PDF in `folder`, one page at a time.

    Returns a list of pages. Each page is a dict:
      {"source": file name, "title": readable title,
       "page": page number starting at 1, "text": cleaned page text}
    """
    pages = []

    # sorted() so the files are always read in the same order.
    for file_name in sorted(os.listdir(folder)):
        if not file_name.lower().endswith(".pdf"):
            continue

        title = TITLES.get(file_name, file_name)
        reader = PdfReader(os.path.join(folder, file_name))

        # enumerate(..., start=1) gives human page numbers: 1, 2, 3, ...
        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text()

            # extract_text() can return None (or only whitespace), e.g. for scanned images.
            if not raw_text or not raw_text.strip():
                print(f"Warning: no text on {file_name} page {page_number}, skipping it.")
                continue

            pages.append({
                "source": file_name,
                "title": title,
                "page": page_number,
                "text": clean_text(raw_text),
            })

    return pages


def find_cut(text, start, end):
    """Choose where to end a chunk that starts at `start` and may go up to `end`.

    Preference order: a paragraph break, then the end of a sentence, then a space.
    Paragraph and sentence cuts must be at least halfway into the chunk, so we
    don't make tiny chunks just because a paragraph ended early.
    Returns the position to cut at (the chunk is text[start:cut]).
    """
    halfway = start + (end - start) // 2

    # 1. Paragraph break: a blank line ("\n\n").
    cut = text.rfind("\n\n", halfway, end)
    if cut != -1:
        return cut

    # 2. End of a sentence: ".", "!" or "?" followed by whitespace.
    #    We look up to end + 1 so the whitespace right after the window counts.
    last_sentence_end = -1
    for match in re.finditer(r"[.!?]\s", text[halfway:end + 1]):
        last_sentence_end = halfway + match.start() + 1  # cut just after the punctuation
    if last_sentence_end != -1:
        return last_sentence_end

    # 3. Any whitespace (space or line break), so we never cut inside a word.
    for i in range(end, start, -1):
        if text[i].isspace():
            return i

    # 4. No whitespace at all (one huge "word"): we have no choice but to cut here.
    return end


def split_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split one page's text into pieces of up to chunk_size characters, with overlap."""
    pieces = []
    start = 0

    while start < len(text):
        # The last piece: everything that is left fits.
        if start + chunk_size >= len(text):
            pieces.append(text[start:].strip())
            break

        cut = find_cut(text, start, start + chunk_size)
        pieces.append(text[start:cut].strip())

        # Start the next piece chunk_overlap characters before the cut,
        # so neighbouring pieces share a little text.
        next_start = cut - chunk_overlap
        if next_start <= start:
            next_start = cut  # piece was too short to overlap; just continue after it

        # Don't start in the middle of a word: move forward to the next word.
        if next_start > 0 and not text[next_start - 1].isspace():
            space = re.search(r"\s", text[next_start:cut])
            next_start = next_start + space.start() + 1 if space else cut

        # Skip any whitespace at the start of the next piece.
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1

        start = next_start

    # Drop any empty pieces (e.g. a page that was only whitespace in places).
    return [p for p in pieces if p]


def make_chunks(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split every page into chunks. A chunk never spans two pages.

    Each chunk is a dict:
      {"id": position in the list, "source", "title", "page", "text"}
    The text starts with a line like "FMLA Employee Guide, page 5", so the
    title and page number are part of what gets embedded later.
    """
    chunks = []
    for page in pages:
        for piece in split_text(page["text"], chunk_size, chunk_overlap):
            chunks.append({
                "id": len(chunks),
                "source": page["source"],
                "title": page["title"],
                "page": page["page"],
                "text": f"{page['title']}, page {page['page']}\n{piece}",
            })
    return chunks


def show_chunks(chunks, chunk_size, chunk_overlap, show_samples=True):
    """Print chunk counts per file and in total, chunk lengths, and three samples.

    With show_samples=False only the summary is printed (used together with --find).
    """
    print(f"Chunk size {chunk_size}, overlap {chunk_overlap}")
    counts = {}
    for c in chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    for source, count in counts.items():
        print(f"  {source}: {count} chunks")

    lengths = [len(c["text"]) for c in chunks]
    average = sum(lengths) / len(lengths)
    # One summary line, easy to compare between runs with different sizes.
    print(f"Total: {len(chunks)} chunks | shortest {min(lengths)} | "
          f"longest {max(lengths)} | average {average:.0f} characters")
    print("(Lengths include the 'title, page' line at the top of each chunk.)")

    if not show_samples:
        return

    # Three samples spread across the list: first, middle, last.
    for i in [0, len(chunks) // 2, len(chunks) - 1]:
        c = chunks[i]
        print(f"\n=== Chunk {c['id']} ({c['source']}, page {c['page']}, {len(c['text'])} chars) ===")
        print(c["text"])


def find_chunks(chunks, words):
    """Print every chunk that contains `words` as exact words, ignoring case.

    "Exact words" means "loss" matches "loss" but not "lossy".
    Only the page text is searched, not the "title, page" line at the top,
    so a word from a title doesn't match every chunk of that file.
    Any whitespace between the words matches, so a phrase split across
    two lines is still found.
    """
    # Build a pattern like  \bpacket\s+loss\b  from "packet loss".
    parts = [re.escape(w) for w in words.split()]
    pattern = re.compile(r"\b" + r"\s+".join(parts) + r"\b", re.IGNORECASE)

    matches = 0
    print(f'\nChunks containing "{words}":')
    for c in chunks:
        body = c["text"].split("\n", 1)[1]  # drop the "title, page" line
        if pattern.search(body):
            matches += 1
            preview = " ".join(body.split())[:150]  # one line, first 150 characters
            print(f"  [{c['id']}] {c['source']}, page {c['page']}: {preview}")
    print(f"{matches} matching chunks")


# The embedding model is loaded once, the first time embed() needs it.
# (Loading it takes a moment, and the first run downloads it.)
_model = None


def embed(texts):
    """Turn a list of texts into vectors: a float32 numpy array, one row per text.

    Every row is normalised to length 1, so the distance between two rows
    tells us how similar the two texts are.
    """
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=EMBED_MODEL)

    # fastembed returns one vector per text; stack them into one 2-D array.
    vectors = np.array(list(_model.embed(texts)), dtype="float32")
    faiss.normalize_L2(vectors)  # changes the array in place
    return vectors


def make_fingerprint(chunk_size, chunk_overlap):
    """A hash of everything the index depends on.

    If any of these change, the saved index is out of date:
    the PDF files' names and contents, their titles (they are part of each
    chunk's text), the model name, the chunk size and the overlap.
    """
    h = hashlib.sha256()
    for file_name in sorted(os.listdir(DATA_FOLDER)):
        if file_name.lower().endswith(".pdf"):
            h.update(file_name.encode())
            h.update(TITLES.get(file_name, file_name).encode())
            with open(os.path.join(DATA_FOLDER, file_name), "rb") as f:
                h.update(f.read())
    h.update(f"{EMBED_MODEL}|{chunk_size}|{chunk_overlap}".encode())
    return h.hexdigest()


def build_or_load_index(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, rebuild=False):
    """Return (index, chunks): load the saved index if it is up to date, otherwise build it."""
    fingerprint = make_fingerprint(chunk_size, chunk_overlap)

    # 1. Try loading: only if not forced to rebuild and the fingerprint matches.
    if not rebuild and os.path.exists(FINGERPRINT_FILE):
        with open(FINGERPRINT_FILE) as f:
            saved_fingerprint = f.read().strip()
        if saved_fingerprint == fingerprint:
            index = faiss.read_index(INDEX_FILE)
            with open(CHUNKS_FILE) as f:
                chunks = json.load(f)
            return index, chunks

    # 2. Build: load pages, chunk them, embed every chunk, put the vectors in an index.
    pages = load_documents(DATA_FOLDER)
    chunks = make_chunks(pages, chunk_size, chunk_overlap)
    print(f"[indexing] {len(pages)} pages -> {len(chunks)} chunks")

    vectors = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatL2(vectors.shape[1])  # shape[1] = vector length (384 for this model)
    index.add(vectors)  # row i of the index is chunks[i]

    # 3. Save. The fingerprint is written last, so a half-finished save
    #    never looks up to date on the next run.
    os.makedirs(INDEX_FOLDER, exist_ok=True)
    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "w") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    with open(FINGERPRINT_FILE, "w") as f:
        f.write(fingerprint)

    return index, chunks


def chunk_body(chunk):
    """A chunk's text without its first "title, page" line."""
    return chunk["text"].split("\n", 1)[1]


def retrieve(question, index, chunks, k):
    """Find the k chunks closest in meaning to `question`, best first.

    Returns a list of {"score": similarity, "chunk": the chunk dict}.
    """
    query_vector = embed([question])  # same embed() as the chunks, so they are comparable
    distances, ids = index.search(query_vector, k)  # FAISS returns them closest first

    results = []
    for distance, i in zip(distances[0], ids[0]):
        if i == -1:
            continue  # FAISS uses -1 when k is larger than the number of chunks
        # IndexFlatL2 gives the squared distance. For length-1 vectors that is
        # between 0 (same direction) and 4 (opposite), and 1 - distance/2 is the
        # cosine similarity: 1 = same meaning, 0 = unrelated.
        score = float(1 - distance / 2)
        results.append({"score": score, "chunk": chunks[i]})
    return results


def show_similar(index, chunks, text, k=3):
    """Print the k chunks closest to `text`, with a similarity score."""
    print(f'Chunks most similar to "{text}":')
    for r in retrieve(text, index, chunks, k):
        c = r["chunk"]
        preview = " ".join(chunk_body(c).split())[:150]
        print(f"\n  score {r['score']:.3f} | {c['title']}, page {c['page']} (chunk {c['id']})")
        print(f"  {preview}")


# The exact reply we want when the documents don't contain the answer.
NO_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using only the passages provided in the user's message.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After every fact, cite the passage it came from by putting that passage's cite label in square brackets, for example [FMLA Employee Guide, p. 5].
- If the passages do not contain the answer, reply with exactly this sentence and nothing else:
{NO_ANSWER}"""


def build_prompt(question, results):
    """Return (system_prompt, user_message) for the question and retrieved chunks."""
    passages = []
    for r in results:
        c = r["chunk"]
        label = f"{c['title']}, p. {c['page']}"  # the label Claude should cite
        passages.append(f'<passage cite="{label}">\n{chunk_body(c)}\n</passage>')

    user_message = "\n\n".join(passages) + f"\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user_message


def fail(message):
    """Print a short error message and stop the program."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


# The API client is created once, the first time call_claude() needs it.
_client = None


def call_claude(system_prompt, user_message, max_tokens):
    """Send one message to Claude and return (text, response).

    Used both for answers and for grading answers in --test.
    If the API call fails, prints a short error and exits.
    """
    global _client
    try:
        if _client is None:
            # Put ANTHROPIC_API_KEY from .env into the environment, where the
            # anthropic library looks for it. The key itself is never printed.
            load_dotenv()
            _client = anthropic.Anthropic()
        response = _client.messages.create(
            model=ANSWER_MODEL,
            max_tokens=max_tokens,
            # No thinking: the model answers straight away, so thinking
            # can't use up max_tokens. (No temperature: this model rejects it.)
            thinking={"type": "disabled"},
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
    # Most specific errors first. The messages never include the key.
    except anthropic.AuthenticationError:
        fail("the API key was rejected. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.PermissionDeniedError:
        fail("this API key isn't allowed to use this model.")
    except anthropic.NotFoundError:
        fail(f"model {ANSWER_MODEL} was not found.")
    except anthropic.RateLimitError:
        fail("rate limited by the API, even after retrying. Try again in a minute.")
    except anthropic.BadRequestError as e:
        fail(f"the API rejected the request: {e.message}")
    except anthropic.APIStatusError as e:
        fail(f"the API returned an error (status {e.status_code}). Try again later.")
    except anthropic.APIConnectionError:
        fail("could not reach the API. Check your internet connection.")
    except anthropic.AnthropicError:
        # Raised before any request is sent, e.g. when no API key is set at all.
        fail("no API key found. Add ANTHROPIC_API_KEY to .env in this folder.")

    if response.stop_reason == "refusal":
        fail("the model declined to answer this question.")

    # The reply is a list of content blocks; join the text ones.
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return text, response


def answer(question, results):
    """Send the question and retrieved chunks to Claude.

    Returns (answer_text, usage). usage has .input_tokens and .output_tokens.
    If the API call fails, prints a short error and exits.
    """
    system_prompt, user_message = build_prompt(question, results)
    text, response = call_claude(system_prompt, user_message, ANSWER_MAX_TOKENS)

    # Make it visible when the answer was cut off by max_tokens.
    if response.stop_reason == "max_tokens":
        text += f"\n\n(Answer cut off at {ANSWER_MAX_TOKENS} tokens.)"

    return text, response.usage


# ---------- Testing with questions.csv ----------

TEST_FILE = "questions.csv"

JUDGE_PROMPT = """You check answers from a question-answering system.
You get a question, the expected answer, and the system's answer.
Reply with exactly one word:
yes - if the system's answer is correct: it agrees with the expected answer on the facts the question asks for (extra detail, different wording and citations in square brackets are fine)
no - otherwise"""


def judge(question, expected, given):
    """Ask Claude whether `given` is a correct answer, compared with `expected`.

    Returns "yes", "no", or "?" if the reply was neither.
    """
    user_message = (f"Question: {question}\n\n"
                    f"Expected answer: {expected}\n\n"
                    f"System's answer: {given}")
    text, _ = call_claude(JUDGE_PROMPT, user_message, max_tokens=5)
    word = text.strip().strip(".!").lower()
    return word if word in ("yes", "no") else "?"


def normalise_answer(text):
    """Strip spaces at the ends and turn curly apostrophes into straight ones."""
    return text.strip().replace("\u2019", "'").replace("\u2018", "'")


def normalise_source(name):
    """Make a file name comparable with the ones in questions.csv.

    Lower-cases it, drops ".pdf", and drops a trailing copy number such as
    " 1" or " (2)" that a browser adds to a downloaded copy. So
    "main 2.pdf" and "main (2).pdf" both become "main", and
    "2603.11006v2 1.pdf" becomes "2603.11006v2".
    """
    name = name.strip().lower()
    if name.endswith(".pdf"):
        name = name[:-4]
    return re.sub(r"\s+\(?\d+\)?$", "", name)


def print_side_by_side(left_title, left, right_title, right):
    """Print two texts as two columns, wrapped to fit the terminal."""
    total = shutil.get_terminal_size((120, 20)).columns
    width = max(30, min(70, (total - 5) // 2))  # each column's width
    left_lines = textwrap.wrap(left, width) or [""]
    right_lines = textwrap.wrap(right, width) or [""]

    print(f"  {left_title:<{width}} | {right_title}")
    print(f"  {'-' * width} | {'-' * width}")
    for l, r in itertools.zip_longest(left_lines, right_lines, fillvalue=""):
        print(f"  {l:<{width}} | {r}")


def run_tests(index, chunks, k, retrieve_only):
    """Run every question in questions.csv and print the results.

    For each row: did the expected page appear in the top k chunks? Then,
    unless retrieve_only, Claude's answer next to the expected answer, and a
    yes/no from Claude judging whether the answer is correct. Rows whose
    expected answer is the "I don't know" sentence pass only on an exact match.
    """
    # utf-8-sig also reads a file saved by Excel (which adds a hidden mark at the start).
    with open(TEST_FILE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Warn about sources in the CSV that only match a file after normalising.
    file_names = {c["source"] for c in chunks}
    for source in sorted({r["source"].strip() for r in rows if r["source"].strip()}):
        if source not in file_names:
            matches = [f for f in file_names if normalise_source(f) == normalise_source(source)]
            if matches:
                print(f'Note: "{source}" in {TEST_FILE} is matched to the file "{matches[0]}".')
            else:
                print(f'Warning: "{source}" in {TEST_FILE} matches no file in {DATA_FOLDER}/.')

    retrieval_hits = retrieval_total = 0
    idk_passes = idk_total = 0
    judged_yes = judged_total = 0

    for number, row in enumerate(rows, start=1):
        question = row["question"].strip()
        expected = row["expected"].strip()
        source = row["source"].strip()
        page = row["page"].strip()

        print(f"\n===== [{number}/{len(rows)}] {question}")
        results = retrieve(question, index, chunks, k)

        # Retrieval check: is a chunk from the expected file and page in the top k?
        if source and page:
            retrieval_total += 1
            ranks = [rank for rank, r in enumerate(results, start=1)
                     if normalise_source(r["chunk"]["source"]) == normalise_source(source)
                     and str(r["chunk"]["page"]) == page]
            if ranks:
                retrieval_hits += 1
                print(f"  Retrieval: yes (expected {source} p. {page}, found at rank {ranks[0]})")
            else:
                found = ", ".join(f"{r['chunk']['source']} p. {r['chunk']['page']}" for r in results)
                print(f"  Retrieval: no  (expected {source} p. {page}; got {found})")
        else:
            print("  Retrieval: n/a (no expected source and page)")

        if retrieve_only:
            continue

        given, _ = answer(question, results)
        print_side_by_side("ANSWER", given, "EXPECTED", expected)

        verdict = judge(question, expected, given)
        judged_total += 1
        judged_yes += verdict == "yes"
        print(f"  LLM judge: {verdict}")

        # "I don't know" rows: pass only on an exact match. Other rows: judged by you.
        if normalise_answer(expected) == normalise_answer(NO_ANSWER):
            idk_total += 1
            passed = normalise_answer(given) == normalise_answer(NO_ANSWER)
            idk_passes += passed
            print(f"  Pass: {'yes' if passed else 'no'} (exact \"I don't know\" sentence)")

    # Summary.
    print("\n===== Summary")
    print(f"  Questions: {len(rows)}, k = {k}")
    if retrieval_total:
        print(f"  Retrieval: expected page in top {k} for {retrieval_hits}/{retrieval_total} "
              f"({100 * retrieval_hits / retrieval_total:.0f}%)")
    if not retrieve_only:
        print(f"  \"I don't know\" rows passed: {idk_passes}/{idk_total}")
        print(f"  LLM judge said yes: {judged_yes}/{judged_total} (a hint only; check the answers yourself)")


def show_retrieved(results, system_prompt, user_message):
    """Print the retrieved chunks, then the full prompt (for --retrieve-only)."""
    print("Retrieved chunks:")
    for rank, r in enumerate(results, start=1):
        c = r["chunk"]
        preview = " ".join(chunk_body(c).split())[:200]
        print(f"\n  #{rank}  score {r['score']:.3f} | {c['title']}, page {c['page']}")
        print(f"  {preview}")

    print("\n========== SYSTEM PROMPT ==========")
    print(system_prompt)
    print("\n========== USER MESSAGE ==========")
    print(user_message)


def show_docs(pages):
    """For each file, print its page count and total characters."""
    # Add up pages and characters per file.
    stats = {}
    for p in pages:
        if p["source"] not in stats:
            stats[p["source"]] = {"title": p["title"], "pages": 0, "chars": 0}
        stats[p["source"]]["pages"] += 1
        stats[p["source"]]["chars"] += len(p["text"])

    for source, s in stats.items():
        print(f"{source}  ({s['title']})")
        print(f"  pages: {s['pages']}   characters: {s['chars']}")
    print(f"Total: {len(stats)} files, {len(pages)} pages")


def peek(pages, file_name, page_number):
    """Print the full cleaned text of one page."""
    for p in pages:
        if p["source"] == file_name and p["page"] == page_number:
            print(f"--- {p['title']} ({p['source']}), page {p['page']} ---")
            print(p["text"])
            return
    print(f"No text found for {file_name} page {page_number}.")


def main():
    parser = argparse.ArgumentParser(description="RAG over the PDFs in data/.")
    parser.add_argument("question", nargs="?",
                        help="the question to answer (optional, so the other options work without one)")
    parser.add_argument("--k", type=int, default=4,
                        help="how many chunks to retrieve for a question (default 4)")
    parser.add_argument("--retrieve-only", action="store_true",
                        help="print the retrieved chunks and the full prompt, without calling Claude")
    parser.add_argument("--show-docs", action="store_true",
                        help="print page count and total characters for each PDF")
    parser.add_argument("--peek", nargs=2, metavar=("FILE", "PAGE"),
                        help="print the cleaned text of one page, e.g. --peek paper_revised.pdf 1")
    parser.add_argument("--show-chunks", action="store_true",
                        help="print chunk counts, chunk lengths and three sample chunks")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help=f"chunk size in characters for this run (default {CHUNK_SIZE})")
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP,
                        help=f"overlap in characters for this run (default {CHUNK_OVERLAP})")
    parser.add_argument("--find", metavar="WORDS",
                        help='list the chunks containing these exact words, e.g. --find "packet loss"')
    parser.add_argument("--similar", metavar="TEXT",
                        help='print the 3 chunks closest in meaning to TEXT')
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the index even if the saved one is up to date")
    parser.add_argument("--test", action="store_true",
                        help=f"run every question in {TEST_FILE}; with --retrieve-only, check retrieval only")
    args = parser.parse_args()

    # Check the size options make sense before doing any work.
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--overlap must be 0 or more, and smaller than --chunk-size")
    if args.find is not None and not args.find.strip():
        parser.error("--find needs at least one word")
    if args.similar is not None and not args.similar.strip():
        parser.error("--similar needs some text")
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.question is not None and not args.question.strip():
        parser.error("the question is empty")
    if args.retrieve_only and not (args.question or args.test):
        parser.error("--retrieve-only needs a question or --test")
    if args.test and args.question:
        parser.error(f"--test uses the questions in {TEST_FILE}; don't also give a question")

    # A question, --test, --similar and --rebuild use the index
    # (built or loaded with this run's chunk size and overlap).
    if args.question or args.test or args.similar or args.rebuild:
        index, chunks = build_or_load_index(args.chunk_size, args.overlap, args.rebuild)
        if args.test:
            run_tests(index, chunks, args.k, args.retrieve_only)
        if args.similar:
            show_similar(index, chunks, args.similar)
        if args.question:
            results = retrieve(args.question, index, chunks, args.k)
            if args.retrieve_only:
                # Show what would be sent, and stop before any API call.
                system_prompt, user_message = build_prompt(args.question, results)
                show_retrieved(results, system_prompt, user_message)
            else:
                text, usage = answer(args.question, results)
                print(text)
                print(f"\n[tokens] input {usage.input_tokens}, output {usage.output_tokens}")
        return

    pages = load_documents(DATA_FOLDER)

    if args.show_docs:
        show_docs(pages)
    elif args.peek:
        file_name, page_text = args.peek
        if not page_text.isdigit():
            parser.error("PAGE must be a whole number, starting at 1")
        peek(pages, file_name, int(page_text))
    elif args.show_chunks or args.find:
        # --show-chunks and --find can be used together, with the size options.
        chunks = make_chunks(pages, args.chunk_size, args.overlap)
        if args.show_chunks:
            # With --find, show only the summary, not the three sample chunks.
            show_chunks(chunks, args.chunk_size, args.overlap,
                        show_samples=args.find is None)
        if args.find:
            find_chunks(chunks, args.find)
    else:
        print(f"Loaded {len(pages)} pages. Try --show-docs, --show-chunks, "
              f"--find WORDS or --peek FILE PAGE.")


if __name__ == "__main__":
    main()
