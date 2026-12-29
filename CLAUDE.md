# RAG learning project

A small RAG (retrieval-augmented generation) tool, built one step at a time as a learning project.

## Goal

`rag.py` answers questions about the PDFs in `data/`.
- Every fact in an answer cites the document and page it came from.
- When the answer isn't in the documents, it replies exactly:
  `I don't know based on the provided documents.`

## Environment

- Python 3.10 or newer.
- Run from this folder, using the virtual environment in this folder (`.venv`).
- Commands should use `.venv/bin/python` (or activate `.venv` first).

## Structure

One file, `rag.py`, built from small functions added step by step. Settings are constants at the top of the file.

Loading and indexing:
1. `load_documents`: read the PDFs in `data/` page by page, keeping file name, title (from `TITLES`) and page number
2. `make_chunks`: split each page into chunks (`CHUNK_SIZE` 500, `CHUNK_OVERLAP` 50 characters); a chunk never spans two pages and starts with a "title, page N" line
3. `embed`: turn text into normalised vectors
4. `build_or_load_index`: build the FAISS index in `.rag_index/`, or load it if its fingerprint (PDFs, titles, model, chunk size, overlap) still matches

Retrieval:
5. `search`: vector search, the k closest chunks
6. `bm25_scores` and `hybrid_search`: BM25 keyword search (written by hand, no library), merged with vector search by Reciprocal Rank Fusion (`RRF_K` 60)
7. `decompose`: ask Claude to split a question into up to 3 sub-queries (`DECOMPOSE_PROMPT`)
8. `search_many`: search each query and merge the lists, taking turns
9. `rerank`: reorder candidates with the cross-encoder reranker
10. `retrieve`: puts it together: search (vector or hybrid, one or more queries), take the top `RERANK_CANDIDATES` (20) per query, rerank against the original question, keep the top k

Answering:
11. `build_prompt`: put the question and retrieved chunks (as `<passage cite="Title, p. N">`) into a prompt with `SYSTEM_PROMPT`
12. `call_claude`: one API call with error handling, shared by the answer, decomposition and the judge
13. `answer`: send the prompt to Claude and return the cited answer

Testing and tools:
14. `run_tests` and `judge`: the `--test` evaluation on `questions.csv` (see below)
15. `main()`: command-line entry point using `argparse`

## Defaults and flags

With no flags, a question uses **vector search + reranker, no decomposition, k = 6**.
- `--hybrid`: vector search + BM25 (the best setup in testing, but not the default)
- `--no-rerank`: skip the reranker
- `--decompose`: split the question into sub-queries first (calls Claude, even with `--retrieve-only`)
- `--k N`: number of chunks sent to Claude (default 6)
- `--retrieve-only`: show the retrieved chunks and prompt without the answer call
- Inspection: `--show-docs`, `--peek FILE PAGE`, `--show-chunks`, `--find WORDS`, `--similar TEXT`, `--chunk-size`, `--overlap`, `--rebuild`

## Testing

- `--test` runs every row of `questions.csv` (columns question, expected, source, page; read as `utf-8-sig`) and checks:
  - **Retrieval:** is a chunk from the expected file and page in the top k? File names are compared after removing a trailing copy number such as " 1" or " (2)", because the CSV names differ from the files.
  - **"I don't know":** rows expecting the `NO_ANSWER` sentence pass only on an exact match (spaces at the ends stripped, curly apostrophes made straight).
  - **LLM judge:** Claude says yes or no on whether each answer matches the expected one. This is a hint only; the user judges the other answers.
- `--test --retrieve-only` checks retrieval only, with no API calls (unless `--decompose` is also given).
- Saved outputs and comparison scripts are in `test_results/`. Findings are summarised in `IMPROVEMENTS.md` (full) and `LESSONS.md` (short, for sharing).
- Results vary between runs: decomposition, the answers and the judge are all Haiku calls.

## Libraries

Already listed in `requirements.txt` and installed in `.venv`. Don't add others.
- `pypdf`: read PDFs
- `fastembed`: free local models, both downloaded on first use
  - embeddings with `BAAI/bge-small-en-v1.5`
  - reranking with `BAAI/bge-reranker-base` (about 1 GB; chosen over `Xenova/ms-marco-MiniLM-L-12-v2` and `jinaai/jina-reranker-v1-turbo-en` by testing)
- `faiss-cpu`: the vector index
- `numpy`: also used for BM25
- `anthropic` and `python-dotenv`, with the model `claude-haiku-5-5` (thinking disabled, no temperature): for the answer (`max_tokens` 500), decomposition (150) and the test's judge (5)

## API key

- The key is `ANTHROPIC_API_KEY` in `.env` in this folder, loaded with `python-dotenv`.
- Never print it, never show it to the user, never write it into code.
- Don't read or display `.env`.

## Code style

- Simple and well commented, for a beginner.
- Plain functions only: no classes, no frameworks such as LangChain.

## How we work

- Only build the step the user asks for. Don't jump ahead.
- After each change, give the exact command to test it.
- Don't rerun an evaluation whose results are already saved in `test_results/`: read the saved output instead. Run only combinations that have no saved result, and say which ones those are.
