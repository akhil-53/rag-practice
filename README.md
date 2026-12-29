# RAG practice

A small retrieval-augmented generation (RAG) tool, built step by step as a learning project.

`rag.py` answers questions about the PDFs in `data/`. Every fact in an answer cites the document and page it came from, like `[Post-Quantum TLS 1.3 on Slow and Lossy Networks, p. 1]`. When the documents don't contain the answer, it replies exactly:

```
I don't know based on the provided documents.
```

## How it works

1. **Load:** read each PDF page by page with `pypdf` and lightly clean the text.
2. **Chunk:** split each page into chunks of up to 500 characters with 50 characters of overlap. Cuts fall at a paragraph break, a sentence end or a space, never inside a word. A chunk never spans two pages, and each one starts with a line naming its document and page.
3. **Embed:** turn each chunk into a vector with the local model `BAAI/bge-small-en-v1.5` (`fastembed`), free and offline after the first download.
4. **Index:** store the vectors in a FAISS index in `.rag_index/`. It is rebuilt only when the PDFs, titles, model, chunk size or overlap change.
5. **Retrieve:** embed the question and find the 20 closest chunks.
6. **Rerank:** a cross-encoder (`BAAI/bge-reranker-base`, also local via `fastembed`) reads the question together with each of those 20 chunks, scores how relevant it is, and keeps the best 6. This is slower than the embedding search but more accurate.
7. **Answer:** send the question and those chunks to Claude (`claude-haiku-5-5`), which must answer only from them and cite each fact.

Everything is in one file, `rag.py`, written as plain functions.

## Install

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create a file called `.env` in this folder containing your Anthropic API key:

```
ANTHROPIC_API_KEY=your-key-here
```

`.env` is listed in `.gitignore`, so git won't upload it. Only the answer step and `--test` (without `--retrieve-only`) need the key.

## Run

Ask a question:

```bash
.venv/bin/python rag.py "Does hybrid key exchange slow down the TLS handshake?"
```

The first run downloads the embedding model (about 70 MB) and the reranker (about 1 GB), and builds the index. Later runs load the saved index; reranking adds about 1.5 seconds per question.

Other options:

| Command | What it does |
|---|---|
| `rag.py "question" --k 4` | Use 4 retrieved chunks instead of the default 6 |
| `rag.py "question" --no-rerank` | Skip the reranker: use the closest chunks by embedding only |
| `rag.py "question" --retrieve-only` | Show the retrieved chunks and the full prompt, without calling Claude |
| `rag.py --test` | Run every question in `questions.csv` and compare with the expected answers |
| `rag.py --test --retrieve-only` | Check only whether the right page is retrieved (no API calls) |
| `rag.py --show-docs` | Pages and characters per PDF |
| `rag.py --peek "main (2).pdf" 3` | Print the cleaned text of one page |
| `rag.py --show-chunks` | Chunk counts, lengths and three sample chunks |
| `rag.py --find "packet loss"` | List the chunks containing those exact words |
| `rag.py --similar "some text"` | The 3 chunks closest in meaning, with scores |
| `rag.py --chunk-size 300 --overlap 30 ...` | Use different chunking for this run |
| `rag.py --rebuild` | Rebuild the index even if it is up to date |

## Testing

`questions.csv` has the columns `question`, `expected`, `source` and `page`. For each row, `--test` prints:

- whether a chunk from the expected file and page was among the top k retrieved,
- Claude's answer next to the expected answer,
- a yes/no from Claude judging whether the answer is correct (a hint, not the final word),
- for rows whose expected answer is the "I don't know" sentence: pass only if the answer is exactly that sentence.

## The documents

| File | Title | Source |
|---|---|---|
| `2603.11006v2.pdf` | *Layered Performance Analysis of TLS 1.3 Handshakes: Classical, Hybrid, and Pure Post-Quantum Key Exchange*, by D. Gómez-Cambronero, D. Munteanu and A. I. González-Tablas (27 pages) | arXiv preprint 2603.11006, version 2 |
| `main (2).pdf` | *Performance Analysis of Post-Quantum TLS 1.3 on Slow and Lossy Networks*, an anonymised paper draft (8 pages) | _to fill in_ |
| `paper_revised.pdf` | *Comparative Portfolio Optimization of Indian Equities and Cryptocurrencies Under Transaction Costs and Market Crises*, by A. Raj, K. A. Reddy, A. Kuniyil and V. Sivakumar, Vellore Institute of Technology (6 pages) | _to fill in_ |

## Results

