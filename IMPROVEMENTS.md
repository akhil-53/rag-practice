# Search improvements: what we added and what it changed

This file records the changes made to the search step of `rag.py` after the basic RAG pipeline was working, and how each one affected the results on `questions.csv`.

All numbers come from saved runs in `test_results/`. Unless noted, chunks are 500 characters with 50 characters of overlap, and k = 4 chunks are sent to Claude (`claude-haiku-5-5`).

## The starting point

The basic pipeline (steps 1 to 8 of the project):

1. **Load:** read the three PDFs page by page with `pypdf`.
2. **Chunk:** split each page into chunks of up to 500 characters with 50 characters of overlap. A chunk never spans two pages.
3. **Embed:** turn each chunk into a vector with `BAAI/bge-small-en-v1.5` (`fastembed`).
4. **Index:** store the vectors in a FAISS index.
5. **Retrieve:** find the 4 chunks closest to the question (vector search).
6. **Answer:** Claude answers from those chunks and cites each fact, or replies exactly `I don't know based on the provided documents.`
7. **Test:** `--test` runs the 89 questions in `questions.csv` and checks three things:
   - **Retrieval:** is the expected page in the top k? This applies to the 77 questions that have an expected page.
   - **"I don't know":** for the 12 questions with no answer in the documents, is the reply exactly that sentence?
   - **LLM judge:** Claude says yes or no to whether each answer matches the expected one. This is a hint, not a final mark.

**Baseline result:** the expected page was in the top 4 for 64/77 questions, 12/12 "I don't know" rows passed, and the judge said yes for 64/89.

## What we added

### 1. Reranker (`--no-rerank` to turn it off)

Vector search compares two vectors that were made separately. A **reranker** (a cross-encoder) reads the question and a chunk *together*, so it judges relevance better, but it's too slow to run on every chunk. So vector search picks the 20 closest chunks, the reranker scores those 20, and the best 4 are kept.

We tested three rerankers that come with `fastembed`. Expected page in the top k, out of 77:

| Reranker | Size | Time per question | k = 2 | k = 4 | k = 6 |
|---|---|---|---|---|---|
| None | – | – | 53 | 64 | 67 |
| `Xenova/ms-marco-MiniLM-L-12-v2` | 0.12 GB | ~1.3 s* | 58 | 61 | 64 |
| `jinaai/jina-reranker-v1-turbo-en` | 0.15 GB | 0.39 s | 57 | 62 | 64 |
| **`BAAI/bge-reranker-base`** (chosen) | 1.04 GB | 1.41 s | **62** | **66** | **69** |

\* That time comes from a run that also included downloading the model, so it's an overestimate.

The two small models only helped at k = 2. They were trained on web search queries, which seem to suit these technical papers poorly. `bge-reranker-base` was better than no reranker at every k, so it is the default.

### 2. Query decomposition (`--decompose`)

Before searching, Claude (Haiku) splits a question that asks about several things into up to 3 shorter search queries. For example, "How many requests were made … per performance test and in total?" becomes one query for each number.

The original question is always searched as well, so each question is searched with the original plus up to 3 sub-queries.

How the results are combined:
- **Without the reranker:** the result lists are merged by taking turns, so each sub-query gets its best chunks near the top.
- **With the reranker:** every query's candidates are pooled, and the reranker scores them all against the original question.

### 3. Hybrid search: BM25 + vector search (`--hybrid`)

Vector search finds chunks with the same *meaning*. **BM25** is a classic keyword search: it finds chunks with the same *words*, and gives rare words such as `MLKEM1024`, `p95` or `SSLKEYLOGFILE` the most weight. Embeddings tend to blur exact terms like these.

How it works:
- **BM25 is written in plain Python with numpy** (about 30 lines), so no new library was needed.
- **Both methods rank every chunk.**
- **Reciprocal Rank Fusion merges the two rankings:** each chunk gets `1 / (60 + rank)` from each list. It uses ranks because BM25 scores and cosine similarities are on different scales.

## How much each change improved the search

### Retrieval: expected page in the top k (out of 77)

| Search | Reranker | Decomposition | k = 2 | k = 4 | k = 6 |
|---|---|---|---|---|---|
| Vector (baseline) | off | off | 53 | 64 | 67 |
| Vector | off | on | 49 | 61 | 64 |
| Vector | on | off | 62 | 66 | 69 |
| Vector | on | on | 65 | 69 | 71 |
| Hybrid | off | off | 56 | 62 | 67 |
| Hybrid | off | on | 54 | 63 | 66 |
| **Hybrid** | **on** | off | **70** | **74** | **76** |
| Hybrid | on | on | 70 | 74 | 76 |

### Full test with answers (89 questions, k = 4)

| Search | Reranker | Decomposition | Page in the top 4 | "I don't know" passed | LLM judge yes |
|---|---|---|---|---|---|
| Vector (baseline) | off | off | 64/77 (83%) | 12/12 | 64/89 |
| Vector | off | on | 60/77 (78%) | 12/12 | 60/89 |
| Vector | on | off | 66/77 (86%) | 12/12 | 69/89 |
| Hybrid | off | off | 62/77 (81%) | 11/12 | 68/89 |
| **Hybrid** | **on** | off | **74/77 (96%)** | 11/12 | **79/89** |
| Hybrid | on | on | 74/77 (96%) | 11/12 | 78/89 |

Two configurations have no full test with answers: vector search with the reranker and decomposition, and hybrid search without the reranker but with decomposition.

### Extra time per question

These times were measured on one example question as the median of 3 runs, with the models already loaded. They exclude the answer call, which is the same in every setup.

| Change | Extra time | Why |
|---|---|---|
| Hybrid search | +1 to 2 ms | BM25 scoring takes about 2 ms |
| Reranker | +1.0 to 1.4 s | Scoring 20 chunks with the cross-encoder on the CPU |
| Decomposition, without the reranker | about +1.05 s | One extra Haiku call (about 1 s) plus a few more searches |
| Decomposition, with the reranker | about +2 s | The Haiku call, plus reranking up to 80 candidates instead of 20 |

## What we learned

- **The reranker helps at every k.** On its own, it moved the right page to the top for more questions and raised the judge's yes count from 64 to 69.
- **Hybrid search only pays off together with the reranker.** On its own it was about even with vector search. With the reranker it gave the best result: the expected page was missed for only 3 of 77 questions at k = 4, and the judge said yes for 79/89. BM25 brings in chunks with the exact terms from the question, and the reranker picks the relevant ones.
- **Decomposition hurt without the reranker and added nothing on top of hybrid search with it.** Without the reranker, the sub-queries take places in the top k away from the original question. With the reranker and vector search it helped a little (66 → 69 at k = 4). With hybrid search and the reranker it made no difference (74 → 74), while costing an extra API call and about 2 seconds per question.
- **Hybrid search costs almost nothing:** about 2 ms per question.

**Best configuration so far: hybrid search with the reranker, without decomposition** (`--hybrid`). Note that the default when no flags are given is still vector search with the reranker; `--hybrid` has to be added.

## Results are not exactly repeatable

Some results change between runs, even with the same settings, because Claude (Haiku) doesn't always word its reply the same way. This affects two steps.

### Decomposition doesn't always give the same sub-queries

Decomposition is a fresh call to Haiku each time, so the same question can be split differently on different runs. Different sub-queries retrieve different chunks, so the retrieval and the answer can change too. For example:

- **The same configuration scored differently.** With vector search, decomposition and no reranker, one run found the expected page for 61/77 questions and another found it for 60/77.
- **The number of questions split varied:** 60 of 89 in one full test, 64 of 89 in another.

### The answer wording varies too

When the passages are close to, but not exactly, what was asked, Haiku sometimes replies with exactly `I don't know based on the provided documents.` and sometimes explains why the value isn't there instead.

**Example, Q78:** "What was the median end-to-end latency of pure MLKEM768 in the layered TLS study?" The paper doesn't report pure MLKEM768, so the expected answer is "I don't know".
- In all three saved hybrid runs, Claude explained that the value wasn't reported and listed the related values, so the exact-sentence check failed.
- In a later manual run with `--hybrid --decompose`, it replied with exactly the sentence and passed.

So a single run can't show whether a question fails every time or only sometimes. The LLM judge is also a Haiku call, so its yes/no verdicts can vary in the same way.

### A known decomposition bug

Haiku sometimes ignores the instruction "Reply with one query per line and nothing else" and adds a line of commentary. For example:

> The question asks for a single value (median end-to-end latency of pure MLKEM768), so the query is the question itself.

The parser keeps that line and searches it as a sub-query. This happened for 14 questions in the hybrid search, reranker and decomposition run. None of them failed a check, because the reranker filtered out the irrelevant chunks those lines brought in, but it does make decomposition noisier. This is not fixed yet.

## Questions that still fail

Eight questions are judged "no" in all six full tests: Q1, 14, 15, 30, 37, 40, 44 and 63. There are two kinds of reason:

- **The right page was retrieved, but Claude was too cautious.** In Q30 and Q63, Claude said "I don't know" even though the page with the answer was retrieved.
- **The answer is a number in a table.** Q14, 15, 37 and 44 need numbers from tables, which `pypdf` extracts as scrambled text.

The full list of failed questions for every configuration is in `test_results/failures_report.md`.

## Possible next steps

- **Make hybrid search with the reranker the default.**
- **Make decomposition stricter:** drop lines that end with ":", or ask for JSON output. Or remove decomposition, since it doesn't help the best configuration.
- **Tighten the "I don't know" rule** in the system prompt. If the passages don't give the exact value asked for, Claude should reply with only the sentence, even when related values are present.
- **Run each configuration more than once** and compare averages, since single runs vary.
- **Record the time per question in `--test`,** so latency can be compared on all 89 questions instead of one example.

## Files

All in `test_results/`, which git ignores.

| File | What it holds |
|---|---|
| `test_full.txt` | Full test: vector search, no reranker, no decomposition (baseline) |
| `test_full_rerank.txt` | Full test: vector search, reranker |
| `test_full_decompose_norerank.txt` | Full test: vector search, decomposition, no reranker |
| `test_full_hybrid_norerank.txt` | Full test: hybrid search, no reranker |
| `test_full_hybrid_rerank.txt` | Full test: hybrid search, reranker |
| `test_full_hybrid_rerank_decompose.txt` | Full test: hybrid search, reranker, decomposition |
| `test_retrieve_only.txt` | Retrieval-only test, baseline |
| `decomposed_queries.json` | The sub-queries Haiku produced for each question in one run |
| `failures_report.md` | Failed questions for each configuration and each check |
| `compare_decompose.py`, `compare_hybrid.py` | Retrieval comparisons at k = 2, 4 and 6 |
| `time_one_question.py` | Timing of each step on one example question |
| `list_failures.py` | Builds `failures_report.md` from the saved results (runs no evaluation) |
