# Making my RAG search better: problems and fixes

I built a small RAG tool that answers questions about three research papers (PDFs). It splits the papers into chunks, finds the 6 chunks most relevant to a question, and asks Claude to answer only from those, citing the page.

I tested it with 89 questions. For 77 of them I know which page holds the answer. The other 12 have no answer in the papers, so the right reply is "I don't know".

## The problem

The first version only used **vector search**, which finds chunks with a similar *meaning*. The page with the answer was in the top 4 for only **64 of 77** questions, so Claude couldn't answer the rest.

Vector search struggles with exact terms like `MLKEM1024`, `p95` or `SSLKEYLOGFILE`: to an embedding model they all look alike.

## What I tried

| Feature | What it does |
|---|---|
| **Reranker** | Vector search picks 20 candidate chunks. A second, slower model reads the question and each chunk *together* and keeps the best few (4 in my tests, 6 by default now). |
| **BM25 (hybrid search)** | A keyword search that rewards chunks containing the question's rare words. Its ranking is merged with the vector ranking. |
| **Query decomposition** | Claude splits a question into smaller search queries before searching. For example, "per test and in total" becomes two queries. |

## Results and what each feature costs

| Setup | Page with the answer in the top 4 (of 77) | In the top 6 (of 77) | Answers judged correct (of 89) | Extra time per question | Extra tokens per question | Extra cost per question |
|---|---|---|---|---|---|
| Vector search (start) | 64 | 67 | 64 | – (search takes about 9 ms) | – | – |
| + query decomposition | 60 | 64 | 60 | +1 s (one extra Claude call) | +about 190 in, +20 to 75 out | +$0.00003 to $0.00006 |
| + reranker | 66 | 69 | 69 | +1.0 to 1.4 s | 0 (runs on my computer) | $0 |
| + BM25 (hybrid), no reranker | 62 | 67 | 68 | +2 ms | 0 (runs on my computer) | $0 |
| + BM25 + reranker | 74 | 76 | 79 | +1.0 to 1.4 s | 0 | $0 |
| + BM25 + reranker + decomposition | 74 | 76 | 78 | +3 s | +about 190 in, +20 to 75 out | +$0.00003 to $0.00006 |
| **+ BM25 + reranker, 6 chunks** | – | **76** | **81** | **+1.0 to 1.4 s** | **+about 250 to 300 in (estimate)** | **+about $0.00003** |

About the columns and costs:
- **Most rows sent 4 chunks to Claude. The last row sent 6** (the tool's default now), so its "judged correct" number is for 6 chunks. In the other rows, the "top 6" column only shows how many more answer pages 6 chunks would catch.
- **The top-6 numbers for the decomposition rows come from a separate retrieval-only run,** and decomposition can split questions differently each run (see Q78 below). In that run, the "+ query decomposition" row found 61 pages in the top 4, against 60 in the full test above.
- **The times above are retrieval only.** The final answer call to Claude takes the same time in every setup, so it's left out.
- **The reranker has one-time costs too:** a 1 GB download, and 1.5 s to load each time the program starts.
- **"Judged correct"** means another Claude call compared each answer with the expected one. It's a helpful hint, not a perfect score.

### Tokens and dollars

Claude (`claude-haiku-5-5`) costs **$0.10 per million input tokens** and **$0.50 per million output tokens**. Prompts above 100K tokens cost more, but these are far below that.

| Claude call | Input tokens | Output tokens | Cost per question | Cost per 1,000 questions |
|---|---|---|---|---|
| Answer, 4 chunks (measured) | about 1,000 to 1,100 | 14 to 240 | $0.0001 to $0.0002 | $0.10 to $0.23 |
| Answer, 6 chunks (estimate) | about 1,300 to 1,400 | 14 to 240 | $0.00014 to $0.00026 | $0.14 to $0.26 |
| Decomposition (only with decomposition) | 181 to 191 | 19 to 73 | $0.00003 to $0.00006 | $0.03 to $0.06 |

- **The reranker and BM25 cost no tokens.** They run on my own computer and send nothing to Claude. Their price is time and a 1 GB download.
- **Decomposition adds about 25% to the Claude bill,** since it's a second call before every answer. That's still only a few cents per 1,000 questions.
- **The answer's input is mostly the retrieved chunks,** so it's about the same size whichever search is used. Going from 4 to 6 chunks adds two chunks of up to 500 characters each, about 250 to 300 more input tokens (an estimate, not measured): about $0.00003 more per question.
- **A short "I don't know" reply is cheapest** (14 output tokens). A full answer with citations uses up to 240.
- **These numbers are measured on a few example calls,** not averaged over all 89 questions. The decomposition figures come from one two-part question (191 in, 73 out) and one single-part question (181 in, 19 out).
- **Testing costs extra.** The LLM judge in my test is one more Claude call per question. Only the test uses it, not normal use.

**Winner: BM25 + reranker, with 6 chunks.** BM25 brings in chunks with the exact terms from the question, and the reranker picks the relevant ones. BM25 itself costs almost nothing (2 ms).

Going from 4 to 6 chunks fixed two answers (Q22, and Q63, the "risk-free rate" question) and broke none, for about $0.00003 more per question.

### Questions that still fail with BM25 + reranker (6 chunks)

From the run saved in `test_results/test_full_hybrid_rerank_k6.txt`. 10 questions fail at least one check.

**Answer judged wrong (8):**

| Question | Answer page retrieved? | What went wrong |
|---|---|---|
| Q1: Which organizations are the authors affiliated with? | Yes (rank 2) | The retrieved page 1 chunk only had the tail end of the author list. The chunk with all three organizations isn't among the top 20 candidates, so Claude said "I don't know". See the example below. |
| Q14: Median TCP-to-TLS delay for x25519 and x25519_MLKEM768 (4 KB)? | Yes (rank 2) | Half right: it gave 0.294 ms for x25519, but said the MLKEM768 value (1.903 ms) isn't in the passages. That value sits in a table the PDF reader extracts poorly. |
| Q15: p95 TLS handshake latency of MLKEM512 (4 KB)? | Yes (rank 1) | Said "I don't know". The value (9.999 ms) is in a table on that page that didn't reach Claude in readable form. |
| Q30: The five configurations in the slow and lossy networks study? | Yes (rank 4) | Found the sentence "Table II lists the five configurations", but not the table itself, so it couldn't name them. |
| Q37: Median handshake time for PQ-ML-DSA and PQ-SLH-DSA (slow network)? | Yes (rank 5) | Half right: 409.5 ms for PQ-ML-DSA, but it said the PQ-SLH-DSA value (615.1 ms) isn't given. A table value again. |
| Q40: Median PQ-ML-DSA handshake time with the short certificate chain? | Yes (rank 2) | Said "I don't know". The value (207.8 ms) is a table number. |
| Q44: Interaction between delay and loss for PQ-SLH-DSA? | Yes (rank 6) | Described the effect ("together cost more than the sum") but not the numbers asked for (+127.5 ms, interval +92.8 to +169.2 ms). |
| Q69: Net total return and Sharpe ratio of XGBoost-MVO (15% cap)? | Yes (rank 1) | Half right: 101.20% net, but it said the table with the Sharpe ratio (0.37) "is cut off" in the passages. |

**Other failed checks (2):**

| Question | Check failed | What went wrong |
|---|---|---|
| Q32: What packet loss was applied in the lossy network condition? | Retrieval | The expected page (p. 3) wasn't in the top 6. But page 1 also says "2 % packet loss", so the answer was still judged correct. |
| Q78: Median end-to-end latency of pure MLKEM768? | "I don't know" | Correctly said the value isn't reported, but explained and listed related values instead of replying with exactly the "I don't know" sentence. The judge accepted the content. |

**The pattern:** in all 8 wrong answers, the right page *was* retrieved. In 7 of them, the missing piece is a number or a list inside a table. `pypdf` turns tables into scrambled text, or the table lands in a different chunk from the sentence that describes it. So the next improvement isn't better search but better reading of tables, for example a PDF reader that keeps the table layout, or larger chunks so a table stays in one piece.

**Decomposition wasn't worth it:** it added a Claude call and about 1 to 2 seconds per question, and it didn't improve the best setup.

## Two examples

### Q1: "Which organizations are the authors affiliated with?"

The answer is in the very first chunk of the first paper: the author names and their organizations.

| Setup | Where that chunk ranked |
|---|---|
| Vector search | 18th |
| Vector search + reranker | **6th**: just outside the top 4 |
| BM25 + reranker | not in the top 20 |

The chunk is mostly names and email addresses and shares almost no words with the question, so BM25 pushes it down. Even the best setup misses it. Only vector search with the reranker catches it, and only with 6 chunks. That's now the tool's default, so Q1's answer chunk is included. With BM25 + reranker it would still be missed.

**A trap in my own test:** my test only checked whether *any* chunk from the right page was retrieved. BM25 + reranker retrieved a different chunk from page 1, which only had the end of the author list. So the test said "found", but Claude never saw the full answer and got it wrong.

**Lesson:** check that the retrieved chunk contains the answer, not just that it comes from the right page.

### Q78: a question with no answer

"What was the median end-to-end latency of pure MLKEM768?" The paper measures several similar configurations, but not this one, so the right reply is exactly "I don't know based on the provided documents."

- **With vector search, it passed every time.**
- **After adding BM25, it started failing.** BM25 found the results table, because the question's keywords are in it. Claude then correctly said the value wasn't there, but it explained and listed the other values instead of replying with the one exact sentence.
- **With query decomposition, the result changed from run to run.** Claude splits the question differently each time, so the search finds different chunks, and Claude words its answer differently. It failed in my test run and passed when I ran it again by hand.

**Lesson:** anything that asks the model to make a decision (splitting a question, judging an answer, phrasing "I don't know") can give a different result each run. A single test run doesn't show whether something always fails or only sometimes.

## What I'd do next

- **Make BM25 + reranker the default.**
- **Fix chunks like Q1's.** With BM25, the affiliations chunk doesn't reach the reranker at all, so taking 6 chunks wouldn't help. Ideas: give the reranker more than 20 candidates, or always keep each paper's first chunk (title and authors) available.
- **Make the "I don't know" rule stricter** in the prompt.
- **Run each test several times** and compare averages instead of trusting one run.
