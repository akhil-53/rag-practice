# Time each retrieval step for one question. Models are loaded and BM25 is built
# before timing (one-time costs, reported separately). Each step runs 3 times; the
# median is reported. The answer call is not timed: it is the same in every setup.
import statistics, sys, time
sys.path.insert(0, ".")
import rag

QUESTION = "How many requests were made in the layered TLS 1.3 study per performance test and in total?"
K, RUNS = 4, 3

def timed(fn):
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result

index, chunks = rag.build_or_load_index()

# One-time costs per run of rag.py (not per question).
start = time.perf_counter(); rag.embed(["warm up"]); load_embed = time.perf_counter() - start
start = time.perf_counter(); rag.bm25_scores("warm up", chunks); build_bm25 = time.perf_counter() - start
start = time.perf_counter(); rag.rerank("warm up", rag.search("warm up", index, chunks, 2)); load_rerank = time.perf_counter() - start
print(f"One-time: load embedding model {load_embed:.2f} s, build BM25 {build_bm25:.3f} s, load reranker {load_rerank:.2f} s\n")

# Individual steps.
t_vector, _ = timed(lambda: rag.search(QUESTION, index, chunks, K))
t_bm25, _ = timed(lambda: rag.bm25_scores(QUESTION, chunks))
t_hybrid, _ = timed(lambda: rag.hybrid_search(QUESTION, index, chunks, K))
t_decompose, queries = timed(lambda: rag.decompose(QUESTION))
print("Steps (median of 3):")
print(f"  vector search          {t_vector * 1000:8.1f} ms")
print(f"  BM25 scoring           {t_bm25 * 1000:8.1f} ms")
print(f"  hybrid search (both)   {t_hybrid * 1000:8.1f} ms")
print(f"  decomposition (Claude) {t_decompose * 1000:8.1f} ms  -> {len(queries) - 1} sub-queries: {queries[1:]}\n")

# Whole retrieval for each setup (decomposition uses the queries from above, so
# its API time is added separately in the last column).
print("Whole retrieval, without the decomposition API call (median of 3):")
for hybrid in (False, True):
    for reranker in (False, True):
        for decomp in (False, True):
            t, _ = timed(lambda: rag.retrieve(QUESTION, index, chunks, K, reranker,
                                              queries if decomp else None, hybrid))
            total = t + (t_decompose if decomp else 0)
            print(f"  {'hybrid' if hybrid else 'vector'}, reranker {'on ' if reranker else 'off'}, "
                  f"decomposition {'on ' if decomp else 'off'}: retrieval {t * 1000:7.1f} ms, "
                  f"with decomposition call {total * 1000:7.1f} ms")
