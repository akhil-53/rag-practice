# Retrieval with hybrid search (vector + BM25), with and without the reranker and
# decomposition, at k = 2, 4 and 6. The vector-only results are already saved
# (see compare_decompose.py), so only the hybrid combinations are run here.
# Decomposition reuses the saved sub-queries in decomposed_queries.json: no API calls.
import csv, json, sys
sys.path.insert(0, ".")
import rag

index, chunks = rag.build_or_load_index()
with open(rag.TEST_FILE, encoding="utf-8-sig", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["source"].strip() and r["page"].strip()]
with open("test_results/decomposed_queries.json") as f:
    decomposed = json.load(f)

def hit(results, row, k):
    return any(rag.normalise_source(r["chunk"]["source"]) == rag.normalise_source(row["source"])
               and str(r["chunk"]["page"]) == row["page"].strip() for r in results[:k])

for use_reranker, use_decompose in [(False, False), (False, True), (True, False), (True, True)]:
    hits = {2: 0, 4: 0, 6: 0}
    for row in rows:
        q = row["question"]
        results = rag.retrieve(q, index, chunks, 6, use_reranker,
                               decomposed[q] if use_decompose else None, hybrid=True)
        for k in hits:
            hits[k] += hit(results, row, k)
    name = f"hybrid, reranker {'on ' if use_reranker else 'off'}, decomposition {'on ' if use_decompose else 'off'}"
    print(name, "|", ", ".join(f"k={k} {n}/{len(rows)}" for k, n in hits.items()), flush=True)
