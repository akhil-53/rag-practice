# Compare retrieval with and without query decomposition, and with and without
# the reranker, on questions.csv. Each question is decomposed once (Claude),
# then every combination is scored at k = 2, 4 and 6.
import csv, json, sys
sys.path.insert(0, ".")
import rag

index, chunks = rag.build_or_load_index()
with open(rag.TEST_FILE, encoding="utf-8-sig", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["source"].strip() and r["page"].strip()]

decomposed = {r["question"]: rag.decompose(r["question"]) for r in rows}
with open("test_results/decomposed_queries.json", "w") as f:
    json.dump(decomposed, f, indent=1, ensure_ascii=False)
print(f"Split into sub-queries: {sum(len(q) > 1 for q in decomposed.values())}/{len(rows)}")

def hit(results, row, k):
    return any(rag.normalise_source(r["chunk"]["source"]) == rag.normalise_source(row["source"])
               and str(r["chunk"]["page"]) == row["page"].strip() for r in results[:k])

# "No decomposition, no reranker" is not run here: those results are already
# saved in test_results/test_full.txt and test_retrieve_only.txt.
for use_reranker, use_decompose in [(False, True), (True, False), (True, True)]:
        hits = {2: 0, 4: 0, 6: 0}
        for row in rows:
            q = row["question"]
            results = rag.retrieve(q, index, chunks, 6, use_reranker,
                                   decomposed[q] if use_decompose else None)
            for k in hits:
                hits[k] += hit(results, row, k)
        name = f"reranker {'on ' if use_reranker else 'off'}, decomposition {'on ' if use_decompose else 'off'}"
        print(name, "|", ", ".join(f"k={k} {n}/{len(rows)}" for k, n in hits.items()), flush=True)
