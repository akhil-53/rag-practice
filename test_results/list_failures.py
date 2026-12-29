# Read the saved full-test outputs (no evaluation is run) and list, for each
# configuration, the questions that failed each check:
#   retrieval  - expected page not in the top 4 ("Retrieval: no")
#   judge      - LLM judge said "no" (or "?")
#   idk        - "I don't know" row whose answer was not exactly that sentence
# Writes test_results/failures_report.md and prints a short summary.
import os, re, sys

RUNS = [  # (file, search, reranker, decomposition)
    ("test_full.txt",                           "Vector", "off", "off"),
    ("test_full_decompose_norerank.txt",        "Vector", "off", "on"),
    ("test_full_rerank.txt",                    "Vector", "on",  "off"),
    ("test_full_hybrid_norerank.txt",           "Hybrid", "off", "off"),
    ("test_full_hybrid_rerank.txt",             "Hybrid", "on",  "off"),
    ("test_full_hybrid_rerank_decompose.txt",   "Hybrid", "on",  "on"),
]
NOT_RUN = [("Vector", "on", "on"), ("Hybrid", "off", "on")]

def parse(path):
    text = open(path).read().split("\n===== Summary")[0]
    rows = {}
    for block in text.split("\n===== [")[1:]:
        number = int(block.split("/")[0])
        question = block.split("] ", 1)[1].split("\n")[0]
        retrieval = re.search(r"Retrieval: (yes|no|n/a)", block).group(1)
        judge = re.search(r"LLM judge: (\S+)", block)
        idk = re.search(r"Pass: (yes|no)", block)
        subs = re.findall(r"Sub-query: (.*)", block)
        rows[number] = {"question": question, "retrieval": retrieval,
                        "judge": judge.group(1) if judge else None,
                        "idk": idk.group(1) if idk else None, "subs": subs}
    return rows

results = {}
for name, search, rerank, decomp in RUNS:
    path = os.path.join("test_results", name)
    if os.path.exists(path):
        results[(search, rerank, decomp)] = (name, parse(path))

questions = next(iter(results.values()))[1]
out = ["# Failed questions per configuration", "",
       "Read from the saved full-test outputs (k = 4). Checks:",
       "- **Retrieval**: expected page not in the top 4 (77 questions have an expected page).",
       "- **LLM judge**: Claude judged the answer incorrect (all 89 questions).",
       "- **I don't know**: expected \"I don't know\" but the answer was not exactly that sentence (12 questions).", ""]

summary = []
for (search, rerank, decomp), (name, rows) in results.items():
    retr = [n for n, r in rows.items() if r["retrieval"] == "no"]
    judge = [n for n, r in rows.items() if r["judge"] not in (None, "yes")]
    idk = [n for n, r in rows.items() if r["idk"] == "no"]
    summary.append((search, rerank, decomp, retr, judge, idk))
    out += [f"## {search} search, reranker {rerank}, decomposition {decomp}", f"File: `{name}`", ""]
    for title, nums in (("Retrieval failed", retr), ("LLM judge said no", judge), ("\"I don't know\" failed", idk)):
        out.append(f"**{title} ({len(nums)}):**" + ("" if nums else " none"))
        for n in nums:
            extra = f" (judge: {rows[n]['judge']})" if title.startswith("LLM") and rows[n]["judge"] != "no" else ""
            out.append(f"- Q{n}: {rows[n]['question']}{extra}")
        out.append("")

for search, rerank, decomp in NOT_RUN:
    out += [f"## {search} search, reranker {rerank}, decomposition {decomp}", "Not available: no full test was run for this configuration.", ""]

open("test_results/failures_report.md", "w").write("\n".join(out))
for search, rerank, decomp, retr, judge, idk in summary:
    print(f"{search}, rerank {rerank}, decomp {decomp}: retrieval {len(retr)} {retr}")
    print(f"    judge no {len(judge)} {judge}")
    print(f"    idk failed {len(idk)} {idk}")
