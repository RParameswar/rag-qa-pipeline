"""Retrieval evaluation harness (v2).
Compares retrieval modes (vector vs hybrid) and top-k values on questions.json.
Metrics:
  hit rate - share of questions where a top-k chunk is from expected_source
             AND contains expected_keyword (case/whitespace-insensitive)
  MRR      - mean reciprocal rank of the first correct chunk (1.0 = always rank 1)
Unanswerable questions are skipped here; eval_answers.py tests those.

Usage: python evaluate.py                    # vector+hybrid x k=3,5 table
       python evaluate.py 3 -v               # k=3 only, explain each MISS
       python evaluate.py 3 5 --mode hybrid
"""
import json
import sys
import unicodedata
from pathlib import Path

from rag_core import Retriever


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).lower().split())


def is_match(item, d) -> bool:
    return (Path(d.metadata["source"]).name == item["expected_source"]
            and norm(item["expected_keyword"]) in norm(d.page_content))


def run(r: Retriever, questions, k, mode, verbose=False):
    hits, rr = 0, 0.0
    for item in questions:
        docs, best = r.search(item["question"], k=k, mode=mode)
        rank = next((i for i, d in enumerate(docs, 1) if is_match(item, d)), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        if verbose:
            print(f"  [{'HIT  @' + str(rank) if rank else 'MISS   '}] {item['question']} "
                  f"(best vector relevance {best:.2f})")
            if not rank:
                kw = norm(item["expected_keyword"])
                homes = [f"p.{d.metadata.get('page', 0) + 1}" for d in r.docs if kw in norm(d.page_content)]
                print("         keyword " + (f"IS in DB ({', '.join(homes)}) -> retrieval miss"
                                             if homes else "NOT in any chunk -> extraction/keyword problem"))
    n = len(questions)
    return hits / n, rr / n


if __name__ == "__main__":
    args = sys.argv[1:]
    verbose = "-v" in args
    modes = [args[args.index("--mode") + 1]] if "--mode" in args else ["vector", "hybrid"]
    ks = [int(a) for a in args if a.isdigit()] or [3, 5]

    all_q = json.loads(Path("questions.json").read_text())
    questions = [q for q in all_q if q.get("answerable", True)]
    print(f"{len(questions)} answerable questions ({len(all_q) - len(questions)} unanswerable skipped)\n")

    r = Retriever()
    rows = []
    for mode in modes:
        for k in ks:
            if verbose:
                print(f"== mode={mode}, k={k} ==")
            hr, mrr = run(r, questions, k, mode, verbose)
            rows.append((mode, k, hr, mrr))

    table = "| Mode | k | Hit rate | MRR |\n|---|---|---|---|\n" + "\n".join(
        f"| {m} | {k} | {hr:.0%} | {mrr:.2f} |" for m, k, hr, mrr in rows)
    print("\n" + table)
    Path("retrieval_results.md").write_text(table + "\n", encoding="utf-8")
    print("\nSaved to retrieval_results.md")
