"""End-to-end answer evaluation: runs EVERY question in questions.json through
the full pipeline (retrieve + relevance gate + LLM) and checks:
  - answerable:   does the ANSWER contain every fact in answer_must_contain?
                  (each fact may list alternatives with "|", e.g. "two|2")
  - unanswerable: does the system correctly say it doesn't know?
Answers are normalized first (special hyphens, **bold**, "20 %" -> "20%"),
because the LLM paraphrases instead of copying the syllabus word for word.

Writes results.md (table for slides) and results_raw.json (full answers).

Usage: python eval_answers.py [k] [--mode vector|hybrid]
       python eval_answers.py --regrade      # re-score results_raw.json, no API calls
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

REFUSAL_PHRASES = [
    "don't know", "do not know", "not present", "not in the context", "not mentioned",
    "not provided", "no information", "not specified", "cannot find", "can't find",
    "not available", "does not say", "doesn't say", "not stated", "does not mention",
    "doesn't mention", "do not contain", "does not contain", "doesn't contain",
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[‐-―−]", "-", s)   # fancy hyphens/dashes -> "-"
    s = s.replace("’", "'").replace("*", "")
    s = re.sub(r"(\d)\s+%", r"\1%", s)              # "20 %" -> "20%"
    return " ".join(s.split())


def is_refusal(text: str) -> bool:
    t = norm(text)
    return any(p in t for p in REFUSAL_PHRASES)


def is_correct(item, text: str) -> bool:
    t = norm(text)
    facts = item.get("answer_must_contain") or [item["expected_keyword"]]
    return all(any(norm(alt) in t for alt in fact.split("|")) for fact in facts)


def grade(item, text: str) -> bool:
    if item.get("answerable", True):
        return is_correct(item, text)
    return is_refusal(text)


def report(records, mode, k):
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    a_ok = sum(r["pass"] for r in ans)
    u_ok = sum(r["pass"] for r in una)
    gated = sum(r["backend"] == "relevance-gate" for r in records)
    avg = sum(r["time"] for r in records) / len(records)
    rows = []
    for r in records:
        short = " ".join(r["answer"].split())[:120].replace("|", "/")
        kind = "answerable" if r["answerable"] else "unanswerable"
        rows.append(f"| {'PASS' if r['pass'] else 'FAIL'} | {kind} | {r['question']} | "
                    f"{short} | {r['backend']} | {r['time']:.1f}s |")
    summary = (
        f"## End-to-end results (mode = {mode}, top-k = {k})\n\n"
        f"- Answer accuracy (all key facts in answer): **{a_ok}/{len(ans)} = {a_ok / len(ans):.0%}**\n"
        f"- Correct refusals on unanswerable questions: **{u_ok}/{len(una)} = {u_ok / len(una):.0%}**\n"
        f"- Answered by relevance gate (no LLM call): {gated}\n"
        f"- Average latency per question: **{avg:.1f}s**\n\n"
        "| Result | Type | Question | Answer (truncated) | Backend | Time |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n"
    )
    Path("results.md").write_text(summary, encoding="utf-8")
    for r in records:
        if not r["pass"]:
            print(f"[FAIL] {r['question']}\n      -> {' '.join(r['answer'].split())[:200]}")
    print("\n" + summary.split("| Result")[0] + "Full table saved to results.md")


def run(k: int, mode: str):
    from rag_core import Retriever, answer

    r = Retriever()
    qs = json.loads(Path("questions.json").read_text(encoding="utf-8"))
    records = []
    for item in qs:
        q = item["question"]
        t0 = time.time()
        for attempt in range(3):
            try:
                res = answer(q, k=k, mode=mode, retriever=r)
                break
            except Exception as e:
                print(f"  retry {attempt + 1}: {e}")
                time.sleep(15)  # free-tier rate limit
        else:
            res = {"answer": "ERROR", "backend": "none"}
        rec = {"question": q, "answerable": item.get("answerable", True),
               "answer": res["answer"], "backend": res["backend"],
               "time": time.time() - t0}
        rec["pass"] = grade(item, rec["answer"])
        records.append(rec)
        print(f"[{'PASS' if rec['pass'] else 'FAIL'}] {q}")
        time.sleep(1)
    Path("results_raw.json").write_text(
        json.dumps({"mode": mode, "k": k, "records": records}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    report(records, mode, k)


def regrade():
    raw = json.loads(Path("results_raw.json").read_text(encoding="utf-8"))
    items = {q["question"]: q for q in json.loads(Path("questions.json").read_text(encoding="utf-8"))}
    for rec in raw["records"]:
        rec["pass"] = grade(items[rec["question"]], rec["answer"])
    report(raw["records"], raw["mode"], raw["k"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--regrade" in a:
        regrade()
    else:
        from rag_core import RETRIEVAL_MODE, TOP_K
        mode = a[a.index("--mode") + 1] if "--mode" in a else RETRIEVAL_MODE
        ks = [int(x) for x in a if x.isdigit()]
        run(ks[0] if ks else TOP_K, mode)
