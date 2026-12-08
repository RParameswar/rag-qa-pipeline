"""Unit tests for the pieces that don't need a model or API key.
Run: pytest -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document  # noqa: E402

from eval_answers import is_refusal  # noqa: E402
from ingest import clean, find_repeated_edges  # noqa: E402
from rag_core import NOT_FOUND, rrf_merge, tokenize  # noqa: E402


def test_tokenize_keeps_emails_and_phones():
    toks = tokenize("Email zakcamki@stevens.edu or call 201-216-5177.")
    assert "zakcamki@stevens.edu" in toks
    assert "201-216-5177" in toks


def test_repeated_headers_and_page_numbers_removed():
    pages = [f"CS 385 Fall 2025\nbody text {'abcde'[i - 1]}\n" + "\n".join(f"line {j} of page {i}" for j in range(5)) + f"\nend {i}\nPage {i}" for i in range(1, 6)]
    rep = find_repeated_edges(pages)
    out = clean(pages[2], rep)
    assert "CS 385 Fall" not in out and "Page 3" not in out
    assert "body text c" in out


def test_single_page_doc_is_untouched():
    assert find_repeated_edges(["only one page"]) == set()


def test_ligatures_and_hyphenation_fixed():
    assert clean("ﬁnal exam and topo-\nlogical sort") == "final exam and topological sort"


def test_rrf_rewards_docs_found_by_both_retrievers():
    a, b, c = (Document(page_content=x, metadata={"source": "s", "page": 0}) for x in "abc")
    merged = rrf_merge([[a, b], [c, b]], k=3)
    assert merged[0].page_content == "b"   # in both lists -> ranked first


def test_refusal_detection():
    assert is_refusal(NOT_FOUND)
    assert is_refusal("The context doesn’t mention curving.")
    assert not is_refusal("Late homework loses 2 points off per day [source: x, p.2].")


def test_grader_accepts_paraphrased_correct_answers():
    from eval_answers import is_correct
    item = {"answer_must_contain": ["201-216-5177"]}
    assert is_correct(item, "Call **201‑216‑5177** [source: x]")   # non-breaking hyphens
    item = {"answer_must_contain": ["20%"]}
    assert is_correct(item, "Each test is worth 20 % of the grade.")
    item = {"answer_must_contain": ["two|2", "hour"]}
    assert not is_correct(item, "Two points off per day.")
