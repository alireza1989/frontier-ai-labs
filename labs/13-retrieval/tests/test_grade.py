"""Scoring for steps 7 and 8: which hops an answer cites, and whether it cites only what it saw."""

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

LAB = Path(__file__).resolve().parents[1]


def test_one_hop_question(grade):
    s = grade.score("Use NOWAIT [sql-lock.html#2].", [["sql-lock.html"]], ["sql-lock.html#2"])
    assert s == {
        "cited": ["sql-lock.html#2"],
        "cited_only_shown": True,
        "hops_cited": 1,
        "hops_shown": 1,
    }


def test_a_wrong_page_and_an_unseen_id(grade):
    s = grade.score("[x.html#0]", [["sql-lock.html"]], ["sql-lock.html#1", "y.html#0"])
    assert s["hops_cited"] == 0 and s["hops_shown"] == 1
    assert s["cited_only_shown"] is False


def test_two_hops_with_alternative_pages(grade):
    gold = [["errcodes-appendix.html", "mvcc.html"], ["locks.html"]]
    one = grade.score("40P01 [mvcc.html#3]", gold, ["mvcc.html#3", "locks.html#0"])
    assert (one["hops_cited"], one["hops_shown"]) == (1, 2)
    both = grade.score("[mvcc.html#3] and [locks.html#0]", gold, ["mvcc.html#3", "locks.html#0"])
    assert both["hops_cited"] == 2
    # two chunks of the same hop's pages still cover one hop
    same = grade.score("[mvcc.html#3][errcodes-appendix.html#1]", gold, [])
    assert same["hops_cited"] == 1 and same["hops_shown"] == 0


def test_no_citation(grade):
    s = grade.score("The sources do not say.", [["a.html"]], ["a.html#0"])
    assert s["cited"] == [] and s["cited_only_shown"] is True and s["hops_cited"] == 0


def test_summarize(grade):
    rows = [
        {"input_tokens": 10, "output_tokens": 1, "cost_usd": 0.5, "seconds": 1.0},
        {"input_tokens": 30, "output_tokens": 3, "cost_usd": 1.5, "seconds": 9.0},
        {"input_tokens": 20, "output_tokens": 2, "cost_usd": 1.0, "seconds": 2.0},
    ]
    s = grade.summarize(rows)
    assert s["input_tokens"] == {"mean": 20, "median": 20, "max": 30, "total": 60}
    assert s["seconds"]["median"] == 2.0 and s["seconds"]["mean"] == 4.0


def test_the_hand_check_sample_is_step5s():
    from solution.grade import hand_check_ids
    from solution.shared import load_questions

    md = (LAB / "results" / "step5_hand_check.md").read_text()
    assert hand_check_ids(load_questions()) == re.findall(r"^\| (q\d+) \|", md, flags=re.M)


def test_step7_used_step5s_model_if_it_ran():
    path = LAB / "results" / "step7_compare.json"
    if not path.exists():
        pytest.skip("step 7 has not run")
    step7 = json.loads(path.read_text())["result"]
    step5 = json.loads((LAB / "results" / "step5_answers.json").read_text())["result"]
    assert step7["model"] == step5["model"]
    assert len(step7["rows"]) == 100
