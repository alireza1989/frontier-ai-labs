"""The 100 questions: their shape, and that each evidence phrase is on its gold page.

The page check reads the corpus from outputs/data (made by ./run.sh step1) and is skipped
if it is not there, so the tests need no network.
"""

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

LAB = Path(__file__).resolve().parents[1]
QUESTIONS = [
    json.loads(line) for line in (LAB / "gold" / "questions.jsonl").read_text().splitlines()
]


def test_there_are_100_questions_with_unique_ids_and_known_types():
    assert len(QUESTIONS) == 100
    assert len({q["id"] for q in QUESTIONS}) == 100
    assert len({q["question"] for q in QUESTIONS}) == 100
    assert {q["type"] for q in QUESTIONS} == {"keyword", "paraphrase", "code", "natural"}
    for q in QUESTIONS:
        assert q["gold"].endswith(".html") and q["evidence"]


def test_evidence_is_on_the_gold_page():
    pages = LAB / "outputs" / "data" / "pages.jsonl"
    if not pages.exists():
        pytest.skip("run ./run.sh step1 first to download the corpus")
    text = {}
    for line in pages.read_text().splitlines():
        p = json.loads(line)
        text[p["id"]] = re.sub(r"\s+", " ", p["text"].lower())
    for q in QUESTIONS:
        assert q["gold"] in text, q["id"]
        assert re.sub(r"\s+", " ", q["evidence"].lower()) in text[q["gold"]], q["id"]


MULTIHOP = [json.loads(line) for line in (LAB / "gold" / "multihop.jsonl").read_text().splitlines()]


def test_there_are_20_multihop_questions_with_two_hops_and_a_reference_answer():
    assert len(MULTIHOP) == 20
    assert len({q["id"] for q in MULTIHOP}) == 20
    for q in MULTIHOP:
        assert q["type"] in {"bridge", "pair", "comparison"}
        assert len(q["gold"]) == 2 and len(q["evidence"]) == 2, q["id"]
        assert all(hop and all(p.endswith(".html") for p in hop) for hop in q["gold"]), q["id"]
        assert q["answer"] and q["question"].endswith("?"), q["id"]


def test_multihop_evidence_is_on_its_pages_and_no_page_has_both():
    pages = LAB / "outputs" / "data" / "pages.jsonl"
    if not pages.exists():
        pytest.skip("run ./run.sh step1 first to download the corpus")
    text = {}
    for line in pages.read_text().splitlines():
        p = json.loads(line)
        text[p["id"]] = re.sub(r"\s+", " ", p["text"].lower())
    for q in MULTIHOP:
        evidence = [re.sub(r"\s+", " ", e.lower()) for e in q["evidence"]]
        for hop, e in zip(q["gold"], evidence, strict=True):
            for page in hop:
                assert e in text[page], (q["id"], page)
        both = [pid for pid, t in text.items() if all(e in t for e in evidence)]
        assert not both, (q["id"], both)
