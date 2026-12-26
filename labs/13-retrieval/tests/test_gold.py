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
