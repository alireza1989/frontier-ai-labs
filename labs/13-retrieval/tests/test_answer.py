"""Prompt building and citation parsing for step 5 (no API call)."""

import pytest

pytestmark = pytest.mark.cpu


def test_cited_ids_are_found_once_in_order(answer):
    cited_ids = answer.cited_ids
    text = "Use NOWAIT [sql-lock.html#2], see also [sql-lock.html#0] and [sql-lock.html#2]."
    assert cited_ids(text) == ["sql-lock.html#2", "sql-lock.html#0"]


def test_several_ids_in_one_bracket(answer):
    text = "See [a.html#1, b.html#0] and [c.html#2; a.html#1]."
    assert answer.cited_ids(text) == ["a.html#1", "b.html#0", "c.html#2"]


def test_other_brackets_are_not_citations(answer):
    cited_ids = answer.cited_ids
    assert cited_ids("an array a[1] and [see above] and [x#] and [1, 2]") == []


def test_prompt_labels_every_source_with_its_id(answer):
    build_prompt = answer.build_prompt
    prompt = build_prompt("Why?", [{"id": "a.html#0", "text": "T\n\nbody"}])
    assert "[a.html#0]\nT\n\nbody" in prompt
    assert prompt.endswith("Question: Why?")
