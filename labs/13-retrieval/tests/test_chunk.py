"""The chunker, with a word count standing in for a tokenizer."""

import pytest

pytestmark = pytest.mark.cpu


def words(text: str) -> int:
    return len(text.split())


def page(paragraphs: list[str]) -> dict:
    return {"id": "p.html", "title": "My Title", "text": "\n\n".join(paragraphs)}


def test_every_chunk_starts_with_the_title_and_fits(chunk):
    paragraphs = [" ".join(f"w{i}_{j}" for j in range(30)) for i in range(10)]
    out = chunk.chunk_page(page(paragraphs), words, max_tokens=100)
    assert len(out) > 1
    for c in out:
        assert c["text"].startswith("My Title\n\n")
        assert words(c["text"]) <= 100
        assert c["page"] == "p.html"
    assert [c["id"] for c in out] == [f"p.html#{n}" for n in range(len(out))]


def test_no_text_is_lost_or_repeated(chunk):
    paragraphs = [f"alpha{i} beta{i} gamma{i}" for i in range(20)]
    out = chunk.chunk_page(page(paragraphs), words, max_tokens=12)
    body = " ".join(c["text"].removeprefix("My Title\n\n") for c in out).split()
    assert body == " ".join(paragraphs).split()


def test_a_paragraph_longer_than_the_budget_is_split(chunk):
    long = " ".join(f"w{i}" for i in range(250))
    out = chunk.chunk_page(page([long]), words, max_tokens=100)
    assert len(out) >= 3
    assert all(words(c["text"]) <= 100 for c in out)
    assert " ".join(c["text"].removeprefix("My Title\n\n") for c in out).split() == long.split()


def test_a_short_page_is_one_chunk(chunk):
    out = chunk.chunk_page(page(["one two", "three"]), words)
    assert len(out) == 1
