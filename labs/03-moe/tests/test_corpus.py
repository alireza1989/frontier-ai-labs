"""Step 2 and 3's text: equal windows per domain, and how each domain is put together."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu


def encode(text):
    """A stand-in tokenizer: one token per character."""
    return [ord(c) for c in text]


def test_windows_have_exactly_the_requested_tokens(corpus):
    w = corpus.windows(["abcdef", "ghij"], "\n\n", encode, length=4, count=2)
    assert w.shape == (2, 4)
    assert "".join(map(chr, w.ravel())) == "abcdef\n\n"


def test_windows_refuse_a_domain_that_is_too_short(corpus):
    with pytest.raises(ValueError):
        corpus.windows(["abc"], "\n", encode, length=4, count=1)


def test_every_domain_gets_the_same_number_of_tokens(corpus):
    """The course's check for step 3: equal token counts per domain."""
    docs = {"short": ["x" * 40], "long": ["y" * 4000], "middle": ["z" * 400]}
    seps = {d: "\n" for d in docs}
    built = corpus.build(docs, seps, encode, length=8, count=5)
    assert {d: w.size for d, w in built.items()} == {"short": 40, "long": 40, "middle": 40}


def test_code_documents_use_unix_line_endings(corpus):
    docs = corpus.code_documents([{"code": "def f():\r\n    return 1\r\n"}])
    assert docs == ["def f():\n    return 1"]


def test_news_documents_pick_the_language(corpus):
    rows = [{"translation": {"de": "Hallo Welt.", "en": "Hello world."}}]
    assert corpus.news_documents(rows, "de") == ["Hallo Welt."]
    assert corpus.news_documents(rows, "en") == ["Hello world."]


def test_math_documents_take_subjects_in_turn(corpus):
    a = [{"problem": "a1", "solution": "s"}, {"problem": "a2", "solution": "s"}]
    b = [{"problem": "b1", "solution": "s"}]
    docs = corpus.math_documents([a, b])
    assert [d.split("\n")[0] for d in docs] == ["Problem: a1", "Problem: b1", "Problem: a2"]
    assert docs[0] == "Problem: a1\nSolution: s"


def test_folder_documents_read_txt_and_md_in_name_order(corpus, tmp_path):
    (tmp_path / "b.md").write_text("second\n")
    (tmp_path / "a.txt").write_text("first")
    (tmp_path / "c.pdf").write_text("ignored")
    assert corpus.folder_documents(tmp_path) == ["first", "second"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        corpus.folder_documents(empty)


def test_separators(corpus):
    assert corpus.separator("english") == "\n"
    assert corpus.separator("code") == "\n\n"
    assert set(corpus.DOMAINS) == {"code", "english", "german", "math"}


def test_windows_are_int_arrays(corpus):
    w = corpus.windows(["abcdefgh"], "", encode, length=2, count=3)
    assert w.dtype == np.int64
    assert w.tolist() == [[97, 98], [99, 100], [101, 102]]
