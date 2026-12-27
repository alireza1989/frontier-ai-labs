"""The 13-word overlap search must find planted text, and ignore text that only looks similar."""

import pytest

pytestmark = pytest.mark.cpu

EVAL = (  # 20 words
    "Then the man picks up the red bucket and pours the water slowly over the dry plants "
    "in the garden"
)
OTHER = (
    "A completely different sentence about trains, timetables and the weather over the "
    "northern hills today and tomorrow"
)


def test_a_text_shorter_than_13_words_has_no_shingles(leaks):
    assert leaks.shingles("only twelve words here one two three four five six seven eight") == []


def test_number_of_shingles_is_words_minus_12(leaks):
    assert len(leaks.shingles(EVAL)) == 8


def test_punctuation_and_case_do_not_matter(leaks):
    assert leaks.shingles(EVAL) == leaks.shingles(
        EVAL.upper().replace(" ", "  ").replace("water", "water,")
    )


def test_planted_text_is_found_and_its_source_named(leaks):
    index = leaks.Index([OTHER, EVAL])
    page = "Some page about gardens. " + EVAL + " And then something else entirely."
    n, owners = index.matches(page)
    assert n == 20 - 12 and owners == {1}


def test_twelve_shared_words_in_a_row_are_not_enough(leaks):
    index = leaks.Index([EVAL])
    twelve = " ".join(EVAL.split()[:12]) + " zebra " + " ".join(EVAL.split()[13:])
    assert index.matches(twelve) == (0, set())


def test_an_unrelated_page_has_no_overlap(leaks):
    assert leaks.Index([EVAL]).matches(OTHER) == (0, set())
