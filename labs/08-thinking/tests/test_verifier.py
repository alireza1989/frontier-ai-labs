"""Step 2's check: the verifier on 30 hand-checked cases, and its parts."""

import pytest

pytestmark = pytest.mark.cpu


def test_thirty_hand_checked_cases(verifier, cases):
    assert len(cases.CASES) == 30
    wrong = [(p, g, e) for p, g, e in cases.CASES if verifier.is_equivalent(p, g) != e]
    assert wrong == []


def test_cases_include_forms_that_string_matching_gets_wrong(cases):
    same_value = [(p, g) for p, g, e in cases.CASES if e and p.strip() != g.strip()]
    assert ("1/2", "0.5") in same_value
    assert any("cm" in p for p, _ in same_value)  # an answer with units
    assert len(same_value) >= 15


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("so \\boxed{42}.", "42"),
        ("\\boxed{\\frac{1}{2}} and then \\boxed{\\frac{3}{4}}", "\\frac{3}{4}"),  # the last box
        ("\\boxed{(1,\\{2\\})}", "(1,\\{2\\})"),  # braces inside the box
        ("work work\n#### 1,234", "1,234"),
        ("Therefore the answer is 7.", "7"),
        ("it costs 12 then 15 dollars", "15"),
        ("no numbers here", None),
        ("\\boxed{12", None),  # cut off before the box closed
    ],
)
def test_extract_answer(verifier, text, answer):
    assert verifier.extract_answer(text) == answer


def test_none_is_never_correct(verifier):
    assert verifier.is_equivalent(None, "0") is False
    assert verifier.is_correct("I do not know", "5") is False


def test_is_correct_reads_the_final_answer(verifier):
    assert verifier.is_correct("first \\boxed{3}, on reflection \\boxed{1/2}", "0.5")
    assert not verifier.is_correct("first \\boxed{1/2}, on reflection \\boxed{3}", "0.5")


def test_close_but_not_equal_decimals_are_different(verifier):
    assert not verifier.is_equivalent("0.3333", "\\frac13")
    assert verifier.is_equivalent("0.5", "\\frac12")


def test_normalize_strips_decoration(verifier):
    assert verifier.normalize("\\$1,250.50") == "1250.50"
    assert verifier.normalize("\\text{ 5 cm}") == "5"
    assert verifier.normalize("n = 4") == "4"
