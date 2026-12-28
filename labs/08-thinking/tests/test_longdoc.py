import pytest
from tests.conftest import load

pytestmark = pytest.mark.cpu


def test_the_pile_has_ten_questions_and_distinct_gold_answers():
    ld = load("longdoc")
    orders = ld.make_orders()
    gold = ld.answers(orders)
    assert len(gold) == len(ld.QUESTIONS) == 10
    assert len(ld.weekly_documents(orders)) in (52, 53)


def test_the_fairness_check_flags_every_question_when_nothing_is_cut():
    ld = load("longdoc")
    orders = ld.make_orders()
    docs = ld.weekly_documents(orders)
    # A counter that sees no tokens keeps the whole pile, so every answer is the same.
    flagged = ld.unfair_check(orders, docs, lambda s: 0)["same_answer_from_truncated_pile"]
    assert len(flagged) == 10


def test_grade_compares_numbers_as_numbers():
    s6 = load("step6")
    assert s6.grade("The answer is 1,234.50", "1234.5")
    assert not s6.grade("It is 99", "100")
    assert s6.grade("Mina Costa", "mina costa")
