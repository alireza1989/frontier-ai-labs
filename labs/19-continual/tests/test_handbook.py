"""The handbook, its split, and the answer matcher."""

import collections

import pytest

pytestmark = pytest.mark.cpu


def test_sizes_match_the_brief(data):
    assert len(data["facts"]) == 500
    assert len(data["train_qa"]) == 400
    assert len(data["test_qa"]) == 200
    assert len(data["test_ids"]) == 200


def test_the_handbook_is_the_same_every_time(handbook):
    a, b = handbook.build(0), handbook.build(0)
    assert a == b
    assert handbook.build(1) != a


def test_every_statement_and_question_carries_its_subject_and_every_statement_its_answer(data):
    for f in data["facts"]:
        assert len(f.statements) == 4 and len(f.questions) == 2
        for s in f.statements:
            assert f.subject in s and f.answer in s, s
        for q in f.questions:
            assert f.subject in q and f.answer not in q, q
        assert len(set(f.statements)) == 4 and f.questions[0] != f.questions[1]


def test_answers_are_nearly_all_different(data):
    counts = collections.Counter(f.answer for f in data["facts"])
    assert sum(1 for c in counts.values() if c > 1) <= 5


def test_no_test_fact_has_a_training_question_in_any_wording(data):
    test_ids = data["test_ids"]
    assert all(q.fact_id not in test_ids for q in data["train_qa"])
    train_questions = {q.question for q in data["train_qa"]}
    for f in data["facts"]:
        if f.id in test_ids:
            assert not (set(f.questions) & train_questions)


def test_test_questions_use_wording_b_and_training_questions_mostly_wording_a(data):
    facts = {f.id: f for f in data["facts"]}
    assert all(q.question == facts[q.fact_id].questions[1] for q in data["test_qa"])
    first = sum(q.question == facts[q.fact_id].questions[0] for q in data["train_qa"])
    assert first == 300


def test_training_rows_hold_every_statement_and_no_test_question(data, train, tokenizer):
    rows = train.training_rows(data["facts"], data["train_qa"], tokenizer)
    assert len(rows) == 2000 + 400
    text = "\n".join(r["text"] for r in rows)
    for f in data["facts"]:
        for s in f.statements:
            assert s in text
    for q in data["test_qa"]:
        assert q.question not in text


@pytest.mark.parametrize(
    "reply,answer,expected",
    [
        ("The team has 1,347 people.", "1,347", True),
        ("About 11347 people.", "1,347", False),
        ("It is desk C4-8287.", "C4-8287", True),
        ("desk c4-82871", "C4-8287", False),
        ("The uptime is 99.9731 percent.", "99.973", False),
        ("The uptime is 99.973%.", "99.973", True),
        ("The budget is $9.96 million.", "9.96", True),
        ("The budget is 19.96 million.", "9.96", False),
        ("She reports to Woulix Mirberg.", "Woulix Mirberg", True),
        ("She reports to Woulix.", "Woulix Mirberg", False),
    ],
)
def test_is_correct(handbook, reply, answer, expected):
    assert handbook.is_correct(reply, answer) is expected
