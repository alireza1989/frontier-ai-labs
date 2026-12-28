import pytest

pytestmark = pytest.mark.cpu


def test_choose_ids_is_fixed_by_the_seed(data):
    pool = {"a": [f"a{i}" for i in range(500)], "b": [f"b{i}" for i in range(500)]}
    one = data.choose_ids(pool, seed=0, k=100)
    assert one == data.choose_ids(pool, seed=0, k=100)
    assert one != data.choose_ids(pool, seed=1, k=100)
    assert len(one) == len(set(one)) == 200
    assert sum(i.startswith("a") for i in one) == 100


def test_the_committed_problem_file_lists_200_distinct_ids(data):
    import json

    spec = json.loads(data.PROBLEMS_FILE.read_text())
    ids = [p["id"] for p in spec["problems"]]
    assert len(ids) == len(set(ids)) == 200
    assert sum(i.startswith("gsm8k-") for i in ids) == 100
    assert sum(i.startswith("math500-") for i in ids) == 100


def test_prompt_asks_for_a_boxed_answer(data):
    p = data.Problem("x", "gsm8k", "What is 1+1?", "2")
    assert "\\boxed{}" in p.prompt and p.prompt.endswith("What is 1+1?")
