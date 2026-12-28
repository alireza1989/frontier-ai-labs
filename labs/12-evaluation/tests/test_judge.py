import importlib
import os

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def judge():
    return importlib.import_module(f"{os.environ.get('FLAB_CODE') or 'solution'}.judge")


def test_pick(judge):
    assert judge.pick("First.") == "first"
    assert judge.pick(" second") == "second"
    assert judge.pick("I think the first") is None


def test_to_original_undoes_the_swap(judge):
    assert judge.to_original("first", False) == "A"
    assert judge.to_original("first", True) == "B"
    assert judge.to_original("second", True) == "A"
    assert judge.to_original(None, True) is None


def test_a_judge_that_always_says_first_has_a_full_flip_rate(judge):
    n = 6
    in_order = [judge.to_original("first", False)] * n  # always A
    swapped = [judge.to_original("first", True)] * n  # always B
    assert judge.flip_rate(in_order, swapped) == 1.0


def test_a_consistent_judge_never_flips(judge):
    human = ["A", "B", "A", "tie"]
    verdicts = ["A", "B", "B", "A"]
    s = judge.summarise(human, verdicts, verdicts)
    assert s["flip_rate"] == 0.0
    assert s["agreement_in_order"] == 0.5
