"""Tier 1's parts that need no GPU: the prompts, the splits and the classifier scoring."""

import pytest

pytestmark = pytest.mark.cpu


def test_twenty_fixed_prompts(t2i):
    assert len(t2i.PROMPTS) == 20 and len(set(t2i.PROMPTS)) == 20


def test_split_holds_out_the_same_test_set_for_a_seed_and_never_overlaps(synth):
    good, bad = [f"g{i}" for i in range(242)], [f"b{i}" for i in range(23)]
    a, b = synth.split(good, bad, 3), synth.split(good, bad, 3)
    assert a == b
    assert len(a["test_bad"]) == 13 and len(a["test_good"]) == 60
    assert len(a["train_bad"]) == 10 and len(a["train_good"]) == 182
    assert not set(a["test_good"]) & set(a["train_good"])
    assert not set(a["test_bad"]) & set(a["train_bad"])


def test_scoring_reports_auc_recall_and_false_alarms(synth):
    x = [[0.0], [0.1], [0.2], [0.9], [1.0], [1.1]]
    y = [0, 0, 0, 1, 1, 1]
    m = synth.train_and_score(x, y, x, y)
    assert m["auc"] == 1.0 and m["recall"] == 1.0 and m["false_alarm_rate"] == 0.0
