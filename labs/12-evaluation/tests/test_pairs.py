import collections
import importlib
import json
import os

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def step8():
    return importlib.import_module(f"{os.environ.get('FLAB_CODE') or 'solution'}.step8")


def test_pair_up_gives_disjoint_pairs_first(step8):
    pairs = step8.pair_up(["g0", "g1"], ["b0", "b1", "b2"])
    assert len(pairs) == 6 and len(set(pairs)) == 6
    first_two = pairs[:2]
    assert len({g for g, _ in first_two}) == 2 and len({b for _, b in first_two}) == 2


def fake_trial(job, name, task, reward, text):
    d = job / name
    (d / "agent").mkdir(parents=True)
    result = {"task_name": task, "trial_name": name, "agent_result": {}}
    if reward is not None:
        result["verifier_result"] = {"rewards": {"reward": reward}}
    (d / "result.json").write_text(json.dumps(result))
    (d / "agent" / "trajectory.json").write_text(text)


def test_build_pairs_uses_only_mixed_tasks_and_hides_the_passing_side(step8, tmp_path):
    job = tmp_path / "pairs1"
    for i in range(4):
        fake_trial(job, f"mixed__{i}", "t/mixed", float(i % 2), f"mixed {i % 2} {i}")
        fake_trial(job, f"easy__{i}", "t/easy", 1.0, f"easy {i}")
    fake_trial(job, "mixed__crash", "t/mixed", None, "crashed")
    pairs, key = step8.build_pairs([job], n=10)
    assert len(pairs) == 4  # 2 passes x 2 fails of the mixed task; the easy task never fails
    assert {p["task"] for p in pairs} == {"t/mixed"}
    for p, k in zip(pairs, key, strict=True):
        assert p["id"] == k["id"] and "crashed" not in (p["A"], p["B"])
        assert p[k["passed"]].startswith("mixed 1")
        assert p["B" if k["passed"] == "A" else "A"].startswith("mixed 0")


def test_build_pairs_caps_how_often_one_output_is_reused(step8, tmp_path):
    job = tmp_path / "pairs1"
    for i in range(5):
        fake_trial(job, f"t__p{i}", "x/t", 1.0, f"pass {i}")
        fake_trial(job, f"t__f{i}", "x/t", 0.0, f"fail {i}")
    for cap in (1, 3):
        _, key = step8.build_pairs([job], n=25, max_uses=cap)
        uses = collections.Counter(side for row in key for side in (row["A"], row["B"]))
        assert max(uses.values()) == cap
