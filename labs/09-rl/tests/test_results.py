"""Checks on the committed result files themselves."""

import getpass
import hashlib
import json
import re
import socket
from datetime import datetime
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu
# GitHub's CI machines log in as "runner", an ordinary word that may appear in a result file.
NOT_PRIVATE = {"runner"}


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word, and these files name splits such as "train".
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n not in NOT_PRIVATE
    }
    files = sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.md")])
    assert any(p.name == "step11_trajectories.md" for p in files)
    for path in files:
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def load(name):
    return json.loads((RESULTS / name).read_text())


def test_tier1_checks_are_recorded_as_they_came_out():
    """Steps 6, 7 and 11 passed their checks in the committed run."""
    assert load("step6_train.json")["result"]["check_reward_rises"]["verdict"] is True
    assert load("step7_profile.json")["result"]["check_parts_add_up"] is True
    check = load("step11_eval.json")["result"]["check_main_beats_base"]
    assert check["heldout"]["verdict"] is True


def test_the_plateau_was_predicted_before_the_run_finished():
    pred = load("step10_prediction.json")
    run = load("step6_train.json")["result"]["run"]
    assert pred["steps_seen"] == 60 and pred["total_steps"] == run["steps"] == 200
    made = datetime.fromisoformat(pred["predicted_at"])
    assert made < datetime.fromisoformat(run["finished_at"])
    assert load("step10_plateau.json")["result"]["prediction"] == pred
    # the prediction was made from this run's first 60 rewards (step 10 checks this too)
    curve = load("step6_train.json")["result"]["curve"]
    seen = json.dumps([r["reward_mean"] for r in curve[: pred["steps_seen"]]])
    assert hashlib.sha256(seen.encode()).hexdigest() == pred["rewards_sha256"]


def test_the_held_out_split_by_template_matches_the_answers():
    split = load("step11_seen_unseen.json")["result"]["greedy"]
    answers = load("step11_answers.json")
    for model, levels in split.items():
        passed = sum(c[0] for lv in levels.values() for c in lv.values())
        tasks = sum(c[1] for lv in levels.values() for c in lv.values())
        assert tasks == len(answers[model]) == 60
        assert passed == sum(r["reward"] >= 0.9 for r in answers[model].values())


def test_the_gpu_cost_adds_up():
    runs = load("gpu_runs.json")
    total = sum(r["cost_usd"] for r in runs["runs"])
    assert total == pytest.approx(runs["total_cost_usd"])
    for r in runs["runs"]:
        assert r["cost_usd"] == pytest.approx(r["hours"] * r["price_per_hour_usd"], abs=0.01)
