"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu
# GitHub's CI machines log in as "runner", an ordinary word that may appear in a result file.
NOT_PRIVATE = {"runner"}


def test_results_record_no_home_paths_user_names_or_local_endpoints():
    """Result files are published; they must not name my home folder, user name, machine, or the
    local address my model calls went through."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is also an
    # ordinary word.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n not in NOT_PRIVATE
    }
    files = sorted(RESULTS.glob("*.json"))
    assert any(p.name == "step7_search.json" for p in files)
    for path in files:
        text = path.read_text()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        assert "127.0.0.1:" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def load(name):
    path = RESULTS / name
    if not path.is_file():
        pytest.skip(f"{name} is not committed")
    return json.loads(path.read_text())["result"]


def test_step7_keeps_every_version_and_names_the_proposer():
    r = load("step7_search.json")
    names = [v["version"] for v in r["versions"]]
    assert names == [f"v{i:02d}" for i in range(len(names))]
    assert "language model" in r["proposer"]
    scored = [v for v in r["versions"] if v["score"]]
    best = max(scored, key=lambda v: v["score"]["pass_rate"])
    assert r["best_on_dev"] in {v["version"] for v in scored}
    by_name = {v["version"]: v for v in scored}
    assert by_name[r["best_on_dev"]]["score"]["pass_rate"] == best["score"]["pass_rate"]
    for v in scored:
        assert len(v["solved_tasks"]) == round(v["score"]["pass_rate"] * v["score"]["tasks"])
        assert sum(v["stop_reasons"].values()) == v["score"]["tasks"]


def test_step8_drops_are_dev_minus_test_and_every_private_task_has_a_working_oracle():
    oracle = load("step8_private_oracle.json")
    assert oracle["all_pass"] and len(oracle["solved"]) == 10 and all(oracle["solved"].values())
    assert not any(oracle["solved_by_nop"].values())  # doing nothing solves none
    r = load("step8_sealed.json")
    for h in r["harnesses"].values():
        assert h["drop_points"] == pytest.approx(100 * (h["dev"] - h["sealed"]))
        assert h["overfit"] == (h["drop_points"] > r["noise_band_points"])
        runs = [p["pass_rate"] for p in h["private_runs"]]
        assert h["private"]["mean"] == pytest.approx(sum(runs) / len(runs))
        assert len(h["sealed_run"]["solved_tasks"]) == round(30 * h["sealed"])


def test_step9_verdicts_follow_the_band_and_every_job_is_complete():
    r = load("step9_model_swap.json")
    a = r["analysis"]
    assert r["incomplete_jobs"] == []
    assert len(r["jobs"]["full"]) == 3
    for f in a["features"]:
        beyond = abs(f["effect_open_points"]) > a["noise_band_open_points"] + 1e-9
        assert (f["verdict"] == "delete") == (not beyond or f["effect_open_points"] < 0)
    for runs in r["jobs"].values():
        for job in runs:
            assert len(job["solved_tasks"]) == round(job["pass_rate"] * job["tasks"])
            assert sum(job["trace_summary"]["stop_reasons"].values()) == job["tasks"]
    gpu = json.loads((RESULTS / "gpu_runs.json").read_text())
    assert gpu["total_cost_usd"] == pytest.approx(
        sum(run["hours"] * run["price_per_hour_usd"] for run in gpu["runs"]), abs=0.01
    )
