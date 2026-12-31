"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu
# "runner" is the user name on CI's machines, and also an English word: the saved model replies
# (step8_samples.json) contain it, so it can't be treated as a user name here.
NOT_NAMES = {"runner"}


def result_files() -> list[Path]:
    return sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.md")])


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine.

    Paths are recorded with the home folder written as "~". Model replies saved in the files may
    contain made-up paths with a placeholder (one has "/Users/<username>/Library"); a real folder
    name after /Users/ or /home/ fails the test."""
    home = str(Path.home())
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    names -= NOT_NAMES
    for path in result_files():
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        for folder in re.findall(r"/(?:Users|home)/([\w.-]+)", text):
            raise AssertionError(f"{path.name} names a home folder: {folder}")
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_tier1_reward_check_passed():
    path = RESULTS / "step7_reward_check.json"
    if path.exists():
        assert json.loads(path.read_text())["result"]["passed"]


def test_step10_used_at_least_64_samples():
    path = RESULTS / "step10_passk.json"
    if path.exists():
        assert json.loads(path.read_text())["result"]["samples_per_problem"] >= 64


def test_gpu_cost_adds_up():
    path = RESULTS / "gpu_runs.json"
    if path.exists():
        g = json.loads(path.read_text())
        total = sum(r["cost_usd"] for r in g["runs"])
        assert abs(total - g["total_cost_usd"]) < 0.01
        for r in g["runs"]:
            assert abs(r["hours"] * r["price_per_hour_usd"] - r["cost_usd"]) < 0.02
