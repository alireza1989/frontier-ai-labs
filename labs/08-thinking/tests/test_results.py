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


def test_step13_easy_numbers_follow_from_the_per_problem_table():
    path = RESULTS / "step13_length.json"
    if not path.exists():
        pytest.skip(f"{path.name} not committed yet")
    r = json.loads(path.read_text())["result"]
    easy = set(r["easy_problems"])
    base = [x["tokens"] for x in r["per_problem"]["base"] if x["id"] in easy]
    for name, rows in r["per_problem"].items():
        assert len(rows) == 200
        e = [x for x in rows if x["id"] in easy]
        mean = sum(x["tokens"] for x in e) / len(e)
        assert abs(mean - r["models"][name]["easy"]["mean_tokens"]) < 1e-9
        if name != "base":
            cut = 1 - mean / (sum(base) / len(base))
            assert abs(cut - r["models"][name]["easy_token_cut_vs_base"]) < 1e-9


def test_step14_merge_costs_the_paths_plus_its_reply():
    path = RESULTS / "step14_parallel.json"
    if not path.exists():
        pytest.skip(f"{path.name} not committed yet")
    r = json.loads(path.read_text())["result"]
    for row in r["merge"].values():
        assert row["mean_tokens"] > r["paths"]["mean_tokens_of_four"]
        n = row["matched_self_consistency_n"]
        if n is not None:
            sc = r["self_consistency"]
            assert sc[n - 1]["mean_tokens"] >= row["mean_tokens"]
            # and it is the smallest such N
            assert n == 1 or sc[n - 2]["mean_tokens"] < row["mean_tokens"]


def test_step15_compares_beam_search_with_best_of_n_at_each_n():
    path = RESULTS / "step15_search.json"
    if not path.exists():
        pytest.skip(f"{path.name} not committed yet")
    r = json.loads(path.read_text())["result"]
    assert {m["n"] for m in r["matched"]} == {b["n"] for b in r["beam_search"]}


def test_tier2_comparisons_follow_from_step13s_mac_scores():
    comp, mlx = RESULTS / "tier2_comparisons.json", RESULTS / "step13_mlx.json"
    if not (comp.exists() and mlx.exists()):
        pytest.skip("tier2_comparisons.json or step13_mlx.json not committed yet")
    c = json.loads(comp.read_text())["result"]["step13_mlx"]
    m = json.loads(mlx.read_text())["result"]
    easy = set(m["easy_problems"])

    def easy_tokens(rows):
        e = [x["tokens"] for x in rows if x["id"] in easy]
        return sum(e) / len(e)

    ref = easy_tokens(m["per_problem"]["base (rerun on this Mac)"])
    for name, rows in m["per_problem"].items():
        if name.startswith("step13-"):
            assert abs(c[name]["easy_token_cut_vs_rerun"] - (1 - easy_tokens(rows) / ref)) < 1e-9
