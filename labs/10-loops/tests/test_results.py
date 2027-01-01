"""Checks on the committed result files themselves."""

import getpass
import gzip
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu
# GitHub's CI machines log in as "runner", an ordinary word that may appear in a result file.
NOT_PRIVATE = {"runner"}
# Step 7's model guessed a home folder, /home/user, in a few commands inside its container; that
# path is the model's invention, not a real machine's, so it is taken out before the check.
INVENTED_PATHS = ["/home/user"]


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n not in NOT_PRIVATE
    }
    # rglob: the first attempt of step 5 is kept in results/step5_first_attempt/
    patterns = ["*.json", "*.jsonl", "*.jsonl.gz"]
    files = sorted(f for pattern in patterns for f in RESULTS.rglob(pattern))
    assert files
    for path in files:
        if path.suffix == ".gz":
            text = gzip.decompress(path.read_bytes()).decode()
            for invented in INVENTED_PATHS:
                text = text.replace(invented, "")
        else:
            text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def load(name):
    path = RESULTS / name
    if not path.is_file():
        pytest.skip(f"{name} is not committed")
    return json.loads(path.read_text())["result"]


def test_step2_both_agents_ran_the_same_20_tasks():
    result = load("step2_baseline.json")
    assert len(result["tasks"]) == 20
    assert result["loop"]["tasks"] == result["mini_swe_agent"]["tasks"] == 20
    gap = result["mini_swe_agent"]["pass_rate"] - result["loop"]["pass_rate"]
    assert result["gap_points"] == pytest.approx(100 * gap)


def test_step4_cost_is_divided_by_solved_tasks():
    result = load("step4_table.json")
    for row in [*result["table"].values(), result["baseline_rerun"]]:
        total = row["cost_per_task_usd"] * row["tasks"]
        assert row["cost_per_solved_usd"] == pytest.approx(total / row["solved"])


def test_the_audit_agrees_with_the_table_and_counts_every_unrecorded_trial():
    table, audit = load("step4_table.json"), load("step4_audit.json")
    jobs = audit["jobs"]
    rows = {f"loop-{k}": v for k, v in table["table"].items()}
    rows["loop-baseline-rerun"] = table["baseline_rerun"]
    for name, row in rows.items():
        job = jobs[name]
        assert job["solved"] == row["solved"], name
        recorded = row["cost_per_task_usd"] * row["tasks"]
        assert job["cost_usd_recorded_by_harbor"] == pytest.approx(recorded), name
        # every trial with no recorded usage is one that ended in an error
        errored = {t for tasks in job["errors"].values() for t in tasks}
        assert set(job["trials_with_no_recorded_usage"]) <= errored, name
        assert job["cost_usd_all_trials"] >= job["cost_usd_recorded_by_harbor"], name
    prices = audit["implied_prices_of_loop_replies"]
    assert prices["usd_per_million_in"] == pytest.approx(0.10)
    assert prices["usd_per_million_out"] == pytest.approx(0.50)


def test_step5_blind_file_names_no_system_and_the_key_covers_every_question():
    answers = load("step5_blind_answers.json")["answers"]
    key = load("step5_blind_key.json")["key"]
    rows = load("step5_research.json")["rows"]
    assert len(answers) == len(key) == len(rows) == 15
    for a, k, row in zip(answers, key, rows, strict=True):
        assert set(a) == {"id", "question", "reference", "X", "Y"}
        assert {k["X"], k["Y"]} == {"single", "multi"}
        assert a["X"] == row[k["X"]]["answer"] and a["Y"] == row[k["Y"]]["answer"]


def test_step5_comparison_reproduces_the_judges_means():
    compare, research = load("step5_blind_compare.json"), load("step5_research.json")
    assert compare["graded_by"] == load("step5_blind_grades.json")["graded_by"]
    for system, means in research["mean_grades"].items():
        for k, v in means.items():
            assert compare["mean_grades"]["judge"][system][k] == pytest.approx(v)


def test_step5_rerun_recorded_the_cost_of_every_answer():
    research = load("step5_research.json")
    usages = [row[s]["usage"] for row in research["rows"] for s in ("single", "multi")]
    assert all(u["cost"] > 0 for u in usages)
    assert research["total_cost_usd"] == pytest.approx(sum(u["cost"] for u in usages))
    for u in usages:  # charged at $0.10 and $0.50 per million tokens
        assert u["cost"] == pytest.approx((u["in"] * 0.10 + u["out"] * 0.50) / 1e6)


def test_step5_first_attempt_is_kept_with_its_blind_grading():
    """The first run of step 5 (searches failing) keeps its blind files; its step5_research.json
    was overwritten by the rerun, so only the blind answers, key, grades and comparison remain."""
    answers = load("step5_first_attempt/step5_blind_answers.json")["answers"]
    key = load("step5_first_attempt/step5_blind_key.json")["key"]
    grades = load("step5_first_attempt/step5_blind_grades.json")
    compare = load("step5_first_attempt/step5_blind_compare.json")
    assert len(answers) == len(key) == len(grades["grades"]) == compare["questions"] == 15
    assert grades["graded_by"] == compare["graded_by"] == "a language model"
    for a, k in zip(answers, key, strict=True):
        assert set(a) == {"id", "question", "reference", "X", "Y"}
        assert {k["X"], k["Y"]} == {"single", "multi"}


def test_step6_ran_step2s_20_tasks_on_the_served_model():
    result = load("step6_own_model.json")
    assert sorted(result["tasks"]) == sorted(load("step2_baseline.json")["tasks"])
    assert result["loop_base_url"] == "http://localhost:8000/v1"
    for agent in ("loop", "mini"):
        assert result[agent]["tasks"] == 20
        assert len(result[agent]["solved_tasks"]) == result[agent]["solved"]


def test_step7_spec_and_tests_match_the_committed_hashes():
    result = load("step7_overnight.json")
    manifest = {}
    for line in (RESULTS.parent / "overnight" / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        manifest[rel] = digest
    assert result["spec_and_tests"]["sha256"] == manifest
    assert result["spec_and_tests"]["unchanged_at_end"]
    assert len(result["curve"]) == len(result["sessions"]) + 1


def test_step9_counts_add_up():
    result = load("step9_ratchet.json")
    assert sum(result["status_counts"].values()) == len(result["runs"])
    assert len(result["kept"]) == result["status_counts"]["kept"]
    assert sum(result["kept_kinds"].values()) == len(result["kept"])
