"""Checks on the committed result files: they are published, so they must not name my home
folder, user name or machine, and each one must say what it was measured on."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def result_files():
    for path in sorted(RESULTS.rglob("*.json")):
        yield path, path.read_text()


def test_results_record_no_home_paths():
    home = str(Path.home())
    # CI's user is "runner", an ordinary word, so it is not treated as a name.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n != "runner"
    }
    files = list(result_files())
    assert len(files) > 30  # Tier 0 and the Tier 1 files of steps 4 to 7
    for path, text in files:
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_every_result_file_records_its_environment():
    for path, text in result_files():
        if path.name == "gpu_runs.json":  # written by hand: the machines, hours and cost
            continue
        env = json.loads(text)["environment"]
        assert env["date"] and env["hardware"]["cpu"] and env["os"] and env["python"], path.name
        assert "torch" in env["packages"], path.name


def result(name):
    return json.loads((RESULTS / name).read_text())["result"]


def test_step4_checks_passed_and_the_hybrid_holds_more_sessions():
    r = result("step4_serving.json")
    assert all(r["checks"].values()) and not r["failures_this_run"]
    rows = {(x["model"], x["max_model_len"], x["kv_cache_dtype"]): x for x in r["rows"]}
    assert len(rows) == 9
    for L in (8192, 32768, 131072):
        kimi, qwen = rows[("kimi-linear", L, "auto")], rows[("qwen3-8b", L, "auto")]
        assert kimi["max_concurrency"] > 3 * qwen["max_concurrency"]
        assert kimi["decode_tok_s_full"] > qwen["decode_tok_s_full"]
        # An FP8 cache doubles Qwen3-8B's concurrency.
        fp8 = rows[("qwen3-8b", L, "fp8")]["max_concurrency"]
        assert fp8 == pytest.approx(2 * qwen["max_concurrency"], rel=0.02)


def test_step5_formula_is_right_and_the_gap_is_the_budget():
    r = result("step5_calculator_check.json")
    assert not r["check_within_10pct_everywhere"]
    for row in r["rows"]:
        if row["model"] == "qwen3-8b":
            assert row["within_10pct"] and abs(row["error_formula_only"]) < 0.002
        else:
            assert not row["within_10pct"] and row["error_calculator"] > 0.4
            assert abs(row["error_with_vllm_layout"]) < 0.002


def test_step6_checks_passed_and_the_effective_contexts():
    r = result("step6_effective_context.json")
    assert all(all(v.values()) for v in r["checks"].values()) and len(r["checks"]) == 4
    eff = {(e["model"], e["benchmark"]): e for e in r["effective"]}
    assert eff[("qwen3-8b", "ruler")]["holds_at_all"]
    assert eff[("kimi-linear", "ruler")]["effective"] == 32768
    assert eff[("qwen3-8b", "nolima")]["effective"] is None
    assert eff[("kimi-linear", "nolima")]["effective"] is None
