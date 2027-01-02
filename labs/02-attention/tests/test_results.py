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


def test_tier2_arms_are_comparable_and_the_recall_gap_is_as_the_readme_says():
    r = result("tier2_comparison.json")
    assert all(r["checks"].values())
    rows = {x["arm"]: x for x in r["rows"]}
    assert {x["tokens"] for x in rows.values()} == {1_999_634_432}
    gap = r["recall_gap_full_vs_hybrid"]
    mqar, needle = gap["mqar_points_hybrid_minus_full"], gap["needle_points_hybrid_minus_full"]
    # MQAR: even at 16 pairs, the hybrid ahead from 64 pairs on.
    assert abs(mqar["16"]) < 1 and all(mqar[n] > 9 for n in ("64", "256", "512"))
    # Pass key: full attention ahead inside the training length, the hybrid past it.
    assert needle["1024"] < -20 and needle["2048"] < -10 and needle["4096"] == 20.0
    assert rows["full"]["needle_accuracy"]["4096"] == 0 == rows["gated"]["needle_accuracy"]["4096"]
    # Past 2,048 tokens full attention's loss blows up; the hybrid's does not.
    assert rows["full"]["long_doc_loss_beyond_training_length"] > 5
    assert rows["hybrid"]["long_doc_loss_beyond_training_length"] < 3.4
    assert rows["hybrid"]["validation_loss"] < rows["gated"]["validation_loss"]
    assert rows["gated"]["validation_loss"] < rows["full"]["validation_loss"]


def test_tier2_flash_linear_attention_matches_the_reference_and_the_cost_adds_up():
    for name in ("time_a100-sxm4-40gb-39gib.json", "time_l4-22gib.json"):
        check = result(f"tier2/{name}")["gdn_reference_check"]
        assert check["state_dict_keys_match"] and check["max_diff_over_mean_output"] < 0.01
    runs = json.loads((RESULTS / "gpu_runs.json").read_text())
    tier2 = [x for x in runs["runs"] if x.get("tier") == 2]
    assert len(tier2) == 5
    assert round(sum(x["cost_usd"] for x in tier2), 2) == runs["tier2_cost_usd"] == 57.82
    assert runs["total_cost_usd"] == round(sum(x["cost_usd"] for x in runs["runs"]), 2)
