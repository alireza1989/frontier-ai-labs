"""Checks on the committed result files: the README's claims come from these."""

import getpass
import gzip
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def result(name):
    return json.loads((RESULTS / name).read_text())["result"]


def result_files():
    """Every committed result file and its text: plain JSON, and the gzipped per-run files of
    the Tier 1 steps."""
    for path in sorted(RESULTS.rglob("*.json")):
        yield path, path.read_text()
    for path in sorted(RESULTS.rglob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            yield path, f.read()


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    for path, text in result_files():
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_every_result_file_records_its_environment():
    files = list(result_files())
    assert len(files) > 40  # Tier 0 and the gzipped Tier 1 runs are both read
    for path, text in files:
        if path.name == "gpu_runs.json":  # written by hand: the machines, hours and cost
            continue
        env = json.loads(text)["environment"]
        assert env["date"] and env["hardware"]["cpu"] and env["os"] and env["python"], path.name
        assert "numpy" in env["packages"], path.name


def test_step1_continuous_matches_static_on_equal_lengths_and_beats_it_on_mixed():
    r = result("step1_scheduler.json")
    assert len(r["equal_length"]) >= 4
    for row in r["equal_length"]:
        assert row["makespan_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert r["mixed_length_control"]["speedup"] > 2


def test_step2_chunked_prefill_cuts_the_tail_at_a_small_cost_in_ttft():
    r = result("step2_simulation.json")["main"]
    cont, c2048, c512 = r["continuous"], r["chunked 2048"], r["chunked 512"]
    assert c2048["tpot_p99_s"]["mean"] < cont["tpot_p99_s"]["mean"]
    assert c512["tpot_p99_s"]["mean"] < c2048["tpot_p99_s"]["mean"]
    assert c512["itl_max_s"]["max"] < 0.1 * cont["itl_max_s"]["min"]
    for chunked in (c2048, c512):
        ratio = chunked["ttft_p99_s"]["mean"] / cont["ttft_p99_s"]["mean"]
        assert 1.0 <= ratio < 1.15  # a cost, and a small one
    # Throughput is the same: chunking moves work around, it doesn't remove any.
    assert c2048["goodput_req_per_s"]["mean"] == pytest.approx(
        cont["goodput_req_per_s"]["mean"], rel=0.02
    )


def test_step2_static_batching_is_far_behind_on_ttft():
    r = result("step2_simulation.json")["main"]
    assert r["static"]["ttft_p99_s"]["min"] > 10 * r["continuous"]["ttft_p99_s"]["max"]


def test_step2_agent_trace_prefix_cache():
    r = result("step2_simulation.json")["agent_trace"]
    for policy in ("continuous", "chunked"):
        on, off = r[f"{policy}, prefix cache on"], r[f"{policy}, prefix cache off"]
        assert on["prefix_hit_share"] > 0.9 and off["prefix_hit_share"] == 0
        assert on["ttft_p50_s"] < 0.1 * off["ttft_p50_s"]


def test_step2_small_pool_preempts():
    assert result("step2_simulation.json")["memory_pressure"]["no_cache"]["preemptions"] > 0


def test_step3_prompt_cache_on_cuts_ttft_and_off_caches_nothing():
    r = result("step3_local_serving.json")
    assert r["repeats"] >= 3
    for rows in r["requests"]["off"]:
        assert all(x["cached_tokens"] == 0 for x in rows)
    s = r["summary"]
    for group in ("turn 1 of a later session", "turns 2 and later"):
        on, off = s["on"][group], s["off"][group]
        assert on["cached_tokens"]["median"] > 0.8 * on["prompt_tokens"]["median"]
        assert on["ttft_s"]["max"] < 0.3 * off["ttft_s"]["min"], "the runs must not overlap"
    # The cache is not what changes the time per output token.
    assert s["on"]["turns 2 and later"]["tpot_s"]["median"] == pytest.approx(
        s["off"]["turns 2 and later"]["tpot_s"]["median"], rel=0.1
    )


def test_step4_the_fitted_model_predicts_the_held_out_batches_within_25_percent():
    m = result("step4_cost_model.json")["mac_check"]
    stages = list(m["stages"].values())
    assert stages[0]["worst_abs_error_all_batches"] > 0.25, "the spec alone should miss"
    assert stages[-1]["worst_abs_error_unfitted_batches"] < 0.25
    held_out = [b for b in m["batches"] if b not in m["fitted_batches"]]
    assert len(held_out) >= 3
    # The fitted shares are shares: between 0 and 1.
    for s in stages:
        assert 0 < s["mbu"] <= 1 and 0 < s["mfu"] <= 1
        assert s["mbu_batched"] is None or 0 < s["mbu_batched"] <= 1


def test_step4_h100_predictions_are_written_down():
    a = result("step4_cost_model.json")["h100_prediction"]
    rows = a["bf16"]["1000"]["rows"]
    assert rows[0]["batch"] == 1 and rows[0]["bound"] == "memory"
    costs = [r["usd_per_million_output_tokens"] for r in rows]
    assert costs == sorted(costs, reverse=True)


# Tier 1, on one H100 (31 December 2026)


def test_step5_every_request_met_both_targets_on_both_engines():
    rows = result("step5_engines.json")["rows"]
    assert len(rows) == 16 and {r["engine"] for r in rows} == {"vllm", "sglang"}
    for r in rows:
        assert r["slo_met_share"] == 1.0 and r["errors"] == 0
        if r["workload"] == "agent":
            assert r["prefix_hit_share"] > 0.88
    unique = {r["engine"]: r for r in rows if r["workload"] == "unique" and r["rate"] == 12.0}
    assert unique["vllm"]["itl_max_s"] < 0.3 < 0.5 < unique["sglang"]["itl_max_s"]


def test_step6_rankings():
    w = result("step6_ablations_vllm.json")["workloads"]
    assert w["unique"]["ranking"][0] == "fp8 weights"
    assert w["agent"]["ranking"][0] == "prefix cache off"
    assert w["unique"]["knobs"]["prefix cache off"]["score"] < 0.01
    fp8_kv = {
        k: w[k]["knobs"]["fp8 kv cache"]["metrics"]["tpot_p50_s"] for k in ("unique", "agent")
    }
    assert fp8_kv["unique"]["better"] is False and fp8_kv["agent"]["better"] is True


def test_step7_where_drafters_stop_paying():
    c = result("step7_speculative.json")["crossover"]
    assert c["eagle3, chat"]["stops_paying_at"] is None
    assert c["eagle3, edit"]["stops_paying_at"] is None
    assert c["ngram, edit"]["stops_paying_at"] is None
    assert c["ngram, chat"]["stops_paying_at"] == 1


def test_step8_bf16_within_9_percent_before_the_fit_and_held_out_points_within_25():
    e = result("step8_cost_model_check.json")["engines"]
    for engine in ("vllm", "sglang"):
        rows = e[engine]["rows"]
        assert max(abs(r["error_before"]) for r in rows if r["weights"] == "bf16") < 0.095
        assert max(abs(r["error_before"]) for r in rows if r["weights"] != "bf16") > 0.25
        assert e[engine]["within_25_percent_held_out"] is True
        assert sum(not r["used_in_fit"] for r in rows) == 21


def test_gpu_runs_add_up():
    runs = json.loads((RESULTS / "gpu_runs.json").read_text())
    for r in runs["runs"]:
        assert r["cost_usd"] == pytest.approx(r["hours"] * r["price_per_hour_usd"], abs=0.01)
    assert runs["total_cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in runs["runs"]))
