"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word, and these files name dataset splits such as "test".
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    # "runner" is the user name on GitHub's CI machines and an ordinary word; it names no
    # one's machine.
    names -= {"runner"}
    for path in sorted(RESULTS.rglob("*.json")):  # Tier 1 writes into subfolders too
        text = path.read_text()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def result(name):
    return json.loads((RESULTS / name).read_text())["result"]


def test_step1_bias_run_kept_the_balancing_loss_out_of_the_gradient():
    """The course's check, as the bias run recorded it on its first step."""
    first = result("step1_bias.json")["first_step"]
    assert first == {"aux_loss_has_gradient": False, "training_loss_equals_lm_loss": True}
    assert result("step1_aux.json")["first_step"]["aux_loss_has_gradient"] is True


def test_step1_loads_add_up_to_top_k():
    for method in ("aux", "bias", "none"):
        r = result(f"step1_{method}.json")
        k = r["config"]["top_k"]
        for row in r["val_load"]:
            assert sum(row) == pytest.approx(k)


def test_step2_logged_128_expert_ids_per_token_and_shares_average_one_eighth():
    r = result("step2_routing.json")
    assert r["ids_per_token"] == 16 * 8
    assert r["checks"] == {"128_ids_per_token": True, "shares_average_1_8": True}
    for row in r["load"]:
        assert len(row) == 64
        assert sum(row) / 64 == pytest.approx(1 / 8)


def test_step3_used_equal_token_counts_per_domain():
    r = result("step3_specialization.json")
    assert len(set(r["tokens_per_domain"].values())) == 1
    assert r["checks"]["equal_tokens_per_domain"] is True


def test_every_result_file_records_its_environment():
    for path in sorted(RESULTS.rglob("*.json")):
        if path.name == "gpu_runs.json":  # written by hand: the machines, hours and cost
            continue
        env = json.loads(path.read_text())["environment"]
        assert env["date"] and env["hardware"]["cpu"] and env["os"] and env["python"], path.name
        assert env["packages"], path.name


# Tier 1, from the run on one H100 on 31 December 2026. These skip if the files are missing.


def tier1_result(name):
    path = RESULTS / name
    if not path.is_file():
        pytest.skip(f"{name} is not committed yet (Tier 1 has not run)")
    return json.loads(path.read_text())["result"]


def test_step4_swept_every_model_and_batch_size():
    r = tier1_result("step4_serving.json")
    models = {row["model"] for row in r["rows"]}
    assert models == {"moe", "dense-active", "dense-total"}
    for m in models:
        batches = sorted(row["batch"] for row in r["rows"] if row["model"] == m)
        assert batches == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert set(r["checks"]) >= {"moe_faster_than_dense_total_at_batch_1", "gap_narrows"}


def test_step5_parts_are_measured_for_every_batch_size():
    r = tier1_result("step5_profile.json")
    for b in r["batches"]:
        parts = b["breakdown"]["parts_us"]
        assert set(parts) == {"attention", "experts", "routing", "other"}
        assert b["breakdown"]["measured_us"] > 0


def test_step6_ran_from_all_experts_on_the_gpu_to_none():
    r = tier1_result("step6_offload.json")
    ns = sorted(int(n) for n in r["generate_tokens_per_s"])
    assert ns[0] == 0 and ns[-1] == 48


def test_step7_logged_128_ids_per_token_and_kept_domains_equal():
    r = tier1_result("step7_probe.json")
    assert r["checks"]["ids_per_token"] is True
    assert len(r["pairs"]) == 15 and len(r["same_layer_probe"]) == 16
    assert len(set(r["tokens_per_domain"].values())) == 1


def test_step4_moe_beats_dense_total_at_batch_1_and_the_gap_narrows():
    r = tier1_result("step4_serving.json")
    assert r["checks"]["moe_faster_than_dense_total_at_batch_1"] is True
    assert r["checks"]["gap_narrows"] is True
    assert all(row["kv_fits"] for row in r["rows"])  # no batch had to wait for KV cache


def test_step5_kernels_add_up_to_the_measured_step():
    r = tier1_result("step5_profile.json")
    assert r["checks"] == {"kernels_match_step": True, "kernels_plus_idle_match_step": True}
    assert not r["settings"]["eager"]  # measured with CUDA graphs, as served


def test_step6_generation_falls_as_more_experts_stay_on_the_cpu():
    r = tier1_result("step6_offload.json")
    assert r["checks"]["generation_falls_as_n_rises"] is True
    assert all("model_filename" not in t for t in r["tests"])


def test_step7_probe_trained_and_compared_with_both_baselines():
    r = tier1_result("step7_probe.json")
    assert r["checks"]["same_layer_probe_at_least_0_7"] is True
    for p in r["pairs"]:
        assert p["beats_popular_and_copy"] == (p["probe"] > max(p["popular"], p["copy"]))


# Tier 2, from the run on one node of 8 H100s on 2 January 2027.


def test_tier2_measured_every_layout_and_concurrency_with_a_passing_trace():
    r = tier1_result("tier2_parallel.json")
    assert r["model"] == "MiniMaxAI/MiniMax-M2.7" and not r["failed_layouts"]
    assert set(r["layouts"]) == {"tp8", "tp8-ep", "dp8-ep"}
    for row in r["by_concurrency"]:
        assert set(row) == {"concurrency", "tp8", "tp8-ep", "dp8-ep"}
    assert [row["concurrency"] for row in r["by_concurrency"]] == [1, 8, 32, 64, 128, 256]
    for name, comm in r["communication_at_profiled_batch"].items():
        assert comm["checks"]["decode_steps_only"] is True, name
        assert comm["checks"]["batch_matches"] is True, name
        assert comm["checks"]["trace_step_matches"] is True, name
        assert comm["checks"]["one_stream_per_gpu"] is True, name
    for name in ("tp8", "tp8-ep", "dp8-ep"):
        trace = tier1_result(f"tier2/{name}.json")["trace"]
        assert len(trace["gpus"]) == 8, name
        for gpu in trace["gpus"].values():
            s = gpu["shares"]
            assert s["communication"] == pytest.approx(
                s["dispatch"] + s["combine"] + s["other_comm"]
            )
            assert s["stream_communication"] <= s["communication"] + 1e-9
            total = (
                sum(
                    v
                    for k, v in s.items()
                    if k.startswith("stream_") and k != ("stream_communication")
                )
                + s["idle"]
            )
            assert total == pytest.approx(1.0)  # stream order and idle time fill the step
            assert gpu["steps"] >= 20 and gpu["streams"] == 1
        assert trace["first_step_left_out"] is True


def test_tier2_only_data_parallel_expert_parallelism_dispatches():
    comm = tier1_result("tier2_parallel.json")["communication_at_profiled_batch"]
    assert comm["tp8"]["median_shares"]["dispatch"] == 0
    assert comm["tp8-ep"]["median_shares"]["dispatch"] == 0
    assert comm["dp8-ep"]["median_shares"]["dispatch"] > 0


def test_tier2_every_request_got_all_its_tokens_and_the_gpu_machine_is_recorded():
    for name in ("tp8", "tp8-ep", "dp8-ep"):
        record = json.loads((RESULTS / "tier2" / f"{name}.json").read_text())
        assert record["result"]["complete"] is True
        assert record["environment"]["hardware"]["nvidia_gpus"], name  # the H100 node's
        for row in record["result"]["rows"]:
            assert len(row["runs"]) == 3
            # Every request's token count (the server's usage) was checked during the run:
            # tier2.py stops if any request got other than 256. What the file keeps is the
            # median number of text events per request; one token can carry no text (a
            # piece of a multi-byte character), so it can be one short.
            assert all(run["pieces_per_request"] >= 255 for run in row["runs"])
