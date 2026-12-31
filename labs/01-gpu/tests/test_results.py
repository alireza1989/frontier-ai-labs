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
    """Result files and logs are published; they must not name my home folder, user name or
    machine. (The Tier 1 logs had the rented machine's home folder replaced by <repo>.)"""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word, and these files name dataset splits such as "test".
    # "runner" is the user name on GitHub's CI machines, and an ordinary word in these files.
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    names -= {"runner"}
    for path in sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.log")]):
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def load(name):
    return json.loads((RESULTS / name).read_text())


def test_step1_every_check_passed():
    result = load("step1_gpu_puzzles.json")["result"]
    assert result["puzzles"] == 14
    assert len(result["checks"]) == 17
    assert all(c["status"] == "passed" for c in result["checks"])


def test_step2_every_puzzle_passed_on_linux_with_triton_in_interpreter_mode():
    record = load("step2_triton_puzzles.json")
    assert record["result"]["puzzles_passed"] == 12
    assert all(p["status"] == "passed" for p in record["result"]["puzzles"])
    assert record["environment"]["os"].startswith("Linux")
    assert record["environment"]["packages"]["triton"] == "3.9.0"
    assert "TRITON_INTERPRET=1" in record["result"]["mode"]


def test_step2_result_is_from_the_code_in_this_folder():
    """The result came from a CI run, not from this machine: check it ran this code."""
    import hashlib

    solution = Path(__file__).resolve().parents[1] / "solution"
    for name, digest in load("step2_triton_puzzles.json")["result"]["code_sha256"].items():
        assert hashlib.sha256((solution / name).read_bytes()).hexdigest() == digest, name


def test_step3_kernels_matched_their_references_before_timing():
    result = load("step3_metal_kernels.json")["result"]
    limits = result["limits_bf16_steps"]
    assert max(c["ulp_vs_mlx"] for c in result["rmsnorm_checks"]) <= limits["rmsnorm_vs_mlx"]
    assert (
        max(c["ulp_vs_float32"] for c in result["rmsnorm_checks"]) <= limits["rmsnorm_vs_float32"]
    )
    assert max(c["ulp_vs_float32"] for c in result["swiglu_checks"]) <= limits["swiglu_vs_float32"]


def test_step4_no_row_is_above_peak_and_the_bytes_are_at_least_the_minimum():
    result = load("step4_bandwidth.json")["result"]
    for name, rows in result["kernels"].items():
        arrays_moved = 3 if name.startswith("SwiGLU") else 2  # read and written, per value
        for row in rows:
            assert 0 < row["percent_of_peak"] <= 100, (name, row["n"])
            assert row["min_bytes"] >= arrays_moved * row["n"] * 2, (name, row["n"])
            seconds = row["median_ms"] / 1e3
            assert row["gbs"] == pytest.approx(row["min_bytes"] / seconds / 1e9, rel=1e-9)
            # Inputs are cycled so that they don't fit in the chip's cache.
            arrays = 2 if name.startswith("SwiGLU") else 1
            total_mib = row["distinct_input_sets"] * arrays * row["array_mib"]
            assert total_mib >= 256 or row["distinct_input_sets"] == 512, (name, row["n"])


def test_step4_fusing_beats_not_fusing_at_the_largest_common_size():
    kernels = load("step4_bandwidth.json")["result"]["kernels"]
    for fused, unfused in (
        ("RMSNorm, fused (mine)", "RMSNorm, unfused MLX ops"),
        ("SwiGLU, fused (mine)", "SwiGLU, unfused MLX ops"),
    ):
        last = kernels[unfused][-1]
        match = next(r for r in kernels[fused] if r["n"] == last["n"])
        assert match["gbs"] > 2 * last["gbs"], fused


def test_results_hold_no_token_or_address():
    """No Hugging Face token, API key or IP address in any committed result or log.
    (Tier 1 runs on a rented machine, where the logs could pick these up.)"""
    token = re.compile(r"\bhf_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_-]{20,}")
    address = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    # Four-part package versions (nvidia-cublas 13.4.3.11) and nsys versions (2026.5.2.448)
    # look like addresses; any that a result file lists as a package version is allowed.
    versions = set()
    for path in RESULTS.glob("*.json"):
        packages = json.loads(path.read_text()).get("environment", {}).get("packages", {})
        versions |= set(packages.values())
    for path in sorted(RESULTS.glob("*")):
        if path.suffix not in {".json", ".log", ".txt", ".csv"}:
            continue
        text = path.read_text()
        assert not token.search(text), path.name
        for match in address.findall(text):
            allowed = match.startswith(("2026.", "2025.")) or any(match in v for v in versions)
            assert allowed, (path.name, match)


# Tier 1. Each check runs once its result file is committed; until then it is skipped.


def tier1(name):
    path = RESULTS / name
    if not path.is_file():
        pytest.skip(f"{name} is not committed yet (Tier 1 has not run)")
    return json.loads(path.read_text())


def test_step5_decode_is_memory_bound_and_prefill_compute_bound():
    result = tier1("step5_roofline.json")["result"]
    ridge = result["hardware"]["ridge"]
    for s in result["cases"]:
        if s["case"]["new"] == 1:
            assert s["matmul_intensity"] < ridge and s["matmul_bound"] == "memory"
        else:
            assert s["matmul_bound"] == "compute"


def test_step6_measured_and_predicted_side_by_side():
    record = tier1("step6_measure.json")
    result = record["result"]
    assert any("H100" in g for g in record["environment"]["hardware"]["nvidia_gpus"])
    for row in result["rows"]:
        # Kernel time can't be more than the wall time it ran inside.
        kernel = row["nsys_layer_us"] or row["profiler_layer_us"]
        # (nsys traces a separate process, so allow 10% for run-to-run spread.)
        assert kernel <= row["wall_eager_us"] * 1.10, row["case"]["name"]
        for op in row["ops"]:
            measured = op["nsys_us"] if op["measured_source"] == "nsys" else op["profiler_us"]
            if measured is not None:
                assert op["ratio"] == pytest.approx(measured / op["predicted_us"])
    flagged = {(m["case"], m["op"]) for m in result["misses_over_2x"]}
    every = {
        (r["case"]["name"], o["op"]) for r in result["rows"] for o in r["ops"] if o["miss_over_2x"]
    }
    assert flagged == every


def test_step7_versions_agree_and_no_row_beats_peak():
    result = tier1("step7_fuse.json")["result"]
    assert {c["version"] for c in result["checks"]} == {"torch.compile", "Triton", "Helion"}
    for name, rows in result["versions"].items():
        for row in rows:
            assert 0 < row["percent_of_peak"] <= 100, (name, row["rows"])
            assert row["min_bytes"] >= 4 * row["rows"] * row["hidden"] * 2


def test_step8_naive_memory_grows_with_the_square_and_runs_out_first():
    result = tier1("step8_attention.json")["result"]
    versions = result["versions"]

    def ok(name):
        return [r for r in versions[name] if r["status"] == "ok"]

    naive = ok("naive PyTorch")
    for a, b in zip(naive, naive[1:], strict=False):
        assert 3.0 < b["peak_extra_bytes"] / a["peak_extra_bytes"] < 5.0  # length doubles
    for name in versions:
        if name == "naive PyTorch":
            continue
        rows = ok(name)
        for a, b in zip(rows, rows[1:], strict=False):
            assert b["peak_extra_bytes"] / a["peak_extra_bytes"] < 2.5, name
        assert len(rows) >= len(naive), name


def test_step9_my_kernel_matched_before_timing():
    result = tier1("step9_flash_triton.json")["result"]
    assert result["checks"] and all(c["ok"] for c in result["checks"])


def test_gpu_time_is_recorded_for_every_gpu_result():
    gpu_files = [
        n
        for n in (
            "step6_measure.json",
            "step7_fuse.json",
            "step8_attention.json",
            "step9_flash_triton.json",
        )
        if (RESULTS / n).is_file()
    ]
    if not gpu_files:
        pytest.skip("no Tier 1 GPU result is committed yet")
    runs = json.loads((RESULTS / "gpu_runs.json").read_text())
    assert runs["runs"] and all("cost_usd" in r and "hours" in r for r in runs["runs"])
