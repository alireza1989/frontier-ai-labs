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
    for path in sorted(RESULTS.glob("*.json")):
        text = path.read_text()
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
