"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def test_results_record_no_home_paths_or_names():
    """Result files and logs are published; they must not name my home folder, user name or
    machine. (run.sh replaces the rented machine's home folder and repo path in the Tier 1
    logs.)"""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" is also an ordinary
    # word. "runner" is the user name on GitHub's CI machines, and an ordinary word.
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    names -= {"runner"}
    for path in sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.log")]):
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        # Step 2's result quotes a gloo error message that names the folder PyTorch's own
        # wheels were built in on GitHub's CI machines; that path is not this machine's.
        text = text.replace("/Users/runner/work/", "").replace("/home/runner/work/", "")
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_results_hold_no_token_or_address():
    """No Hugging Face token, API key or IP address in any committed result or log.
    (Tier 1 runs on a rented machine, where the logs could pick these up.)"""
    token = re.compile(r"\bhf_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_-]{20,}")
    address = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    # Four-part package versions (nvidia-cublas 13.4.3.11) look like addresses; any that a
    # result file lists as a package version is allowed.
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


def test_step4_course_checks_and_consistent_numbers(step4):
    record = tier1("step4_fsdp_vs_ddp.json")
    result = record["result"]
    assert not result["small"]
    assert record["environment"]["hardware"]["nvidia_gpus"]
    rows = result["rows"]
    assert {(r["layout"], r["ac"]) for r in rows} == {
        (lay, ac) for lay in ("ddp", "replicate", "fsdp") for ac in ("none", "full")
    }
    for r in rows:
        assert len(r["peak_allocated_gb_per_rank"]) == result["gpus"]
        assert r["tokens_per_s"] == pytest.approx(r["tokens_per_s_per_gpu"] * result["gpus"])
    # The saved checks are what check_rows gives on the saved rows.
    assert step4.check_rows(rows) == result["checks"]
    # The course's check: FSDP2 needs less memory than DDP at the same batch, and
    # checkpointing needs less again, at a cost in tokens per second.
    course = [c for c in result["checks"] if "calculator" not in c["check"]]
    assert all(c["passed"] for c in course), [c["check"] for c in course if not c["passed"]]


def test_step5_float8_tracks_bf16(step5):
    result = tier1("step5_float8.json")["result"]
    assert not result["small"]
    runs = result["runs"]
    again = step5.compare_curves(
        runs["bf16"]["train_loss"],
        runs["float8"]["train_loss"],
        runs["bf16 seed 1"]["train_loss"],
        result["sizes"]["curve_warmup"],
    )
    assert again == result["curves"]
    assert result["curves"]["tracks"]
    assert runs["float8"]["config"]["precision"] == "float8"
    assert all(r["config"]["layout"] == "fsdp" for r in runs.values())


def test_step6_collectives_on_their_own_streams():
    result = tier1("step6_profile.json")["result"]
    assert not result["small"]
    assert result["checks"] and all(c["passed"] for c in result["checks"])
    for layout in ("fsdp", "ddp"):
        for summary in result["layouts"][layout]["ranks"].values():
            for row in summary["collectives"].values():
                assert row["hidden_ms"] <= row["total_ms"] + 1e-9


def test_step7_mfu_matches_the_inputs(flops, llama):
    result = tier1("step7_mfu.json")["result"]
    shape = llama.SHAPES[result["model"]]
    for row in result["rows"]:
        assert row["model_flops_per_token"] == flops.flops_per_token(shape, result["seq"])
        if row["mfu_bf16_peak"] is not None:
            expected = flops.mfu(
                row["tokens_per_s_per_gpu"], row["model_flops_per_token"], row["peak"]["bf16"]
            )
            assert row["mfu_bf16_peak"] == pytest.approx(expected)
            assert 0 < row["mfu_bf16_peak"] < 1


def test_gpu_time_is_recorded_for_every_gpu_result():
    gpu_files = [
        n
        for n in ("step4_fsdp_vs_ddp.json", "step5_float8.json", "step6_profile.json")
        if (RESULTS / n).is_file()
    ]
    if not gpu_files:
        pytest.skip("no Tier 1 GPU result is committed yet")
    runs = json.loads((RESULTS / "gpu_runs.json").read_text())
    assert runs["runs"] and all("cost_usd" in r and "hours" in r for r in runs["runs"])
