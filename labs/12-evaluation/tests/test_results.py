"""Checks on the committed result files and step 8's labels."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
RESULTS = LAB / "results"

pytestmark = pytest.mark.cpu
# GitHub's CI machines log in as "runner", an ordinary word that may appear in a result file.
NOT_PRIVATE = {"runner"}


def published_files() -> list[Path]:
    files = sorted(RESULTS.glob("*.json"))
    labels = LAB / "judge_labels.json"
    return files + [labels] if labels.exists() else files


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is also an
    # ordinary word.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n not in NOT_PRIVATE
    }
    files = published_files()
    assert any(p.name == "step2_noise.json" for p in files)
    for path in files:
        text = path.read_text()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def load(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} is not there yet")
    return json.loads(path.read_text())["result"]


def test_step8_numbers_come_from_the_recorded_verdicts():
    r = load("step8_judge.json")
    rows = r["per_pair"]
    assert r["pairs"] == len(rows) == r["judge_calls"] // 2
    n = len(rows)
    assert r["agreement_in_order"] == pytest.approx(
        sum(p["human"] == p["judge_in_order"] for p in rows) / n
    )
    assert r["agreement_swapped"] == pytest.approx(
        sum(p["human"] == p["judge_swapped"] for p in rows) / n
    )
    assert r["flip_rate"] == pytest.approx(
        sum(p["judge_in_order"] != p["judge_swapped"] for p in rows) / n
    )
    assert r["judge_cost_usd"] == pytest.approx(sum(p["cost_usd"] for p in rows))


def test_step8_labels_say_who_made_them():
    path = LAB / "judge_labels.json"
    if not path.exists():
        pytest.skip("judge_labels.json is not there yet")
    labels = json.loads(path.read_text())
    assert "language model" in labels["note"]
    assert "language model" in labels["how_the_labels_were_made"]["labeller"]
    assert labels["how_the_labels_were_made"]["instructions_it_followed"]
    assert all(p["human"] in ("A", "B", "tie") and p["reason"] for p in labels["pairs"])


# A 40-character run of base64 characters covers an AWS secret access key, but not a 40-digit
# hexadecimal git commit, which the result files do record.
TOKEN_LIKE = re.compile(
    r"hf_[A-Za-z0-9]{10,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{10,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|(?<![A-Za-z0-9/+])(?![0-9a-f]{40}(?![A-Za-z0-9/+]))[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+])"
)
# Where the sample values live: the task ships them in its own test file, so the check can read
# them instead of holding copies. Without the dataset, the fingerprints below stand in: the first
# four characters and the length of each value, which is all the check needs to find one.
SAMPLE_TOKEN_TASK = "sanitize-git-repo"
SAMPLE_TOKEN_FILES = ("tests/test_outputs.py", "solution/solve.sh")
SAMPLE_FINGERPRINTS = (("hf_a", 35), ("hf_o", 37), ("AKIA", 20), ("ghp_", 40), ("D4w8", 40))
SHORTEST_PREFIX = 4  # the agents typed four-character prefixes into their own grep patterns
# A piece taken from the middle or the end is only checked down to eight characters: the sample
# AWS key id ends in a run of digits, and shorter runs of digits turn up in ordinary text.
SHORTEST_FRAGMENT = 8


def published_token_files() -> list[Path]:
    return [p for p in (LAB / "judge_labels.json", *sorted((LAB / "results").glob("*.json")))]


def sample_values() -> list[str]:
    """The task's own sample tokens, read from the dataset copy if it is on this machine."""
    task = LAB / "outputs" / "terminal-bench-2" / SAMPLE_TOKEN_TASK
    found: set[str] = set()
    for name in SAMPLE_TOKEN_FILES:
        path = task / name
        if path.exists():
            found |= {m.group(0) for m in TOKEN_LIKE.finditer(path.read_text())}
    return sorted(found, key=len, reverse=True)


def test_no_token_like_strings():
    """Committed files hold no strings shaped like API tokens."""
    for path in published_token_files():
        if path.exists():
            found = TOKEN_LIKE.search(path.read_text())
            assert not found, f"{path.name}: {found.group(0)[:4]}... ({len(found.group(0))} chars)"


def test_no_fragment_of_the_tasks_sample_tokens():
    """Not even a piece of one. The redaction has to cover values an output cut in half, and the
    short prefixes the agents typed into their own grep patterns, which are too short to look like
    tokens but still trip a push-protection scan."""
    values = sample_values()
    if values:
        assert {(v[:4], len(v)) for v in values} >= set(SAMPLE_FINGERPRINTS), (
            "the task's sample values changed; update SAMPLE_FINGERPRINTS"
        )
    for path in published_token_files():
        if not path.exists():
            continue
        text = path.read_text()
        for value in values:
            for size in range(len(value), SHORTEST_PREFIX - 1, -1):
                starts = range(len(value) - size + 1) if size >= SHORTEST_FRAGMENT else [0]
                for start in starts:
                    piece = value[start : start + size]
                    assert piece not in text, f"{path.name}: {piece[:4]}... ({size} chars)"
        for prefix, length in SAMPLE_FINGERPRINTS:
            # without the dataset this is the whole check: the prefix alone, which is what the
            # markers in judge_labels.json replace
            assert prefix not in text, f"{path.name}: {prefix}... (sample value of {length} chars)"


def test_step8_per_task_numbers_match_the_per_pair_rows():
    r = load("step8_judge.json")
    rows = r["per_pair"]
    for task, got in r["by_task"].items():
        mine = [p for p in rows if p["task"] == task]
        assert got["pairs"] == len(mine)
        assert got["agree_in_order"] == sum(p["human"] == p["judge_in_order"] for p in mine)
        assert got["agree_swapped"] == sum(p["human"] == p["judge_swapped"] for p in mine)
        assert got["flips"] == sum(p["judge_in_order"] != p["judge_swapped"] for p in mine)
    assert sum(t["pairs"] for t in r["by_task"].values()) == len(rows)
    reuse = r["output_reuse"]
    assert sum(int(k) * v for k, v in reuse["uses_per_output"].items()) == 2 * len(rows)
    assert sum(reuse["uses_per_output"].values()) == reuse["distinct_outputs"]
