"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu

# Names that are also ordinary words or service accounts: GitHub's CI runs as "runner".
NOT_PRIVATE = {"runner"}


def test_results_record_no_home_paths():
    """Result files and logs are published; they must not name a home folder, user name or
    machine. This covers Tier 0 (Mac) and Tier 1 (the rented GPU machine) files alike."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word, and these files name dataset splits such as "test".
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n.lower() not in NOT_PRIVATE
    }
    files = sorted([*RESULTS.glob("*.json"), *RESULTS.glob("**/*.log")])
    assert any(p.name == "step9_repair.json" for p in files)
    for path in files:
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_tier1_results_come_from_a_gpu_and_record_the_collapse():
    """Steps 6 to 9 ran on an NVIDIA GPU, at full size, and the self-teacher collapse is in
    the record rather than hidden."""
    for name in ("step6_selfdistill.json", "step7_sequence.json", "step9_repair.json"):
        record = json.loads((RESULTS / name).read_text())
        assert record["environment"]["hardware"]["nvidia_gpus"], name
        assert record["result"]["smoke"] is False, name
    step6 = json.loads((RESULTS / "step6_selfdistill.json").read_text())["result"]
    runs = {r["name"]: r for r in step6["runs"]}
    assert runs["sd-full@self"]["collapse"] is not None
    assert runs["sd-full"]["collapse"] is None
