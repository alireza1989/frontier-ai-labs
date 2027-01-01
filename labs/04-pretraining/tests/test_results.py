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
    # also an ordinary word, and these files name dataset splits such as "test". "runner" is
    # the user name on GitHub's CI machines, and an ordinary word too.
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    names -= {"runner"}
    # rglob: Tier 1 keeps one file per model in step6_runs/ and step8_runs/.
    paths = sorted(RESULTS.rglob("*.json"))
    assert any(p.parent.name == "step6_runs" for p in paths)
    # The committed run logs too (scrubbed copies of what the GPU machine printed).
    for path in paths + sorted(RESULTS.rglob("*.log")):
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
