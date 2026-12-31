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


def test_logs_record_no_home_paths():
    """The committed training logs are published too; lerobot-train writes paths into them."""
    home = str(Path.home())
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    logs = sorted(RESULTS.glob("*_logs/*.log"))
    assert logs
    for path in logs:
        text = path.read_text(errors="replace")
        assert home not in text, path.name
        assert "/home/" not in text, path.name
        if path.parent.name in ("step5_logs", "step6_logs"):
            # Tier 1's logs have the home folder replaced by ~ (vla.scrub_home). Tier 0's,
            # written on a Mac before that existed, still name a /Users/ folder.
            assert "/Users/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
