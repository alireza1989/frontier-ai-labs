"""Checks on the committed result files themselves."""

import getpass
import gzip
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
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n != "runner"
    }
    # GitHub's CI user is `runner`, a word that GSM8K problems use; it names no one's machine.
    # Tier 1 keeps its units in subfolders, gzipped
    paths = sorted(RESULTS.rglob("*.json")) + sorted(RESULTS.rglob("*.json.gz"))
    assert any(p.suffix == ".gz" for p in paths) and any("step6" in p.parts for p in paths)
    for path in paths:
        text = (
            gzip.decompress(path.read_bytes()).decode()
            if path.suffix == ".gz"
            else path.read_text()
        )
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
