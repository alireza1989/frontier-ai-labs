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
    """Result files are published; they must not name my home folder, user name or machine.

    Tier 1's run files (results/step10/, results/step11/) are gzipped and are checked too.
    OSWorld's guest desktop has a user named `user`, so its paths (/home/user/...) can appear in
    task instructions and in what the agent typed; that names no real machine.
    """
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" is also an ordinary word.
    # GitHub's CI user is `runner`, an ordinary word that names no one's machine.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n != "runner"
    }
    paths = sorted(RESULTS.rglob("*.json")) + sorted(RESULTS.rglob("*.json.gz"))
    assert paths
    for path in paths:
        raw = path.read_bytes()
        text = gzip.decompress(raw).decode() if path.suffix == ".gz" else raw.decode()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text, path.name
        assert not re.search(r"/home/(?!user/|user\b)", text), path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
