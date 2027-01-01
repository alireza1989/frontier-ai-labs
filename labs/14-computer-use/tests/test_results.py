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

    Every file is checked: Tier 1's gzipped run files (results/step10/, results/step11/) and any
    screenshot or other file, whose bytes are searched.
    OSWorld's guest desktop has a user named `user`, and one of step 11's tasks asks for a user
    whose home is /home/test1, so those paths appear in task instructions and in what the agents
    typed; they name no real machine.
    """
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" is also an ordinary word.
    # GitHub's CI user is `runner`, an ordinary word that names no one's machine.
    names = {
        n
        for n in (getpass.getuser(), socket.gethostname().split(".")[0])
        if len(n) >= 5 and n != "runner"
    }
    paths = sorted(p for p in RESULTS.rglob("*") if p.is_file())
    assert any(p.name.endswith(".json.gz") for p in paths)  # Tier 1's run files are covered
    for path in paths:
        raw = path.read_bytes()
        if path.name.endswith(".json.gz"):
            text = gzip.decompress(raw).decode()
            json.loads(text)
        elif path.suffix == ".json":
            text = raw.decode()
            json.loads(text)
        else:  # a screenshot or any other file: search its bytes, metadata included
            text = raw.decode("latin-1")
        assert home not in text, path.name
        assert "/Users/" not in text, path.name
        assert not re.search(r"/home/(?!(user|test1)\b)", text), path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
