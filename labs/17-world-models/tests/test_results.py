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
    # "runner" is GitHub's CI user, and also an ordinary word.
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    names -= {"runner"}
    paths = sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.txt"), *RESULTS.glob("*.md")])
    assert paths
    for path in paths:
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name
