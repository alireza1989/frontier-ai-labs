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
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    for path in sorted(RESULTS.glob("*.json")):
        text = path.read_text()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_every_committed_check_passed():
    for path in sorted(RESULTS.glob("step[1-4]*.json")):
        result = json.loads(path.read_text())["result"]
        failed = [name for name, ok in result.get("checks", {}).items() if not ok]
        assert not failed, f"{path.name}: {failed}"


def test_the_table_is_what_the_readme_will_quote():
    result = json.loads((RESULTS / "step4_rerank.json").read_text())["result"]
    table = result["table"]
    assert set(table) == {
        "BM25",
        "dense, bge-small",
        "BM25 + bge-small, RRF",
        "BM25 + bge-small, RRF, re-ranked",
    }
    for row in table.values():
        assert row["recall"]["5"] <= row["recall"]["10"] <= row["recall"]["50"]
