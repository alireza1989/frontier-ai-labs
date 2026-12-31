"""Checks on the committed result files: they are published, so they must not name my home
folder, user name or machine, and each one must say what it was measured on."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def result_files():
    for path in sorted(RESULTS.rglob("*.json")):
        yield path, path.read_text()


def test_results_record_no_home_paths():
    home = str(Path.home())
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    files = list(result_files())
    assert files
    for path, text in files:
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_every_result_file_records_its_environment():
    for path, text in result_files():
        if path.name == "gpu_runs.json":  # written by hand: the machines, hours and cost
            continue
        env = json.loads(text)["environment"]
        assert env["date"] and env["hardware"]["cpu"] and env["os"] and env["python"], path.name
        assert "torch" in env["packages"], path.name
