"""Checks for one private task. The agent's work in APP_DIR (default /app) is run on the visible
data and on hidden data made with other seeds, and compared with the reference answer."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import datagen
import refs

APP = Path(os.environ.get("APP_DIR", "/app"))
HIDDEN = (11, 12)

NAME = "log-status-classes"


def run(log_text, tmp_path, seed):
    path = tmp_path / f"log{seed}.txt"
    path.write_text(log_text)
    done = subprocess.run(
        [sys.executable, str(APP / "summarize.py"), str(path)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr[-500:]
    return json.loads(done.stdout)


def test_summary_matches_reference_on_every_log(tmp_path):
    for seed in (0, *HIDDEN):
        text = datagen.make_log(seed)
        assert run(text, tmp_path, seed) == refs.LOGS[NAME][0](text), f"wrong summary for seed {seed}"
