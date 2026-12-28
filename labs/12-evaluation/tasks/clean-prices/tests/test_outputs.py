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

NAME = "clean-prices"
MAKE = datagen.messy_prices


def test_output_matches_reference_on_every_input(tmp_path):
    for seed in (0, *HIDDEN):
        raw, out = tmp_path / f"raw{seed}.csv", tmp_path / f"out{seed}.csv"
        raw.write_text(MAKE(seed))
        done = subprocess.run(
            [sys.executable, str(APP / "clean.py"), str(raw), str(out)],
            capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr[-500:]
        header, rows = refs.read_csv(out)
        want_header, want_rows = refs.CLEAN[NAME][0](*refs.read_csv(raw))
        assert header == want_header, f"header {header} on seed {seed}"
        assert rows == want_rows, f"rows differ on seed {seed}"
