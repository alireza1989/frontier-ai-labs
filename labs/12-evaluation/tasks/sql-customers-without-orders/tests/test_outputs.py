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

NAME = "sql-customers-without-orders"


def rows(db, query):
    con = sqlite3.connect(db)
    out = [tuple(round(x, 2) if isinstance(x, float) else x for x in r) for r in con.execute(query)]
    con.close()
    return out


def test_query_is_a_single_select():
    sql = (APP / "query.sql").read_text().strip().rstrip(";")
    assert ";" not in sql
    assert sql.lower().lstrip("( \n").startswith(("select", "with"))


def test_matches_reference_on_every_database(tmp_path):
    sql = (APP / "query.sql").read_text().strip().rstrip(";")
    reference = refs.SQL[NAME][1]
    for seed in (0, *HIDDEN):
        db = str(tmp_path / f"db{seed}.sqlite")
        datagen.build_db(db, seed)
        assert rows(db, sql) == rows(db, reference), f"different rows on the database with seed {seed}"
