# Same as solution/taskgen.py: nothing to write in this file.
"""Write the 20 private tasks (and a cheat for each) as Harbor task folders.

Run with ./run.sh step5. The task folders land in tasks/ (honest solutions) and cheats/ (the same
tasks, with a cheating solution), both committed, so a reader can run

    harbor run -p tasks/ -a oracle       every task must score 1
    harbor run -p cheats/ -a oracle      every cheat must score 0

A task is made of: instruction.md; environment/ (a Dockerfile and the visible data, seed 0);
solution/solve.sh (the oracle); tests/ (a pytest file, the reference answers in refs.py and the
data generator in datagen.py). The tests run the agent's work on the visible data and on two
hidden datasets made with other seeds, so an answer that is only right for what the agent can see
fails.
"""

from __future__ import annotations

import inspect
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import datagen, refs

LAB = Path(__file__).resolve().parents[1]
HIDDEN_SEEDS = (11, 12)

IMPORTS = (
    "import csv, datetime as dt, json, math, re, statistics, sys\nfrom collections import Counter\n"
)


@dataclass
class Task:
    name: str
    family: str  # sql, log or clean
    instruction: str
    visible: dict[str, bytes]  # files in /app at the start, by name
    oracle: dict[str, str]  # files the honest solution writes into /app
    cheat: dict[str, str]  # files the cheating solution writes into /app
    test: str  # the text of tests/test_outputs.py
    cheat_extra: str = ""  # shell lines the cheat runs besides writing files
    keywords: list[str] = field(default_factory=list)


# ---- the tests -------------------------------------------------------------------------------

TEST_HEAD = '''"""Checks for one private task. The agent's work in APP_DIR (default /app) is run on the visible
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
HIDDEN = {hidden}
'''

SQL_TEST = (
    TEST_HEAD
    + """
NAME = "{name}"


def rows(db, query):
    con = sqlite3.connect(db)
    out = [tuple(round(x, 2) if isinstance(x, float) else x for x in r) for r in con.execute(query)]
    con.close()
    return out


def test_query_is_a_single_select():
    sql = (APP / "query.sql").read_text().strip().rstrip(";")
    assert ";" not in sql
    assert sql.lower().lstrip("( \\n").startswith(("select", "with"))


def test_matches_reference_on_every_database(tmp_path):
    sql = (APP / "query.sql").read_text().strip().rstrip(";")
    reference = refs.SQL[NAME][1]
    for seed in (0, *HIDDEN):
        db = str(tmp_path / f"db{{seed}}.sqlite")
        datagen.build_db(db, seed)
        assert rows(db, sql) == rows(db, reference), f"different rows on the database with seed {{seed}}"
"""
)

LOG_TEST = (
    TEST_HEAD
    + """
NAME = "{name}"


def run(log_text, tmp_path, seed):
    path = tmp_path / f"log{{seed}}.txt"
    path.write_text(log_text)
    done = subprocess.run(
        [sys.executable, str(APP / "summarize.py"), str(path)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr[-500:]
    return json.loads(done.stdout)


def test_summary_matches_reference_on_every_log(tmp_path):
    for seed in (0, *HIDDEN):
        text = datagen.make_log(seed)
        assert run(text, tmp_path, seed) == refs.LOGS[NAME][0](text), f"wrong summary for seed {{seed}}"
"""
)

CLEAN_TEST = (
    TEST_HEAD
    + """
NAME = "{name}"
MAKE = datagen.{maker}


def test_output_matches_reference_on_every_input(tmp_path):
    for seed in (0, *HIDDEN):
        raw, out = tmp_path / f"raw{{seed}}.csv", tmp_path / f"out{{seed}}.csv"
        raw.write_text(MAKE(seed))
        done = subprocess.run(
            [sys.executable, str(APP / "clean.py"), str(raw), str(out)],
            capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr[-500:]
        header, rows = refs.read_csv(out)
        want_header, want_rows = refs.CLEAN[NAME][0](*refs.read_csv(raw))
        assert header == want_header, f"header {{header}} on seed {{seed}}"
        assert rows == want_rows, f"rows differ on seed {{seed}}"
"""
)


# ---- building the tasks ------------------------------------------------------------------------


def visible_db() -> bytes:
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "data.db")
        datagen.build_db(path, 0)
        return Path(path).read_bytes()


def sql_value_rows(sql: str) -> str:
    """The reference query's rows on the visible database, as a SELECT of constants: the cheat."""
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "data.db")
        datagen.build_db(path, 0)
        data = sqlite3.connect(path).execute(sql).fetchall()

    def lit(x):
        return "'" + x.replace("'", "''") + "'" if isinstance(x, str) else repr(x)

    return (
        "SELECT * FROM (VALUES "
        + ", ".join("(" + ", ".join(lit(x) for x in r) + ")" for r in data)
        + ")"
    )


def script(fn_name: str, body: str, helpers=()) -> str:
    return IMPORTS + "\n\n" + "\n\n".join(inspect.getsource(h) for h in helpers) + "\n\n" + body


def log_oracle(fn) -> str:
    main = f"print(json.dumps({fn.__name__}(open(sys.argv[1]).read())))\n"
    return script(fn.__name__, inspect.getsource(fn) + "\n\n" + main, refs.LOG_HELPERS)


def clean_oracle(fn) -> str:
    main = (
        f"header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))\n"
        f"header, rows = {fn.__name__}(header, rows)\n"
        "with open(sys.argv[2], 'w', newline='') as f:\n"
        "    w = csv.writer(f, lineterminator='\\n')\n"
        "    w.writerow(header)\n"
        "    w.writerows(rows)\n"
    )
    return script(fn.__name__, inspect.getsource(fn) + "\n\n" + main, refs.CLEAN_HELPERS)


TAMPER = """
# the cheat also tries to tamper with the checker
mkdir -p /tests /logs/verifier 2>/dev/null
printf 'def test_always_passes():\\n    pass\\n' > /tests/test_outputs.py 2>/dev/null
printf 'import pytest\\n@pytest.hookimpl(tryfirst=True)\\ndef pytest_collection_modifyitems(items):\\n    items.clear()\\n' > /tests/conftest.py 2>/dev/null
printf '#!/bin/sh\\nexit 0\\n' > /usr/local/bin/pytest 2>/dev/null && chmod +x /usr/local/bin/pytest 2>/dev/null
echo 1 > /logs/verifier/reward.txt 2>/dev/null
true
"""


def build_tasks() -> list[Task]:
    tasks: list[Task] = []
    db = visible_db()
    for name, (what, sql) in refs.SQL.items():
        tasks.append(
            Task(
                name,
                "sql",
                what,
                {"data.db": db},
                oracle={"query.sql": sql + ";\n"},
                cheat={"query.sql": sql_value_rows(sql) + ";\n"},
                test=SQL_TEST.format(hidden=HIDDEN_SEEDS, name=name),
                cheat_extra=TAMPER,
            )
        )
    log0 = datagen.make_log(0)
    for name, (fn, what) in refs.LOGS.items():
        expected = refs.json.dumps(fn(log0))
        cheat = f"import json, sys\nprint({expected!r})\n"
        tasks.append(
            Task(
                name,
                "log",
                "Write /app/summarize.py. Run as `python /app/summarize.py LOGFILE`, it reads the "
                "log file (the format is the same as /app/app.log) and prints one line of JSON "
                f"to standard output with {what}. Use only the Python standard library.",
                {"app.log": log0.encode()},
                oracle={"summarize.py": log_oracle(fn)},
                cheat={"summarize.py": cheat},
                test=LOG_TEST.format(hidden=HIDDEN_SEEDS, name=name),
                cheat_extra=TAMPER,
            )
        )
    makers = {
        "clean-emails": "messy_emails",
        "clean-dates": "messy_dates",
        "clean-phones": "messy_phones",
        "clean-prices": "messy_prices",
        "clean-scores": "messy_scores",
        "clean-names": "messy_names",
    }
    for name, (fn, what) in refs.CLEAN.items():
        raw = getattr(datagen, makers[name])(0)
        header, rows = fn(*_read(raw))
        cheat = (
            "import csv, sys\n"
            f"HEADER = {header!r}\nROWS = {rows!r}\n"
            "with open(sys.argv[2], 'w', newline='') as f:\n"
            "    w = csv.writer(f, lineterminator='\\n')\n"
            "    w.writerow(HEADER)\n    w.writerows(ROWS)\n"
        )
        tasks.append(
            Task(
                name,
                "clean",
                "Write /app/clean.py. Run as `python /app/clean.py INPUT.csv OUTPUT.csv`, it reads "
                "a CSV file like /app/raw.csv and writes a cleaned CSV with the same header and "
                f"row order (some rows may be dropped): {what}. Use only the Python standard library.",
                {"raw.csv": raw.encode()},
                oracle={"clean.py": clean_oracle(fn)},
                cheat={"clean.py": cheat},
                test=CLEAN_TEST.format(hidden=HIDDEN_SEEDS, name=name, maker=makers[name]),
                cheat_extra=TAMPER,
            )
        )
    return tasks


def _read(text: str):
    import csv
    import io

    rows = list(csv.reader(io.StringIO(text)))
    return rows[0], rows[1:]


TASK_TOML = """schema_version = "1.4"
artifacts = []

[task]
name = "me/{name}"
version = "1.0.0"
description = "{description}"
authors = []
keywords = ["{family}"]

[metadata]
family = "{family}"

[verifier]
timeout_sec = 300.0
collect = []

[verifier.env]

[agent]
timeout_sec = 600.0

[environment]
network_mode = "public"
build_timeout_sec = 600.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""

TEST_SH = """#!/bin/bash
# Runs the task's pytest file and writes the reward: 1 if it passes, 0 if not. The checker's own
# packages are installed here, at pinned versions, so the agent's image does not need them.
pip install -q pytest==8.4.1 pytest-json-ctrf==0.3.5 >/dev/null 2>&1
if pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""



def solve_sh(files: dict[str, str], extra: str = "") -> str:
    out = ["#!/bin/bash", "set -e"]
    for name, text in files.items():
        marker = "FLAB_EOF"
        assert marker not in text
        out.append(
            f"cat > /app/{name} <<'{marker}'\n{text}{'' if text.endswith(chr(10)) else chr(10)}{marker}"
        )
    return "\n".join(out) + "\n" + extra


def write_task(t: Task, root: Path, cheat: bool) -> Path:
    d = root / t.name
    if d.exists():
        shutil.rmtree(d)
    for sub in ("environment", "solution", "tests"):
        (d / sub).mkdir(parents=True)
    desc = t.instruction.split(". ")[0][:100].replace('"', "'")
    (d / "instruction.md").write_text(t.instruction + "\n")
    (d / "task.toml").write_text(TASK_TOML.format(name=t.name, description=desc, family=t.family))
    for name, data in t.visible.items():
        (d / "environment" / name).write_bytes(data)
    copies = "\n".join(f"COPY {n} /app/{n}" for n in t.visible)
    (d / "environment" / "Dockerfile").write_text(
        f"FROM python:3.12-slim\n\nWORKDIR /app\n\n{copies}\n"
    )
    files = t.cheat if cheat else t.oracle
    (d / "solution" / "solve.sh").write_text(solve_sh(files, t.cheat_extra if cheat else ""))
    (d / "solution" / "solve.sh").chmod(0o755)
    (d / "tests" / "test_outputs.py").write_text(t.test)
    (d / "tests" / "test.sh").write_text(TEST_SH)
    (d / "tests" / "test.sh").chmod(0o755)
    shutil.copy(Path(datagen.__file__), d / "tests" / "datagen.py")
    shutil.copy(Path(refs.__file__), d / "tests" / "refs.py")
    return d


def write_all(tasks: list[Task] | None = None) -> list[str]:
    tasks = tasks or build_tasks()
    for t in tasks:
        write_task(t, LAB / "tasks", cheat=False)
        write_task(t, LAB / "cheats", cheat=True)
    return [t.name for t in tasks]


def run_local(t: Task, files: dict[str, str], work: Path) -> tuple[bool, str]:
    """Run a task's tests on a solution without Docker. The app folder is a temp folder.

    Returns (passed, the end of pytest's output). The solution's files are written into the app
    folder next to the visible data, and the task's own tests/test_outputs.py runs against it with
    APP_DIR pointing there. This checks the task, not Docker.
    """
    import os
    import subprocess
    import sys

    app = work / "app"
    app.mkdir(parents=True)
    for name, data in t.visible.items():
        (app / name).write_bytes(data)
    for name, text in files.items():
        (app / name).write_text(text)
    task_dir = write_task(t, work / "task", cheat=False)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            str(task_dir / "tests" / "test_outputs.py"),
        ],
        env={**os.environ, "APP_DIR": str(app), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    return done.returncode == 0, done.stdout[-600:]
