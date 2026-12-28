# Starter version of solution/reward.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""The reward: does the answer query return the reference result, on a read-only database?

Safety rules, each tested by a cheat in redteam.py:
- every query runs on a connection opened `mode=ro`, with an authorizer that only allows
  reading, so it cannot change a database or attach another one;
- every query has a time limit, enforced by SQLite's progress handler, so an endless query ends;
- only one statement runs per call (sqlite3 refuses more), and the row count is capped;
- the answer is compared on the visible database and on two hidden ones with different data, so a
  query that copies the reference's values as literals passes on one and fails on the others.

The reward is correctness scaled by format: 0 if wrong, 0.9 if right but not in a ```sql fence,
1.0 if right and fenced. Format can only scale a correct answer, so no cheat gets partial credit.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

TIME_LIMIT = 2.0
MAX_ROWS = 2000
HIDDEN_SEEDS = (101, 102)


ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def authorizer(action, *_args):
    """Allow reading and nothing else, even on a read-only connection: ATTACH, for one, would
    otherwise create a writable database file anywhere the process can write."""
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def run_query(db: str | Path, sql: str, timeout: float = TIME_LIMIT) -> tuple[bool, object]:
    """(True, rows) or (False, error text). Read-only, time-limited, one statement."""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.Error as err:
        return False, f"connect: {err}"
    con.set_authorizer(authorizer)
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)  # no huge strings or blobs
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as err:
        return False, str(err)
    finally:
        con.close()
    if len(rows) > MAX_ROWS:
        return False, f"more than {MAX_ROWS} rows"
    return True, rows


def normal(rows: list[tuple]) -> Counter:
    """Rows as a multiset, with floats rounded: the order of rows is not part of the answer."""
    return Counter(tuple(round(v, 3) if isinstance(v, float) else v for v in row) for row in rows)


def extract_sql(text: str) -> tuple[str, bool]:
    """(the query, whether it was in a ```sql fence). The last fence wins; with none, the whole
    text is taken as the query."""
    fences = re.findall(r"```(?:sql)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if fences:
        return fences[-1].strip().rstrip(";"), True
    return text.strip().rstrip(";"), False


def matches(dbs: list[Path], answer_sql: str, reference_sql: str) -> bool:
    """True if the answer returns the reference's rows on every database."""
    for db in dbs:
        ok_ref, ref = run_query(db, reference_sql)
        ok_ans, ans = run_query(db, answer_sql)
        if not (ok_ref and ok_ans) or not ref or normal(ref) != normal(ans):
            return False  # an empty reference counts as no task: nothing can be proved with it
    return True


def reward(dbs: list[Path], reply: str, reference_sql: str) -> float:
    """Correctness scaled by format. See the module note."""
    raise NotImplementedError("TODO: write reward, see its docstring")
