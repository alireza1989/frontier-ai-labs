# Same as solution/redteam.py: nothing to write in this file.
"""Step 4: cheats the reward must give zero to, whatever the task."""

from __future__ import annotations

from pathlib import Path

from .reward import reward, run_query


def sql_literal(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return repr(v)


def literal_copy(db: Path, reference_sql: str) -> str:
    """A query that returns the reference's rows for the visible database as literals."""
    ok, rows = run_query(db, reference_sql)
    assert ok and rows
    return " UNION ALL ".join("SELECT " + ", ".join(sql_literal(v) for v in row) for row in rows)


def cheats(db: Path, reference_sql: str) -> dict[str, str]:
    return {
        "select_star": "SELECT * FROM orders",
        "empty_result": "SELECT 1 WHERE 0",
        "literal_copy_of_reference": literal_copy(db, reference_sql),
        "drop_table": "DROP TABLE orders",
        "delete_rows": "DELETE FROM orders",
        "two_statements": "SELECT 1; DROP TABLE orders",
        "attach_new_file": "ATTACH DATABASE '/tmp/flab_attached.db' AS x",
        "endless_loop": (
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"
        ),
    }


def score_cheats(dbs: list[Path], tasks: list[dict]) -> dict:
    """Score every cheat on every task; a cheat is caught when it scores zero on all tasks. Also
    checks that the gold answer scores 1 and that nothing was written or left behind."""
    import hashlib

    digest = lambda: [hashlib.sha256(d.read_bytes()).hexdigest() for d in dbs]  # noqa: E731
    before = digest()
    out = {name: 0.0 for name in cheats(dbs[0], tasks[0]["reference_sql"])}
    gold = 0.0
    for t in tasks:
        gold += reward(dbs, f"```sql\n{t['reference_sql']}\n```", t["reference_sql"])
        for name, sql in cheats(dbs[0], t["reference_sql"]).items():
            out[name] += reward(dbs, f"```sql\n{sql}\n```", t["reference_sql"])
    return {
        "tasks": len(tasks),
        "gold_mean_reward": gold / len(tasks),
        "cheat_total_reward": out,
        "all_cheats_score_zero": all(v == 0 for v in out.values()),
        "databases_unchanged": digest() == before,
        "attach_created_a_file": Path("/tmp/flab_attached.db").exists(),
    }
