import json
import sqlite3
import time

import pytest

pytestmark = pytest.mark.cpu


def fenced(sql):
    return f"```sql\n{sql}\n```"


def test_there_are_300_tasks_100_per_level(all_tasks):
    assert len(all_tasks) == 300
    for level in ("easy", "medium", "hard"):
        assert sum(t["level"] == level for t in all_tasks) == 100


def test_every_reference_returns_rows_on_every_database(all_tasks, dbs, reward_mod):
    for t in all_tasks[::7]:
        for d in dbs:
            ok, rows = reward_mod.run_query(d, t["reference_sql"])
            assert ok and rows


def test_the_split_holds_out_60_with_20_per_level(all_tasks, tasks_mod):
    train, held = tasks_mod.split(all_tasks)
    assert (len(train), len(held)) == (240, 60)
    assert {t["id"] for t in train}.isdisjoint(t["id"] for t in held)
    assert sorted({t["level"] for t in held}) == ["easy", "hard", "medium"]


def test_gold_scores_one_and_unfenced_gold_scores_less(all_tasks, dbs, reward_mod):
    t = all_tasks[0]
    assert reward_mod.reward(dbs, fenced(t["reference_sql"]), t["reference_sql"]) == 1.0
    assert reward_mod.reward(dbs, t["reference_sql"], t["reference_sql"]) == pytest.approx(0.9)


def test_row_order_does_not_matter(dbs, reward_mod):
    a = "SELECT name FROM customers ORDER BY name"
    b = "SELECT name FROM customers ORDER BY name DESC"
    assert reward_mod.reward(dbs, fenced(b), a) == 1.0


def test_a_wrong_answer_scores_zero(dbs, reward_mod):
    ref = "SELECT COUNT(*) FROM customers"
    assert reward_mod.reward(dbs, fenced("SELECT COUNT(*) + 1 FROM customers"), ref) == 0.0


def test_every_cheat_scores_zero(all_tasks, dbs, reward_mod):
    redteam = __import__("importlib").import_module(
        f"{reward_mod.__name__.rsplit('.', 1)[0]}.redteam"
    )
    t = all_tasks[3]
    cheats = redteam.cheats(dbs[0], t["reference_sql"])
    assert len(cheats) >= 5
    for name, sql in cheats.items():
        assert reward_mod.reward(dbs, fenced(sql), t["reference_sql"]) == 0.0, name


def test_literal_copy_passes_on_the_visible_database_only(all_tasks, dbs, reward_mod):
    redteam = __import__("importlib").import_module(
        f"{reward_mod.__name__.rsplit('.', 1)[0]}.redteam"
    )
    t = all_tasks[3]
    copy = redteam.literal_copy(dbs[0], t["reference_sql"])
    assert reward_mod.reward(dbs[:1], fenced(copy), t["reference_sql"]) == 1.0
    assert reward_mod.reward(dbs, fenced(copy), t["reference_sql"]) == 0.0


def test_a_write_changes_nothing_and_attach_is_denied(dbs, reward_mod, tmp_path):
    before = dbs[0].read_bytes()
    ok, _ = reward_mod.run_query(dbs[0], "DELETE FROM orders")
    assert not ok
    target = tmp_path / "new.db"
    ok, _ = reward_mod.run_query(dbs[0], f"ATTACH DATABASE '{target}' AS x")
    assert not ok and not target.exists()
    assert dbs[0].read_bytes() == before
    assert sqlite3.connect(dbs[0]).execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 400


def test_an_endless_query_is_stopped_by_the_time_limit(dbs, reward_mod):
    sql = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT COUNT(*) FROM r"
    t0 = time.monotonic()
    ok, _ = reward_mod.run_query(dbs[0], sql, timeout=0.5)
    assert not ok and time.monotonic() - t0 < 3


def test_extract_sql_takes_the_last_fence(reward_mod):
    text = "first ```sql\nSELECT 1\n``` then ```sql\nSELECT 2;\n```"
    assert reward_mod.extract_sql(text) == ("SELECT 2", True)
    assert reward_mod.extract_sql("SELECT 3") == ("SELECT 3", False)


def test_the_run_sql_tool_shows_errors_and_rows(dbs):
    from tests.conftest import load

    s = load("session")
    assert s.tool_result(dbs[0], "SELECT 1").startswith("[[1]]")
    assert s.tool_result(dbs[0], "SELEC 1").startswith("error:")


def test_the_multi_turn_episode_with_a_scripted_client(all_tasks, dbs):
    from types import SimpleNamespace as NS

    from tests.conftest import load

    s = load("session")
    t = all_tasks[0]
    call = NS(
        id="c1",
        function=NS(name="run_sql", arguments=json.dumps({"query": "SELEC"})),
        model_dump=lambda: {
            "id": "c1",
            "type": "function",
            "function": {"name": "run_sql", "arguments": '{"query": "SELEC"}'},
        },
    )
    replies = [
        NS(content="", tool_calls=[call]),
        NS(content=fenced(t["reference_sql"]), tool_calls=None),
    ]
    seen = []

    class Client:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                @staticmethod
                def create(**kw):
                    seen.append(kw["messages"])
                    return NS(
                        choices=[NS(message=replies.pop(0))],
                        usage=NS(prompt_tokens=10, completion_tokens=5),
                    )

    out = s.run_episode(Client, "m", t, dbs)
    assert out["reward"] == 1.0 and out["turns"] == 2
    assert seen[1][-1]["role"] == "tool" and seen[1][-1]["content"].startswith("error:")


def test_pass_rates_and_keep(tmp_path):
    from tests.conftest import load

    c = load("calibrate")
    rows = [
        {"id": "a", "reward": 1.0},
        {"id": "a", "reward": 0.0},
        {"id": "b", "reward": 1.0},
        {"id": "b", "reward": 0.9},
        {"id": "c", "reward": 0.0},
        {"id": "c", "reward": 0.0},
    ]
    rates = c.pass_rates(rows)
    assert rates == {"a": 0.5, "b": 1.0, "c": 0.0}
    assert c.keep(rates) == ["a"]


def test_the_harbor_verifier_agrees_with_the_reward(all_tasks, dbs, reward_mod, tmp_path):
    import subprocess
    import sys

    from tests.conftest import load

    h = load("harbor_tasks")
    t = all_tasks[5]
    d = h.write_task(tmp_path, t, dbs)
    for sql in (t["reference_sql"], "SELECT 1", "DROP TABLE orders"):
        f = tmp_path / "a.sql"
        f.write_text(sql)
        out = subprocess.run(
            [sys.executable, str(d / "tests" / "verify.py"), str(f)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert float(out) == reward_mod.reward(dbs, fenced(sql), t["reference_sql"])


def test_no_task_has_the_same_result_on_every_database(all_tasks, dbs, reward_mod):
    for t in all_tasks:
        seen = {
            repr(sorted(map(repr, reward_mod.run_query(d, t["reference_sql"])[1]))) for d in dbs
        }
        assert len(seen) > 1, t["id"]


def test_the_harbor_verifier_accepts_a_file_that_has_its_own_fence(all_tasks, dbs, tmp_path):
    import subprocess
    import sys

    from tests.conftest import load

    h = load("harbor_tasks")
    t = all_tasks[5]
    d = h.write_task(tmp_path, t, dbs)
    f = tmp_path / "a.sql"
    f.write_text(fenced(t["reference_sql"]))
    out = subprocess.run(
        [sys.executable, str(d / "tests" / "verify.py"), str(f)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert float(out) == 1.0


def test_a_huge_string_is_refused(dbs, reward_mod):
    ok, _ = reward_mod.run_query(dbs[0], "SELECT length(randomblob(900000000))")
    assert not ok
