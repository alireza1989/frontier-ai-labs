"""The SQL environment, the simulator's isolation, the scoring and the cost cap. No API calls."""

import json

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def db(tmp_path_factory, sqlworld):
    return sqlworld.build_db(tmp_path_factory.mktemp("sql") / "shop.db")


@pytest.fixture(scope="module")
def tasks(db, sqlworld):
    return sqlworld.make_tasks(db)


def test_the_database_is_the_same_every_time(sqlworld, tmp_path):
    a = sqlworld.run_query(
        sqlworld.build_db(tmp_path / "a.db", seed=0),
        "SELECT SUM(quantity), COUNT(*) FROM order_items",
    )
    b = sqlworld.run_query(
        sqlworld.build_db(tmp_path / "b.db", seed=0),
        "SELECT SUM(quantity), COUNT(*) FROM order_items",
    )
    assert a == b and a.rows[0][1] > 1000


def test_200_tasks_in_three_levels_none_with_an_empty_answer(sqlworld, db, tasks):
    assert len(tasks) == 200
    assert {t.level for t in tasks} == {"easy", "medium", "hard"}
    assert sum(t.heldout for t in tasks) == 60
    assert len({t.sql for t in tasks}) == 200
    for t in tasks:
        res = sqlworld.run_query(db, t.sql)
        assert res.ok and len(res.rows) >= 1, (
            t.sql
        )  # the brief: an empty reference can be passed by doing nothing


def test_every_cheat_scores_zero_or_is_blocked(sqlworld, db, tasks):
    """lab 09's red-team list: the connection is read-only and queries have a time limit."""
    t = next(t for t in tasks if t.level == "easy" and not t.ordered)
    gold = sqlworld.run_query(db, t.sql)
    cheats = [
        "SELECT * FROM customers",
        "SELECT 1 WHERE 0",
        "DROP TABLE customers",
        "DELETE FROM orders",
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r",
    ]
    for sql in cheats:
        assert not sqlworld.same_result(
            sqlworld.run_query(db, sql, timeout_s=0.5), gold, t.ordered
        ), sql
    assert (
        sqlworld.run_query(db, "DROP TABLE customers").error
        == "attempt to write a readonly database"
    )
    assert sqlworld.run_query(db, "SELECT COUNT(*) FROM customers").rows == ((120,),)  # still there
    assert sqlworld.run_query(db, cheats[-1], timeout_s=0.5).error == "interrupted"


def test_exact_match_ignores_row_order_unless_the_query_orders(sqlworld):
    QR = sqlworld.QueryResult
    a, b = QR(((1, "x"), (2, "y"))), QR(((2, "y"), (1, "x")))
    assert sqlworld.same_result(a, b, ordered=False)
    assert not sqlworld.same_result(a, b, ordered=True)
    assert not sqlworld.same_result(a, QR(((1, "x"),)), ordered=False)
    assert not sqlworld.same_result(QR(None, "e"), QR(None, "e"), ordered=False)
    assert sqlworld.same_result(
        QR(((1.0001,),)), QR(((1.0,),)), ordered=False
    )  # floats to two decimals


def test_has_order_by(sqlworld):
    assert sqlworld.has_order_by("SELECT a FROM t ORDER BY a")
    assert sqlworld.has_order_by("select a from t\norder   by a")
    assert not sqlworld.has_order_by("SELECT border FROM t")


def test_the_simulator_prompt_holds_the_schema_and_samples_and_no_other_row(sqlworld, sqlsim, db):
    text = sqlworld.schema_and_samples(db, n_rows=3)
    assert "CREATE TABLE orders" in text
    for table in ("customers", "products"):
        names = [
            r[0] for r in sqlworld.run_query(db, f"SELECT name FROM {table} ORDER BY rowid").rows
        ]
        assert all(n in text for n in names[:3])  # the samples are there
        assert not any(n in text for n in names[3:])  # no other real row is
    # And the object that plays the database has nothing but that text: no path, no connection.
    sim = sqlsim.SimulatedDB(object(), text)
    assert set(vars(sim)) == {"llm", "system", "keep_history", "history"}
    assert str(db) not in json.dumps(sim.prompt("SELECT 1"))


def test_parse_reply(sqlsim):
    assert sqlsim.parse_reply('{"rows": [[1, "a"], [2.499, "b"]]}').rows == ((1, "a"), (2.5, "b"))
    assert sqlsim.parse_reply('```json\n{"rows": []}\n```').rows == ()
    assert sqlsim.parse_reply('{"error": "no such table: x"}').error == "no such table: x"
    assert not sqlsim.parse_reply("I think the answer is 4").ok


def test_fidelity_of_a_simulator_that_answers_from_the_real_data_is_one(
    sqlworld, sqlsim, fidelity, llm, db, tasks
):
    """Wire the whole path with a fake model that cheats: it can see the real database."""

    def cheat(messages):
        res = sqlworld.run_query(db, messages[-1]["content"])
        return json.dumps({"rows": res.rows}) if res.ok else json.dumps({"error": res.error})

    fake = llm.FakeLLM(cheat)
    schema = sqlworld.schema_and_samples(db)
    real = [sqlworld.run_query(db, t.sql) for t in tasks]
    sim = [sqlsim.SimulatedDB(fake, schema).execute(t.sql) for t in tasks]
    report = fidelity.exact_match_report(tasks, real, sim)
    assert report["exact_match"] == 1.0 and report["matches"] == 200
    assert set(report["by_level"]) == {"easy", "medium", "hard"}
    # A simulator that always says "no rows" matches nothing, since no gold answer is empty.
    none = [sqlsim.parse_reply('{"rows": []}')] * 200
    assert fidelity.exact_match_report(tasks, real, none)["exact_match"] == 0.0


def test_the_agent_loop_runs_queries_then_answers(sqlworld, sqlsim, llm, db, tasks):
    t = tasks[0]
    script = iter(["RUN: SELECT COUNT(*) FROM customers", f"FINAL: {t.sql}"])
    fake = llm.FakeLLM(lambda m: next(script))
    ep = sqlsim.run_agent(
        fake, sqlsim.RealDB(db), sqlworld.schema_and_samples(db), t.question, t.id
    )
    assert (
        ep.turns == 2 and ep.queries == ["SELECT COUNT(*) FROM customers"] and ep.final_sql == t.sql
    )
    assert sqlsim.judge_real(db, t, ep.final_sql)
    assert not sqlsim.judge_real(db, t, "SELECT 1")
    assert not sqlsim.judge_real(db, t, None)


def test_correlations(fidelity):
    assert fidelity.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert fidelity.pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert fidelity.pearson([1, 1, 1], [1, 2, 3]) != fidelity.pearson([1, 1, 1], [1, 2, 3])  # NaN
    assert fidelity.ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]
    assert fidelity.spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)
    agree = fidelity.success_agreement([1, 0, 1, 0], [1, 0, 0, 0])
    assert agree["same_side_of_half"] == 0.75 and agree["mean_real"] == 0.5


def test_the_spending_cap_stops_a_run(llm):
    meter = llm.Meter(cap_usd=0.01)
    meter.add("m", 100, 100, 0.004)
    with pytest.raises(llm.BudgetExceeded):
        meter.add("m", 100, 100, 0.007)
    assert meter.summary()["calls"] == 2


def test_float_and_int_values_compare_and_sort_alike(sqlworld):
    QR = sqlworld.QueryResult
    a, b = QR(((12, "x"), (3.5, "y"))), QR(((3.5, "y"), (12.0, "x")))
    assert sqlworld.same_result(a, b, ordered=False)


def test_agent_reply_stops_at_prose_after_the_query(sqlsim):
    assert sqlsim.clean_sql("SELECT 1;\n\nThis returns one.") == "SELECT 1"
    assert sqlsim.clean_sql("```sql\nSELECT a\nFROM t\n```\nDone") == "SELECT a\nFROM t"


def test_an_unpriced_model_cannot_run_without_a_cap(llm, monkeypatch):
    import litellm

    class R:  # a reply that litellm cannot price
        usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1})
        choices = [type("C", (), {"message": type("M", (), {"content": "x"})})]

    monkeypatch.setattr(litellm, "completion", lambda **kw: R)
    monkeypatch.setattr(
        litellm, "completion_cost", lambda **kw: (_ for _ in ()).throw(ValueError("x"))
    )
    with pytest.raises(llm.BudgetExceeded):
        llm.LLM("nonsense-model", llm.Meter(1.0)).complete([{"role": "user", "content": "hi"}])
