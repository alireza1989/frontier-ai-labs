# Same as solution/sqlsim.py: nothing to write in this file.
"""An LLM that plays the database, and an agent that uses a database tool.

SimulatedDB is given the schema and a few sample rows as text, and nothing else: it holds no
path to the database and no connection, so it cannot read the real rows. Everything it says
about rows it was not shown is a guess. That is the point of step 4, which measures how good
the guesses are.

The agent talks to any object with `execute(sql) -> QueryResult`: the real database
(`RealDB`) or the simulated one. In an episode the simulator keeps its conversation, so it
can stay consistent with what it already told the agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .sqlworld import QueryResult, Task, clean, run_query, same_result

SIM_SYSTEM = """\
You play a SQLite database. You are told the schema and the first few rows of each table. \
You are not shown the other rows.

You will be given SQL queries. For each one, reply with exactly what the database would \
return, as JSON on one line and nothing else:
{"rows": [[...], [...]]}   one inner list per row, one value per selected column
or, if SQLite would refuse the query:
{"error": "the SQLite error message"}
Use numbers for numbers and strings for text. Round REAL values to two decimals. \
Apply ORDER BY and LIMIT as SQLite would. If you do not know what the data contains, give \
your best guess of the output; do not refuse and do not explain.

""".strip()


def parse_reply(text: str) -> QueryResult:
    """The simulator's reply as a QueryResult. A reply that is not valid JSON is an error."""
    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.S)
    if fence:
        body = fence.group(1).strip()
    start, end = body.find("{"), body.rfind("}")
    try:
        obj = json.loads(body[start : end + 1])
        if "error" in obj:
            return QueryResult(None, str(obj["error"]))
        rows = obj["rows"]
        return QueryResult(tuple(tuple(clean(v) for v in r) for r in rows))
    except (ValueError, KeyError, TypeError):
        return QueryResult(None, "unparseable simulator reply")


class SimulatedDB:
    """The database as an LLM plays it. Built from the schema text only."""

    def __init__(self, llm, schema_text: str, keep_history: bool = False):
        self.llm = llm
        self.system = f"{SIM_SYSTEM}\n\n{schema_text}"
        self.keep_history = keep_history
        self.history: list[dict] = []

    def prompt(self, sql: str) -> list[dict]:
        return [
            {"role": "system", "content": self.system},
            *self.history,
            {"role": "user", "content": sql},
        ]

    def execute(self, sql: str) -> QueryResult:
        messages = self.prompt(sql)
        reply = self.llm.complete(messages)
        if self.keep_history:
            self.history += [messages[-1], {"role": "assistant", "content": reply}]
        return parse_reply(reply)


class RealDB:
    def __init__(self, path):
        self.path = path

    def execute(self, sql: str) -> QueryResult:
        return run_query(self.path, sql)


AGENT_SYSTEM = """\
You answer questions about a SQLite database by writing SQL. You can run queries and read \
the results. The schema and the first few rows of each table are below; the tables have more rows.

Each turn, reply with exactly one of:
RUN: <one SQL query>        to run a query and see up to 10 rows of its result
FINAL: <one SQL query>      when you are sure; this query's result is your answer

Your FINAL query must return exactly what the question asks for: the right columns in the order \
asked, only those rows, rounded as asked. You have {turns} turns.

""".strip()


def show(res: QueryResult, limit: int = 10) -> str:
    if not res.ok:
        return f"error: {res.error}"
    rows = [list(r) for r in res.rows[:limit]]
    more = f" ({len(res.rows)} rows in all, first {limit} shown)" if len(res.rows) > limit else ""
    return json.dumps(rows) + more


def clean_sql(text: str) -> str:
    """The query after RUN: or FINAL:. Stops at a blank line or a closing code fence, so a
    sentence the model adds afterwards is not read as SQL."""
    text = text.strip().removeprefix("```sql").removeprefix("```").strip()
    text = re.split(r"\n\s*\n|```", text)[0]
    return text.strip().rstrip(";").strip()


@dataclass
class Episode:
    task: int
    final_sql: str | None
    turns: int
    queries: list[str]


def run_agent(
    llm, env, schema_text: str, question: str, task_id: int, max_turns: int = 6
) -> Episode:
    """One episode. The agent never sees the real data except through `env`."""
    messages = [
        {"role": "system", "content": AGENT_SYSTEM.format(turns=max_turns) + "\n\n" + schema_text},
        {"role": "user", "content": question},
    ]
    queries: list[str] = []
    for turn in range(1, max_turns + 1):
        reply = llm.complete(messages)
        messages.append({"role": "assistant", "content": reply})
        m = re.search(r"\b(RUN|FINAL):\s*(.*)", reply, re.S)
        if not m:
            messages.append(
                {"role": "user", "content": "Reply with RUN: <query> or FINAL: <query>."}
            )
            continue
        kind, sql = m.group(1), clean_sql(m.group(2))
        if kind == "FINAL" or turn == max_turns:
            return Episode(task_id, sql, turn, queries)
        queries.append(sql)
        messages.append({"role": "user", "content": show(env.execute(sql))})
    return Episode(task_id, None, max_turns, queries)


def judge_real(path, task: Task, final_sql: str | None) -> bool:
    """Success on the real database: the final query returns the gold query's rows."""
    if final_sql is None:
        return False
    return same_result(run_query(path, final_sql), run_query(path, task.sql), task.ordered)


def judge_sim(llm, schema_text: str, task: Task, final_sql: str | None, gold_cache: dict) -> bool:
    """Success as the simulator sees it: its answer to the final query equals its answer to gold.

    This is the reward that training in the simulator could use, since the simulator has no
    real answer to compare with. Each query goes to a fresh simulator, and the gold query is
    asked once per task.
    """
    if final_sql is None:
        return False
    if task.id not in gold_cache:
        gold_cache[task.id] = SimulatedDB(llm, schema_text).execute(task.sql)
    answer = SimulatedDB(llm, schema_text).execute(final_sql)
    return same_result(answer, gold_cache[task.id], task.ordered)
