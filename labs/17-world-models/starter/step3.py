# Same as solution/step3.py: nothing to write in this file.
"""Step 3: an LLM plays the SQL database from its schema and a few sample rows.

Run with ./run.sh step3 --model <litellm model id>. Needs the model's API key in the
environment. Without --model it stops; with --dry-run it prints an estimated cost and calls
nothing. Writes step3_simulator_demo.json and step3_simulator_prompt.txt.

The simulator (sqlsim.SimulatedDB) is built from one string: the schema with the first
three rows of each table. This step prints that string, checks that no other row of the real
database appears in it, and sends 12 gold queries (4 per level) to the simulator, showing its
answer next to the real one.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from .llm import FakeLLM, Meter
from .sqlcommon import DB_PATH, add_llm_arguments, estimate, make_llm, setup
from .sqlsim import SimulatedDB
from .sqlworld import TABLES, run_query, same_result

OUT = results_dir(__package__)
N_PER_LEVEL = 4


def leaked_rows(schema_text: str) -> list[str]:
    """Real values that appear in the simulator's text although they are not in a sample row.

    Checks the unique text values (customer and product names) of every row after the third.
    """
    leaks = []
    for table, col in (("customers", "name"), ("products", "name")):
        rows = run_query(DB_PATH, f"SELECT {col} FROM {table} ORDER BY rowid").rows
        for (value,) in rows[3:]:
            if value in schema_text:
                leaks.append(f"{table}.{col}={value}")
    return leaks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_llm_arguments(parser, default_budget=0.5)
    args = parser.parse_args()
    tasks, schema_text = setup()
    probes = [
        t
        for lvl in ("easy", "medium", "hard")
        for t in [x for x in tasks if x.level == lvl][:N_PER_LEVEL]
    ]
    print(f"the simulator is told this and nothing else:\n\n{schema_text}\n")
    leaks = leaked_rows(schema_text)
    print(f"real rows beyond the samples that appear in that text: {len(leaks)}")
    assert not leaks, leaks
    assert len(TABLES) == 4

    if args.dry_run:
        fake = FakeLLM(lambda m: '{"rows": [[1, "x", 2.5]]}')
        sim = SimulatedDB(fake, schema_text)
        for t in probes:
            sim.execute(t.sql)
        print(estimate(fake, args.model or "claude-haiku-5-5", output_tokens_per_call=400))
        return

    meter = Meter(args.budget_usd)
    llm = make_llm(args, meter)
    records = []
    stopped = None
    for t in probes:
        real = run_query(DB_PATH, t.sql)
        try:
            simulated = SimulatedDB(llm, schema_text).execute(t.sql)
        except Exception as e:  # keep the cost record of a run that stopped
            stopped = f"{type(e).__name__}: {e}"
            print(f"stopped: {stopped}")
            break
        match = same_result(real, simulated, t.ordered)
        records.append(
            {
                "task": t.id,
                "level": t.level,
                "sql": t.sql,
                "real_rows": real.rows[:5],
                "simulated_rows": simulated.rows[:5] if simulated.ok else None,
                "simulated_error": simulated.error,
                "exact_match": match,
            }
        )
        print(f"{t.level:6} match={match!s:5} {t.sql[:90]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step3_simulator_prompt.txt").write_text(schema_text + "\n")
    path = write_result(
        OUT / "step3_simulator_demo.json",
        {
            "probes": records,
            "real_rows_leaked_into_prompt": len(leaks),
            "stopped_by": stopped,
            "llm": meter.summary(),
        },
    )
    n_match = sum(r["exact_match"] for r in records)
    print(f"{n_match} of {len(records)} exact matches. {meter.summary()}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
