# Same as solution/step4.py: nothing to write in this file.
"""Step 4: how faithful is the simulated database, and does success in it predict success for real?

Run with ./run.sh step4 --model <litellm model id>. Needs the model's API key. Without
--model it stops; --dry-run prints an estimated cost and calls nothing.

Part 1, fidelity: the 200 gold queries run on the real database and on the simulator. An
exact match is the same rows (order counts only when the query has ORDER BY). Writes
step4_sql_fidelity.json.

Part 2, agents: an LLM agent answers each of the 60 held-out questions `--samples` times in
two settings, and writes the same file.
  real  the agent's queries run on the real database; judged on the real database.
  sim   the agent's queries run on the simulator; judged two ways: in the simulator (its
        answer to the final query equals its answer to the gold query, what a reward inside
        the simulator could use), and on the real database (does the final query really work).
The question is whether per-task success in the simulator predicts per-task success for real.
"""

from __future__ import annotations

import argparse
import time

from flab import results_dir, write_result

from .fidelity import exact_match_report, success_agreement
from .llm import FakeLLM, Meter
from .sqlcommon import DB_PATH, SMALL, add_llm_arguments, estimate, make_llm, setup
from .sqlsim import RealDB, SimulatedDB, judge_real, judge_sim, run_agent
from .sqlworld import run_query

OUT = results_dir(__package__)


def fidelity(llm, tasks, schema_text) -> dict:
    real, sim = [], []
    for i, t in enumerate(tasks):
        real.append(run_query(DB_PATH, t.sql))
        sim.append(SimulatedDB(llm, schema_text).execute(t.sql))
        if (i + 1) % 25 == 0:
            print(f"  fidelity: {i + 1}/{len(tasks)}")
    report = exact_match_report(tasks, real, sim)
    report["examples"] = [
        {"task": t.id, "level": t.level, "sql": t.sql, "real_rows": r.rows[:3] if r.ok else None,
         "simulated_rows": s.rows[:3] if s.ok else None, "simulated_error": s.error}
        for t, r, s in list(zip(tasks, real, sim, strict=True))[::20]
    ]  # fmt: skip
    return report


def agent_runs(llm, tasks, schema_text, samples: int) -> dict:
    held = [t for t in tasks if t.heldout]
    real_env, gold_cache = RealDB(DB_PATH), {}
    per_task = {
        t.id: {"real_judged_real": [], "sim_judged_sim": [], "sim_judged_real": []} for t in held
    }
    for n, t in enumerate(held):
        for _ in range(samples):
            ep = run_agent(llm, real_env, schema_text, t.question, t.id)
            per_task[t.id]["real_judged_real"].append(judge_real(DB_PATH, t, ep.final_sql))
            sim = SimulatedDB(llm, schema_text, keep_history=True)
            ep = run_agent(llm, sim, schema_text, t.question, t.id)
            per_task[t.id]["sim_judged_sim"].append(
                judge_sim(llm, schema_text, t, ep.final_sql, gold_cache)
            )
            per_task[t.id]["sim_judged_real"].append(judge_real(DB_PATH, t, ep.final_sql))
        if (n + 1) % 10 == 0:
            print(f"  agents: {n + 1}/{len(held)} tasks")
    rate = lambda key: [sum(per_task[t.id][key]) / samples for t in held]  # noqa: E731
    return {
        "samples_per_task": samples,
        "tasks": len(held),
        "per_task": per_task,
        "sim_judged_by_sim_vs_real_judged_real": success_agreement(
            rate("real_judged_real"), rate("sim_judged_sim")
        ),
        "sim_judged_by_real_vs_real_judged_real": success_agreement(
            rate("real_judged_real"), rate("sim_judged_real")
        ),
        "by_level_mean_success": {
            level: {
                key: sum(sum(per_task[t.id][key]) / samples for t in held if t.level == level)
                / sum(1 for t in held if t.level == level)
                for key in ("real_judged_real", "sim_judged_sim", "sim_judged_real")
            }
            for level in ("easy", "medium", "hard")
        },
    }


def dry_run(args, tasks, schema_text) -> None:
    model = args.model or "claude-haiku-5-5"
    fake = FakeLLM(lambda m: '{"rows": [[1, "x", 2.5]]}')
    for t in tasks:
        SimulatedDB(fake, schema_text).execute(t.sql)
    print("part 1, fidelity:", estimate(fake, model, output_tokens_per_call=400))

    state = {"n": 0}

    def agent_reply(messages):  # an episode of three queries and a final answer
        if messages[0]["content"].startswith("You play a SQLite"):
            return '{"rows": [[1, "x", 2.5]]}'
        state["n"] += 1
        return (
            "FINAL: SELECT 1"
            if sum(m["role"] == "assistant" for m in messages) >= 3
            else "RUN: SELECT 1"
        )

    fake = FakeLLM(agent_reply)
    held = [t for t in tasks if t.heldout]
    for t in held:
        env = RealDB(DB_PATH)
        run_agent(fake, env, schema_text, t.question, t.id)
        run_agent(
            fake, SimulatedDB(fake, schema_text, keep_history=True), schema_text, t.question, t.id
        )
        for _ in range(2):  # the two simulator judgements of this episode
            SimulatedDB(fake, schema_text).execute(t.sql)
    per_episode = estimate(fake, model, output_tokens_per_call=400)
    scale = args.samples
    per_episode["cost_usd_estimated"] = round(per_episode["cost_usd_estimated"] * scale, 4)
    per_episode["calls"] *= scale
    print(f"part 2, agents ({scale} samples per task):", per_episode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_llm_arguments(parser, default_budget=3.0)
    parser.add_argument("--part", choices=["fidelity", "agents", "both"], default="both")
    parser.add_argument("--samples", type=int, default=1 if SMALL else 3)
    args = parser.parse_args()
    tasks, schema_text = setup()
    if args.dry_run:
        dry_run(args, tasks, schema_text)
        return

    meter = Meter(args.budget_usd)
    llm = make_llm(args, meter)
    result: dict = {}
    t0 = time.perf_counter()
    try:
        if args.part in ("fidelity", "both"):
            result["fidelity"] = fidelity(llm, tasks, schema_text)
            print({k: v for k, v in result["fidelity"].items() if k != "examples"})
        if args.part in ("agents", "both"):
            result["agents"] = agent_runs(llm, tasks, schema_text, args.samples)
            print({k: v for k, v in result["agents"].items() if k != "per_task"})
    except Exception as e:  # keep the cost record of a run that stopped, whatever stopped it
        result["stopped_by"] = f"{type(e).__name__}: {e}"
        print(f"stopped: {result['stopped_by']}")
    result["llm"] = meter.summary()
    result["seconds"] = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"wrote {write_result(OUT / 'step4_sql_fidelity.json', result)}")


if __name__ == "__main__":
    main()
