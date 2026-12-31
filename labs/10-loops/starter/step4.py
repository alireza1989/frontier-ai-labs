# Same as solution/step4.py: nothing to write in this file.
"""Step 4: the ablation table, and which ingredient bought the most per dollar.

Run with ./run.sh step4           (free; reads the job folders of steps 2 and 3)
         ./run.sh step4 --audit   (free; reads every job folder again and writes
                                  results/step4_audit.json: errors, cost and tokens from the
                                  agent's own logs, and each variant against both baseline runs)

Status: ran on 31 December 2026 on the jobs of steps 2 and 3; the audit ran the same day.

The table's cost and tokens are what Harbor recorded. A trial that ends in an error (here, a
command that ran past its 120-second limit, which Harbor 0.31.0 raises as a RuntimeError and
the loop's HarborShell did not catch) never hands its totals to Harbor, so Harbor records no
tokens or cost for it. The audit takes those from the agent's trajectory.jsonl, which has one
line per model reply with its tokens and cost. It also counts, for each variant, the tasks it
solved that a baseline run did not and the other way round, with an exact sign test on those
counts, because with 20 tasks a few tasks either way is what two runs of the same code differ by.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

from flab import results_dir, write_result

from . import ablation, bench
from .harbor_agent import VARIANTS

OUT = results_dir(__package__)


def read_log(trial: Path) -> list[dict]:
    """The loop's own log of one trial; mini-SWE-agent writes none, so it is empty there."""
    log = trial / "agent" / "trajectory.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this uneven between `gained`
    and `lost` if each changed task were a fair coin. 1.0 when nothing changed."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def audit_job(folder: Path) -> dict:
    """One job: solved tasks, errors, and cost and tokens as recorded and from the logs."""
    trials, solved, errors, timeouts, unrecorded = 0, [], {}, [], []
    cost = {"recorded": 0.0, "logs": 0.0, "all": 0.0}
    tokens = {"recorded": 0, "logs": 0, "all": 0}
    replies, counts, recorded_trials = [], {}, []
    for path in sorted(folder.glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        trials += 1
        task = r["task_name"].split("/")[-1]
        ok = float(((r.get("verifier_result") or {}).get("rewards") or {}).get("reward", 0)) >= 1
        if ok:
            solved.append(task)
        error = r.get("exception_info")
        if error:
            errors.setdefault(error["exception_type"], []).append(task)
            if "Command timed out" in error.get("exception_message", ""):
                timeouts.append({"task": task, "solved": ok})
        agent = r.get("agent_result") or {}
        log = read_log(path.parent)
        for e in log:  # what the ingredients did: refusals, blocks, evaluator and compaction calls
            name = e["event"] if e["event"] != "model_reply" else f"reply_{e.get('who')}"
            if e["event"] == "end":
                name = f"stop_{e['stop_reason']}"
            if e["event"] in ("finish_refused", "blocked", "model_reply", "end"):
                counts[name] = counts.get(name, 0) + 1
        events = [e for e in log if e.get("event") == "model_reply"]
        replies += [(e["input_tokens"], e["output_tokens"], e["cost_usd"]) for e in events]
        log_cost = sum(e["cost_usd"] for e in events)
        log_tokens = sum(e["input_tokens"] + e["output_tokens"] for e in events)
        harbor_tokens = (agent.get("n_input_tokens") or 0) + (agent.get("n_output_tokens") or 0)
        if agent.get("cost_usd") is None:
            unrecorded.append(task)
        else:  # Harbor's record of the trial: (tokens in, tokens out, cost)
            recorded_trials.append(
                (
                    agent.get("n_input_tokens") or 0,
                    agent.get("n_output_tokens") or 0,
                    agent["cost_usd"],
                )
            )
        cost["recorded"] += agent.get("cost_usd") or 0.0
        tokens["recorded"] += harbor_tokens
        cost["logs"] += log_cost
        tokens["logs"] += log_tokens
        cost["all"] += log_cost if agent.get("cost_usd") is None else agent["cost_usd"]
        tokens["all"] += log_tokens if agent.get("cost_usd") is None else harbor_tokens
    n, job = len(solved), json.loads((folder / "result.json").read_text())
    start, end = job.get("started_at"), job.get("finished_at")
    return {
        "minutes": (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        / 60
        if start and end
        else None,
        "trials": trials,
        "solved": n,
        "solved_tasks": solved,
        "errors": errors,
        "command_timeouts": timeouts,
        "trials_with_no_recorded_usage": unrecorded,
        "log_events": counts,
        "largest_input_tokens_in_one_call": max((i for i, _, _ in replies), default=None),
        "cost_usd_recorded_by_harbor": cost["recorded"],
        "cost_usd_from_agent_logs": cost["logs"] if replies else None,
        "cost_usd_all_trials": cost["all"],
        "cost_per_solved_usd_recorded": cost["recorded"] / n if n else None,
        "cost_per_solved_usd_all_trials": cost["all"] / n if n else None,
        "tokens_per_task_recorded": tokens["recorded"] / trials if trials else None,
        "tokens_per_task_all_trials": tokens["all"] / trials if trials else None,
        "_replies": replies,
        "_recorded_trials": recorded_trials,
    }


def implied_prices(replies: list[tuple[int, int, float]]) -> dict:
    """The prices (dollars per million tokens) the logged replies were charged at, by least
    squares on cost = tokens_in * p_in + tokens_out * p_out, and the largest miss."""
    sxx = sum(i * i for i, _, _ in replies)
    syy = sum(o * o for _, o, _ in replies)
    sxy = sum(i * o for i, o, _ in replies)
    sxc = sum(i * c for i, _, c in replies)
    syc = sum(o * c for _, o, c in replies)
    det = sxx * syy - sxy * sxy
    p_in, p_out = (sxc * syy - syc * sxy) / det, (syc * sxx - sxc * sxy) / det
    worst = max(abs(c - i * p_in - o * p_out) for i, o, c in replies)
    return {
        "usd_per_million_in": round(p_in * 1e6, 6),
        "usd_per_million_out": round(p_out * 1e6, 6),
        "replies": len(replies),
        "largest_difference_usd": worst,
    }


def audit() -> None:
    jobs = {f.name: audit_job(f) for f in sorted(bench.JOBS.iterdir()) if f.is_dir()}
    replies = [x for job in jobs.values() for x in job.pop("_replies")]
    mini_trials = jobs["mini-swe-agent"]["_recorded_trials"]
    for job in jobs.values():
        job.pop("_recorded_trials")
    tasks = set(json.loads(bench.SUBSET_FILE.read_text())["tasks"])
    compared = {}
    for base in ("loop-baseline", "loop-baseline-rerun"):
        ref = set(jobs[base]["solved_tasks"])
        for name, job in jobs.items():
            if name == base:
                continue
            mine = set(job["solved_tasks"])
            gained, lost = len(mine - ref), len(ref - mine)
            extra = (job["cost_usd_all_trials"] - jobs[base]["cost_usd_all_trials"]) / len(tasks)
            compared.setdefault(base, {})[name] = {
                "gained": gained,
                "lost": lost,
                "sign_test_p": sign_test(gained, lost),
                "extra_usd_per_task_all_trials": extra,
            }
    loops = [job for name, job in jobs.items() if name.startswith("loop-")]
    solved_by = {t: sum(t in job["solved_tasks"] for job in loops) for t in sorted(tasks)}
    keys = ("cost_usd_recorded_by_harbor", "cost_usd_all_trials")
    total = {k: sum(j[k] for j in jobs.values()) for k in keys}
    for name, job in jobs.items():
        print(
            f"{name:20} solved {job['solved']:2}  timeouts {len(job['command_timeouts'])}  "
            f"${job['cost_usd_recorded_by_harbor']:.4f} recorded, "
            f"${job['cost_usd_all_trials']:.4f} all trials"
        )
    print(compared["loop-baseline"])
    result = {
        "what": "every Harbor job of steps 2 and 3, read back after the runs. "
        "cost_usd_all_trials takes Harbor's record where it has one and otherwise the sum of "
        "the cost of each model reply in the loop's trajectory.jsonl (mini-SWE-agent writes "
        "no such log; Harbor recorded its cost for every trial). command_timeouts are trials "
        "that ended with Harbor's 'Command timed out' RuntimeError; the verifier still ran, so "
        "some of them count as solved. log_events counts, over the job's trials, refused "
        "finishes, blocked commands, model replies by caller and stop reasons (a trial that "
        "errored has no stop event). largest_input_tokens_in_one_call is the largest prompt of "
        "any logged call (compaction starts at 70% of a 128,000-token window, 89,600 tokens). "
        "minutes is the job's wall time (4 trials at a time). Implied prices are fitted to "
        "the loop's logged replies and, for mini-SWE-agent, to Harbor's record of each trial's "
        "tokens and cost. paired compares the solved tasks of each job with each baseline run: "
        "gained and lost tasks, an exact two-sided sign test on them, and the extra cost per "
        "task over that baseline run, counting all trials. loop_runs_that_solved_each_task "
        "counts, for each task, the 7 runs of the loop (two baselines and five variants) that "
        "solved it.",
        "tasks": len(tasks),
        "implied_prices_of_loop_replies": implied_prices(replies),
        "implied_prices_of_mini_swe_agent_trials": implied_prices(mini_trials),
        "jobs": jobs,
        "paired": compared,
        "loop_runs_that_solved_each_task": solved_by,
        "total": total,
    }
    print(f"wrote {write_result(OUT / 'step4_audit.json', result)}")


def main() -> None:
    if "--audit" in sys.argv:
        audit()
        return
    table = {}
    for variant in VARIANTS:
        name = "loop-baseline" if variant == "baseline" else f"loop-{variant}"
        folder = bench.JOBS / name
        if not any(folder.glob("*/result.json")):
            print(f"needs {folder}: run steps 2 and 3 first. Not run.")
            return
        table[variant] = ablation.summarise(ablation.read_trials(folder))
    rerun = ablation.summarise(ablation.read_trials(bench.JOBS / "loop-baseline-rerun"))
    best = ablation.best_per_dollar(table)
    for name, row in table.items():
        print(
            f"{name:12} pass {row['pass_rate']:.2f}  $/solved {row['cost_per_solved_usd']}  "
            f"tokens/task {row['tokens_per_task']:.0f}  s/task {row['seconds_per_task']}"
        )
    print(f"baseline rerun pass rate {rerun['pass_rate']:.2f}; best per dollar: {best}")
    result = {"table": table, "baseline_rerun": rerun, "best_per_dollar": best}
    print(f"wrote {write_result(OUT / 'step4_table.json', result)}")


if __name__ == "__main__":
    main()
