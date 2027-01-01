# Same as solution/step8.py: nothing to write in this file.
"""Step 8: open the sealed split. Hand-tuned harness against the best searched one.

Run with ./run.sh step8 --oracle   (free, Docker) the reference solutions of the 10 private tasks
                                   must all score 1, and doing nothing must score 0, before any
                                   agent runs on them
         ./run.sh step8 --yes --tuned <rung> --searched <version or "best">
                                   (paid) each harness on the 30 sealed tasks once and on the 10
                                   private tasks three times

Status: ran on 31 December 2026 (b_offload and v02 on the sealed split) and 1 January 2027 (v06
on the sealed split, the private-task checks, both harnesses on the private tasks) with
claude-haiku-5-5. Neither dev-to-sealed drop is larger than the noise band (v06's is 0.6 points
inside it); both harnesses solved every private task in every run. Run only after step 7 is
finished: this is the one time the sealed tasks run. The dev-to-test drop of each harness is
compared with the noise band; a drop larger than the band means the harness was tuned to the dev
split.

The 10 private tasks (tasks/, copied from lab 12 by step 1) are small SQL, log and CSV tasks, far
easier than Terminal-Bench, so a drop from dev to private says little about overfitting on its
own; what the private runs can show is how the two harnesses compare on tasks neither was tuned
on. One private task is 10 points, so they run three times each and the spread is reported.
Job names are `sealed-<harness>` and `private-<harness>-<run>`; a job that finished earlier is
not run again, so a second call only rewrites the result file.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench, meta
from .metrics import read_job, summarise
from .step3 import audit_job

OUT = results_dir(__package__)
PRIVATE = bench.LAB / "tasks"
PRIVATE_RUNS = 3


def private_tasks() -> list[str]:
    return sorted(p.name for p in PRIVATE.iterdir() if (p / "task.toml").exists())


def reference_run(agent: str) -> dict[str, bool]:
    """Harbor's `oracle` agent (each task's solution/solve.sh) or `nop` (does nothing) on the
    private tasks: solved or not, by task. Free; needs Docker."""
    job = bench.JOBS / f"private-{agent}"
    if not (job / "result.json").exists():
        import subprocess

        cmd = ["harbor", "run", "-p", str(PRIVATE), "-a", agent, "-o", str(bench.JOBS)]
        subprocess.run([*cmd, "--job-name", job.name, "-n", "4", "-y", "-q"], check=True)
    return {r["task"]: r["solved"] for r in meta.trial_rows(job)}


def oracle() -> None:
    """Every private task must be solved by its reference solution and not by doing nothing."""
    solved, idle = reference_run("oracle"), reference_run("nop")
    tasks = private_tasks()
    ok = sorted(solved) == tasks == sorted(idle) and all(solved.values())
    ok = ok and not any(idle.values())
    print(
        f"oracle solved {sum(solved.values())} of {len(tasks)}; doing nothing solved "
        f"{sum(idle.values())}"
    )
    result = {
        "agents": "oracle runs each task's solution/solve.sh; nop does nothing",
        "solved": solved,
        "solved_by_nop": idle,
        "all_pass": ok,
    }
    print(f"wrote {write_result(OUT / 'step8_private_oracle.json', result)}")
    if not ok:
        raise SystemExit("fix the private tasks before running step 8")


def run(name: str, job: str, tasks: list[str], settings: str | None, path=None) -> dict:
    model = bench.need_api()
    folder = bench.run_job(
        bench.LOOP_AGENT,
        job,
        tasks,
        model,
        None if settings else name,
        path=path,
        settings_file=settings,
    )
    row = summarise(read_job(folder))
    audit = audit_job(folder)
    trials = meta.trial_rows(folder)
    row["solved_tasks"] = sorted(r["task"] for r in trials if r["solved"])
    # why each unsolved trial ended: the agent's stop reason, or Harbor's exception
    row["unsolved"] = {
        r["task"]: r["stop_reason"] or f"harbor: {r['exception']}"
        for r in trials
        if not r["solved"]
    }
    row["cost_usd_recorded_by_harbor"] = audit["cost_usd_recorded_by_harbor"]
    row["cost_usd_all_trials"] = audit["cost_usd"]
    row["cost_per_solved_usd_all_trials"] = audit["cost_per_solved_usd"]
    return row


def spread(rates: list[float]) -> dict:
    return {
        "runs": rates,
        "mean": sum(rates) / len(rates),
        "spread_points": 100 * (max(rates) - min(rates)),
    }


def dev_rate(name: str) -> float:
    job = f"ladder-{name}" if not name.startswith("v") else f"search-{name}"
    return summarise(read_job(bench.JOBS / job))["pass_rate"]


def main() -> None:
    if "--oracle" in sys.argv:
        oracle()
        return
    if "--yes" not in sys.argv or "--tuned" not in sys.argv or "--searched" not in sys.argv:
        print("usage: step8 --yes --tuned <rung> --searched <search version or best>. Not run.")
        return
    tuned = sys.argv[sys.argv.index("--tuned") + 1]
    searched = sys.argv[sys.argv.index("--searched") + 1]
    if searched == "best":
        searched = meta.best(meta.SEARCH).name
    if not json.loads((OUT / "step8_private_oracle.json").read_text())["result"]["all_pass"]:
        raise SystemExit("run ./run.sh step8 --oracle first; every private task must pass")
    model, spec = bench.need_api(), json.loads(bench.SPLIT_FILE.read_text())
    band = json.loads((OUT / "step2_noise.json").read_text())["result"]["settings"]["default"]
    band_points = max(band["spread_points"], 100 * band["band"]["half_width"])
    todo = [f"sealed-{n}" for n in (tuned, searched)] + [
        f"private-{n}-{i}" for n in (tuned, searched) for i in range(1, PRIVATE_RUNS + 1)
    ]
    todo = [j for j in todo if not (bench.JOBS / j / "result.json").exists()]
    print(f"jobs to run: {todo or 'none'}")
    if todo:  # a guess from the dev runs: about $0.02 a sealed task, far less a private one
        n = sum(30 if j.startswith("sealed") else 10 for j in todo)
        print(f"estimate: at most about ${0.02 * n:.2f} (at $0.02 a task)", flush=True)
    out = {}
    for label, name in (("tuned", tuned), ("searched", searched)):
        settings = str(meta.SEARCH / name / "harness.json") if label == "searched" else None
        dev = dev_rate(name)
        sealed = run(name, f"sealed-{name}", spec["sealed"], settings)
        private = [
            run(name, f"private-{name}-{i}", private_tasks(), settings, str(PRIVATE))
            for i in range(1, PRIVATE_RUNS + 1)
        ]
        p = spread([r["pass_rate"] for r in private])
        out[label] = {
            "harness": name,
            "dev": dev,
            "sealed": sealed["pass_rate"],
            **meta.overfit(dev, sealed["pass_rate"], band_points),
            "private": p,
            "dev_to_private": meta.overfit(dev, p["mean"], band_points),
            "sealed_run": sealed,
            "private_runs": private,
        }
        print(label, name, {k: out[label][k] for k in ("dev", "sealed", "drop_points")}, p)
    cost = sum(
        r["cost_usd_all_trials"]
        for h in out.values()
        for r in [h["sealed_run"], *h["private_runs"]]
    )
    path = write_result(
        OUT / "step8_sealed.json",
        {
            "model": model,
            "noise_band_points": band_points,
            "private_tasks": private_tasks(),
            "harnesses": out,
            "cost_usd_all_trials": cost,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
