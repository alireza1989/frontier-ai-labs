"""Week 23, run: the base model, the trained model and one API model in lab 11's harness, on the
SQL tasks, the private tasks and a Terminal-Bench subset, in Harbor, several times each.

    ./run.sh run --small          on a Mac with Docker: the tiny base and trained models served
                                  by mlx_lm, 2 SQL and 2 private tasks, 2 repeats, no API calls
    ./run.sh run                  full: prints the API baseline's expected cost and stops
    ./run.sh run --yes            full, including the API baseline (capped, see below)
    ./run.sh run --yes --no-api   full, without the API baseline

The suites:

    sql             lab 09's held-out SQL tasks as Harbor tasks (harbor_tasks.py)
    private         lab 12's 20 private tasks (labs/12-evaluation/tasks)
    terminal_bench  a seeded subset of Terminal-Bench 2 (lab 11's bench.py); full run only

Each local model is served by the serve stage's code (drivers/lab06_serve.py, `serve`): vLLM in
bf16 without a drafter on the GPU, so the comparison is between the models and not between
serving settings; mlx_lm in --small. Every trial becomes one record in <results>/runs.json, the
file the dashboard reads; <results>/run.json has the jobs, the summary and the comparison.

The API baseline makes paid calls only in a full run with --yes. Before it starts, the stage
prints the expected cost (tokens per trial from lab 11's committed runs) and the cap, and it
refuses to start if the estimate is above the cap ([api] max_usd, $5 by default, the repo's
cap per lab run). Before each job it stops if what was spent plus that job's trials at the
estimate would pass the cap; an errored trial, which Harbor records no cost for, is charged from
the agent's log as lab 11's step 3 audit does (drivers/_costs.py).
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import common as c

STAGE = "run"
SUITES = ("sql", "private", "terminal_bench")
LAB11_PRICES = (0.10, 0.50)  # what lab 11's runs were priced at (its README, "Status")


def settings(mode: c.Mode, cfgs: dict) -> dict:
    r, small = cfgs["run"], cfgs["run"]["small"]
    return {
        "subset_size": small["subset_size"] if mode.small else r["suites"]["subset_size"],
        "repeats": small["repeats"] if mode.small else r["runs"]["repeats"],
        "max_steps": small["max_steps"] if mode.small else r["harness"]["max_steps"],
        "price_in": small["price_in"] if mode.small else r["api"]["price_in"],
        "price_out": small["price_out"] if mode.small else r["api"]["price_out"],
        "gpu_usd_per_hour": cfgs["serve"]["small" if mode.small else "cost"]["gpu_usd_per_hour"],
        "suites": ["sql", "private"] if mode.small else list(SUITES),
        "variant": r["harness"]["variant"],
        "max_usd": r["api"]["max_usd"],
    }


def unrecorded_factor() -> dict:
    """How much more lab 11 spent than Harbor recorded: Harbor keeps no usage for an errored
    trial. From lab 11's step 3 audit of all its job folders (the agents' logs)."""
    path = c.LABS / "11-harness" / "results" / "step3_job_audit.json"
    jobs = json.loads(path.read_text())["result"]["totals_by_folder"]["jobs"]
    return {
        "factor": jobs["cost_usd"] / jobs["cost_usd_recorded_by_harbor"],
        "source": "labs/11-harness/results/step3_job_audit.json (totals_by_folder.jobs)",
    }


def tokens_per_trial() -> dict:
    """Input and output tokens per task of lab 11's chosen rung, from its committed step 4.

    Lab 11 records input tokens and dollars per task; output tokens follow from its prices."""
    path = c.LABS / "11-harness" / "results" / "step4_ladder.json"
    rung = json.loads(path.read_text())["result"]["ladder"]["b_offload"]
    n_in = rung["input_tokens_per_task"]
    p_in, p_out = LAB11_PRICES
    n_out = (rung["cost_per_task_usd"] - n_in * p_in / 1e6) / p_out * 1e6
    return {"input": n_in, "output": n_out, "source": "labs/11-harness/results/step4_ladder.json"}


def api_estimate(s: dict) -> dict:
    """Expected dollars of the API baseline: trials x tokens per trial x prices, raised by what
    Harbor left unrecorded in lab 11's runs (lab 11's tokens per task come from Harbor's record,
    so without this the estimate would be low by that much)."""
    t = tokens_per_trial()
    extra = unrecorded_factor()
    trials = len(s["suites"]) * s["subset_size"] * s["repeats"]
    per_trial = (t["input"] * s["price_in"] + t["output"] * s["price_out"]) / 1e6
    per_trial *= extra["factor"]
    return {
        "trials": trials,
        "tokens_per_trial": t,
        "unrecorded_factor": extra,
        "usd_per_trial": per_trial,
        "usd": trials * per_trial,
        "cap_usd": s["max_usd"],
        "note": "lab 11's tasks were Terminal-Bench 2; SQL and private tasks are likely shorter",
    }


def pick(names: list[str], n: int) -> list[str]:
    return sorted(random.Random(0).sample(sorted(names), n))


def build_suites(mode: c.Mode, s: dict) -> dict:
    """Each suite's task folder and task names."""
    n = s["subset_size"]
    out = {}
    rec = c.run_driver(
        mode,
        "suite_sql",
        "09-rl",
        "lab09_sql.py",
        {"action": "harbor_tasks", "n": n, "dest": str(mode.work / "tasks" / "sql")},
    )
    out["sql"] = {"path": str(mode.work / "tasks" / "sql"), "tasks": rec["result"]["tasks"]}
    private = c.LABS / "12-evaluation" / "tasks"
    names = [d.name for d in private.iterdir() if (d / "task.toml").exists()]
    out["private"] = {"path": str(private), "tasks": pick(names, n)}
    if "terminal_bench" in s["suites"]:
        rec = c.run_driver(
            mode, "suite_tb", "11-harness", "lab11_run.py", {"action": "tb_subset", "n": n}
        )
        # Records hold paths relative to the repository or the home folder (common.shown);
        # Harbor runs elsewhere, so it gets the absolute path back.
        path = Path(rec["result"]["path"]).expanduser()
        path = path if path.is_absolute() else c.ROOT.parent / path
        out["terminal_bench"] = {"path": str(path), "tasks": rec["result"]["tasks"]}
    return out


class LocalServer:
    """The serve stage's server for one model, in the background, for the length of a `with`."""

    def __init__(self, mode: c.Mode, label: str, model: dict):
        self.mode, self.label, self.model = mode, label, model
        self.ready = mode.work / f"server-{label}.json"

    def __enter__(self) -> dict:
        self.ready.unlink(missing_ok=True)
        spec = {
            "action": "serve",
            "model": self.model,
            "ready": str(self.ready),
            "max_model_len": 32768,
            "lab_dir": str(c.LABS / "06-serving"),
            "small": self.mode.small,
            "out": str(self.mode.work / "parts" / f"server-{self.label}.json"),
        }
        path = self.mode.work / "specs" / f"server-{self.label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec))
        cwd = self.mode.work / "06-serving"
        cwd.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        env["PYTHONPATH"] = str(c.LABS / "06-serving")
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        cmd = c.driver_command("06-serving", "lab06_serve.py", path)
        print(f"== run / server for {self.label}", flush=True)
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)
        deadline = time.time() + (300 if self.mode.small else 1800)
        while not self.ready.exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server for {self.label} exited while starting")
            if time.time() > deadline:
                self.__exit__()
                raise TimeoutError(f"the server for {self.label} did not come up")
            time.sleep(1)
        return json.loads(self.ready.read_text())

    def __exit__(self, *exc) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()


def jobs_spec(s: dict, suites: dict, label: str, kind: str, model_key: str) -> dict:
    return {
        "action": "jobs",
        "label": label,
        "job_prefix": f"{label}-{model_key}",  # a new model or settings never reuse old trials
        "usd_per_trial": api_estimate(s)["usd_per_trial"],
        "kind": kind,
        "suites": suites,
        "repeats": s["repeats"],
        "variant": s["variant"],
        "max_steps": s["max_steps"],
        "concurrent": 2 if kind != "api" else 4,
        "gpu_usd_per_hour": s["gpu_usd_per_hour"],
    }


def run_local(mode: c.Mode, s: dict, suites: dict, label: str, model: dict) -> dict:
    with LocalServer(mode, label, model) as server:
        key = c.digest([c.model_digest(model), s])
        spec = jobs_spec(s, suites, label, "local", key) | {
            "base_url": server["base_url"],
            "harbor_model": f"openai/{server['model']}",
            "price_in": 0.0,
            "price_out": 0.0,
            "max_usd": None,
        }
        return c.run_driver(mode, f"jobs_{label}", "11-harness", "lab11_run.py", spec)


def run_api(mode: c.Mode, cfgs: dict, s: dict, suites: dict) -> dict:
    key = c.digest([cfgs["model"]["baselines"]["api_model"], s])
    spec = jobs_spec(s, suites, "api", "api", key) | {
        "harbor_model": cfgs["model"]["baselines"]["api_model"],
        "price_in": s["price_in"],
        "price_out": s["price_out"],
        "max_usd": s["max_usd"],
    }
    return c.run_driver(mode, "jobs_api", "11-harness", "lab11_run.py", spec)


def reply_check(mode: c.Mode, parts: dict) -> dict:
    """Each model's SQL trials scored as lab 09's training scored a reply (drivers/
    lab09_replies.py): the query in the last reply, whether or not the agent wrote the file."""
    jobs = {
        part.removeprefix("jobs_"): [
            str(mode.work / "11-harness" / "jobs" / j["job"])
            for j in rec["result"]["jobs"]
            if "-sql-a" in j["job"]
        ]
        for part, rec in parts.items()
        if part.startswith("jobs_")
    }
    return c.run_driver(mode, "reply_check", "09-rl", "lab09_replies.py", {"jobs": jobs})


def summarise(records: list[dict]) -> dict:
    """The dashboard's own summary and comparison of these records."""
    sys.path.insert(0, str(c.ROOT))
    import dashboard

    summary = dashboard.summarise(records)
    suites = sorted({r["suite"] for r in records})
    return {
        "table": {f"{m}/{su}": v for (m, su), v in sorted(summary.items())},
        "trained_beats_base": {su: dashboard.beats(summary, su) for su in suites},
        "markdown": dashboard.table(summary),
    }


def main(argv: list[str] | None = None) -> None:
    def extra(p):
        p.add_argument("--yes", action="store_true", help="allow the API baseline's paid calls")
        p.add_argument("--no-api", action="store_true", help="leave out the API baseline")

    a = c.stage_args(STAGE, argv, extra)
    cfgs = c.load_configs()
    mode = c.Mode(a.small, STAGE)
    s = settings(mode, cfgs)
    estimate = api_estimate(s)
    with_api = not a.small and not a.no_api
    print(
        f"API baseline: {estimate['trials']} trials, expected ${estimate['usd']:.2f} "
        f"(${estimate['usd_per_trial']:.4f} a trial at ${s['price_in']}/${s['price_out']} per "
        f"million tokens), cap ${s['max_usd']}"
        + (" [--small: placeholder prices, no call is made]" if a.small else "")
    )
    if a.plan:
        suites = ", ".join(s["suites"])
        print(f"suites: {suites}; {s['subset_size']} tasks each, {s['repeats']} repeats")
        print(f"models: base, trained{', api' if with_api else ''}; harness rung {s['variant']}")
        return
    if not a.small:
        c.refuse_full(cfgs, STAGE)
        if with_api and not a.yes:
            print("The API baseline costs money. Rerun with --yes to allow it, or --no-api.")
            sys.exit(c.EXIT_NOT_READY)
        if with_api and estimate["usd"] > s["max_usd"]:
            print(f"The estimate is above the cap of ${s['max_usd']}; not starting.")
            sys.exit(c.EXIT_NOT_READY)
    t0 = time.perf_counter()
    suites = build_suites(mode, s)
    models = {"base": c.base_model(mode, cfgs), "trained": c.trained_model(mode)}
    parts, records = {}, []
    for label, model in models.items():
        rec = run_local(mode, s, suites, label, model)
        parts[f"jobs_{label}"] = rec
        records += rec["result"]["records"]
    if with_api:
        rec = run_api(mode, cfgs, s, suites)
        parts["jobs_api"] = rec
        records += rec["result"]["records"]
    parts["reply_check"] = reply_check(mode, parts)
    c.update_runs(mode.runs_json, records)
    summary = summarise(records)
    print(summary["markdown"])
    c.write_stage(
        mode,
        {
            "status": "finished",
            "settings": s,
            "models": {label: c.shown(model) for label, model in models.items()}
            | ({"api": cfgs["model"]["baselines"]["api_model"]} if with_api else {}),
            "suites": suites,
            "api": {
                "ran": with_api,
                "estimate": estimate,
                "skipped_because": None
                if with_api
                else ("--small makes no API calls" if a.small else "--no-api"),
            },
            "api_usd": parts.get("jobs_api", {}).get("result", {}).get("api_usd", 0.0),
            "reply_check": {
                label: {k: v for k, v in r.items() if k != "rows"}
                for label, r in parts["reply_check"]["result"].items()
            },
            "summary": {k: v for k, v in summary.items() if k != "markdown"},
            "stage_seconds": time.perf_counter() - t0,
            "parts": parts,
        },
    )


if __name__ == "__main__":
    main()
