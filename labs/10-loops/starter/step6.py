# Same as solution/step6.py: nothing to write in this file.
"""Step 6: the Tier 0 baseline again, on an open model served by vLLM on the rented GPU.

Run with ./run.sh step6              on the GPU machine (after ./run.sh setup)
         ./run.sh step6 --loop-only  skip the mini-SWE-agent job (saves about an hour of GPU)
         ./run.sh step6 --smoke      on a laptop: a scripted server instead of vLLM, no Harbor

Status: ran on 31 December 2026 on one H100 (README, results/step6_own_model.json).

It serves Qwen3-Coder-30B-A3B-Instruct (FP8) with vLLM, then runs the same
Harbor jobs as step 2 on the same 20 Terminal-Bench 2 tasks: this loop with the `baseline`
variant, and mini-SWE-agent. The only differences from step 2 are the model, the job names and
how many trials run at once (8 instead of 4, to save GPU time). The loop's base URL is
http://localhost:8000/v1, as the brief's check asks. mini-SWE-agent runs inside each task's
container, where localhost is the container itself, so it reaches the same server at the Docker
bridge's address instead. If results/step2_baseline.json exists (Tier 0's API run), the result
records the gap in points between the API model and the open model.

mini-SWE-agent 3.1.0 asks LiteLLM for the model's context window and stops with "Please set
`model.context_window`" when LiteLLM does not know the model, as with a local vLLM name. Its job
therefore gets one more agent kwarg than step 2's, `config={"model": {"context_window": ...}}`,
which Harbor 0.31.0 writes to a YAML file layered over mini-SWE-agent's own config
(harbor/agents/installed/mini_swe_agent.py, `config` and `-c /tmp/mswea-config/custom.yaml`;
minisweagent/models/litellm_model.py, `context_window`).

A spot VM can be taken back mid-job: a rerun resumes an unfinished job with `harbor jobs
resume` and skips a finished one. Two kinds of finished job are run again. A job in which every
trial failed with an exception (the first mini-SWE-agent job, before the fix above) is moved to
outputs/jobs/failed/ and started afresh. Trials of the loop's job that ended with Harbor's
"Command timed out" RuntimeError (from before harbor_agent.py turned that into exit code 124)
are removed and run again, once, with `harbor jobs resume -f RuntimeError`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from flab import results_dir, write_result

from . import ablation, bench, serve

OUT = results_dir(__package__)
MODEL = f"openai/{serve.SERVED_NAME}"  # Harbor's provider/model form: an OpenAI-compatible API
CONCURRENT = 8
CONTEXT_WINDOW = 128_000  # the loop's Config.context_window; vLLM serves 131,072 tokens
JOBS = {"loop": "tier1-loop-baseline", "mini": "tier1-mini-swe-agent"}
STATE = bench.OUTPUTS / "tier1-step6-state.json"
GPU_PRICE = float(os.environ.get("FLAB_GPU_USD_PER_HOUR", "6.59"))  # a3-highgpu-1g, spot
GPU_MACHINE = os.environ.get("FLAB_GPU_MACHINE", "a3-highgpu-1g (1 x H100 80 GB), spot")


def loop_command(tasks: list[str]) -> list[str]:
    return bench.job_command(
        bench.LOOP_AGENT, tasks, MODEL, JOBS["loop"], "baseline", concurrent=CONCURRENT
    )


def mini_command(tasks: list[str]) -> list[str]:
    cmd = bench.job_command(bench.MINI, tasks, MODEL, JOBS["mini"], concurrent=CONCURRENT)
    config = {"model": {"context_window": CONTEXT_WINDOW}}
    return cmd + ["--ak", f"config={json.dumps(config)}"]


def client_env(base_url: str, api_key: str) -> dict[str, str]:
    """What changes in the environment of a Harbor job: where the model is, and its key. The
    prices are 0 because the model costs GPU time, not tokens; the GPU cost is added below."""
    return {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": api_key,
        "FLAB_PRICE_IN": "0",
        "FLAB_PRICE_OUT": "0",
        "PYTHONPATH": str(bench.LAB),
    }


def docker_bridge_address() -> str:
    """The host's address on Docker's default bridge (usually 172.17.0.1), which containers can
    reach. Harbor's task containers sit on their own networks, but traffic to any of the host's
    addresses is delivered to the host."""
    fmt = "{{(index .IPAM.Config 0).Gateway}}"
    out = subprocess.run(
        ["docker", "network", "inspect", "bridge", "--format", fmt],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def job_state(folder: Path) -> str:
    """'done', 'started' (a config.json but no finish time) or 'new'."""
    result = folder / "result.json"
    if result.exists() and json.loads(result.read_text()).get("finished_at"):
        return "done"
    return "started" if (folder / "config.json").exists() else "new"


def trial_errors(folder: Path) -> list[dict]:
    """For each trial of a job: its exception type and message (None if it had none)."""
    out = []
    for path in sorted(folder.glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        e = r.get("exception_info") or {}
        out.append({"type": e.get("exception_type"), "message": e.get("exception_message", "")})
    return out


def all_failed(folder: Path) -> bool:
    errors = trial_errors(folder)
    return bool(errors) and all(e["type"] for e in errors)


def timed_out_trials(folder: Path) -> int:
    """Trials that ended with Harbor's "Command timed out" RuntimeError."""
    return sum(
        e["type"] == "RuntimeError" and "timed out" in e["message"] for e in trial_errors(folder)
    )


def plan_job(name: str, spent: dict, move: bool = True) -> str:
    """What to do with a job: 'run', 'resume', 'retry-timeouts' or 'skip'. With `move`, a
    finished job in which every trial failed goes to outputs/jobs/failed/, so it runs afresh."""
    folder = bench.JOBS / name
    state = job_state(folder)
    if state == "done" and all_failed(folder):
        if move:
            target = bench.JOBS / "failed" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), target)
            print(f"{name}: every trial failed; moved to {target} and starting again")
            agent = next(k for k, v in JOBS.items() if v == name)
            spent[f"{agent}-failed-run-s"] = spent.get(agent, 0.0)
            spent[agent] = 0.0
        return "run"
    if state == "done" and timed_out_trials(folder) and not spent.get(f"{name}-retried"):
        return "retry-timeouts"
    return {"done": "skip", "started": "resume", "new": "run"}[state]


def run_or_resume(cmd: list[str], name: str, env: dict[str, str], spent: dict) -> float:
    """Run a Harbor job, resume it if a spot preemption cut it short, run again what failed
    before the fixes (see the docstring), or skip it if it is done. Returns the seconds spent."""
    folder = bench.JOBS / name
    action = plan_job(name, spent)
    if action == "skip":
        print(f"{name}: finished earlier, not running again")
        return 0.0
    if action == "resume":
        print(f"{name}: resuming the unfinished job")
        cmd = ["harbor", "jobs", "resume", "-p", str(folder)]
    if action == "retry-timeouts":
        n = timed_out_trials(folder)
        print(f"{name}: running the {n} trials that hit Harbor's command time-out again")
        cmd = ["harbor", "jobs", "resume", "-p", str(folder), "-f", "RuntimeError"]
        spent[f"{name}-retried"] = n
    t0 = time.time()
    subprocess.run(cmd, check=True, env={**os.environ, **env})
    return time.time() - t0


def job_hours(folder: Path) -> float | None:
    r = json.loads((folder / "result.json").read_text())
    if not (r.get("started_at") and r.get("finished_at")):
        return None
    start, end = (datetime.fromisoformat(r[k]) for k in ("started_at", "finished_at"))
    return (end - start).total_seconds() / 3600


def summarise(name: str, seconds_spent: float) -> dict:
    folder = bench.JOBS / name
    trials = ablation.read_trials(folder)
    row = ablation.summarise(trials)
    hours = seconds_spent / 3600 if seconds_spent else job_hours(folder)
    row["gpu_hours"] = hours
    row["gpu_cost_usd"] = hours * GPU_PRICE if hours else None
    row["gpu_cost_per_solved_usd"] = (
        row["gpu_cost_usd"] / row["solved"] if row["gpu_cost_usd"] and row["solved"] else None
    )
    row["solved_tasks"] = sorted(t["task"] for t in trials if t["solved"])
    return row


def gap_to_api(local: dict, step2_file: Path) -> dict:
    """The Tier 0 numbers next to these, if step 2 has a result file."""
    if not step2_file.exists():
        return {"api_run": "no results/step2_baseline.json yet: run Tier 0 step 2 first"}
    api = json.loads(step2_file.read_text())["result"]
    out = {"api_model": api.get("model"), "api_loop_pass_rate": api["loop"]["pass_rate"]}
    out["gap_points_loop"] = 100 * (api["loop"]["pass_rate"] - local["loop"]["pass_rate"])
    if "mini" in local and "mini_swe_agent" in api:
        out["api_mini_pass_rate"] = api["mini_swe_agent"]["pass_rate"]
        out["gap_points_mini"] = 100 * (
            api["mini_swe_agent"]["pass_rate"] - local["mini"]["pass_rate"]
        )
    return out


def tasks20() -> list[str]:
    """Step 2's 20 tasks: its task file if it is there, or the same seeded draw."""
    dataset = bench.download_dataset()
    if bench.SUBSET_FILE.exists():
        return json.loads(bench.SUBSET_FILE.read_text())["tasks"]
    return bench.pick_subset(dataset)


def smoke() -> None:
    """The client against a scripted server on this machine, and the two Harbor commands."""
    from .fakeserver import FakeServer
    from .loop import OpenAIModel

    with FakeServer(lambda messages: "hello from the scripted server") as fake:
        model = OpenAIModel(serve.SERVED_NAME, base_url=fake.url, api_key=fake.api_key)
        reply = model.complete([{"role": "user", "content": "hi"}])
    print(f"scripted server replied: {reply.text!r}")
    tasks = ["task-a", "task-b"]
    print("loop job:", " ".join(loop_command(tasks)))
    print("mini job:", " ".join(mini_command(tasks)))
    print("the loop's OPENAI_BASE_URL on the GPU machine:", serve.LOCAL_URL)


def serve_and_run(tasks: list[str], spent: dict, loop_only: bool) -> None:
    """Start vLLM, then run (or resume) the loop's job and mini-SWE-agent's job against it."""
    with serve.Server(bench.OUTPUTS / "vllm-step6.log", host="0.0.0.0") as server:
        env = client_env(serve.LOCAL_URL, server.api_key)
        spent["loop"] = spent.get("loop", 0.0) + run_or_resume(
            loop_command(tasks), JOBS["loop"], env, spent
        )
        STATE.write_text(json.dumps(spent))
        if not loop_only:
            bridge = f"http://{docker_bridge_address()}:{serve.PORT}/v1"
            env = client_env(bridge, server.api_key)
            spent["mini"] = spent.get("mini", 0.0) + run_or_resume(
                mini_command(tasks), JOBS["mini"], env, spent
            )
            STATE.write_text(json.dumps(spent))


def main() -> None:
    if "--smoke" in sys.argv:
        smoke()
        return
    loop_only = "--loop-only" in sys.argv
    tasks = tasks20()
    spent = json.loads(STATE.read_text()) if STATE.exists() else {}
    wanted = [JOBS["loop"]] + ([] if loop_only else [JOBS["mini"]])
    if all(plan_job(name, spent, move=False) == "skip" for name in wanted):
        print("the jobs finished earlier: not starting vLLM, only summarising")
    else:
        serve_and_run(tasks, spent, loop_only)
    spent.setdefault("loop", 0.0)
    spent.setdefault("mini", 0.0)
    local = {"loop": summarise(JOBS["loop"], spent["loop"])}
    if not loop_only:
        local["mini"] = summarise(JOBS["mini"], spent["mini"])
    result = {
        "server": serve.server_info(),
        "tasks": tasks,
        "concurrent_trials": CONCURRENT,
        "mini_swe_agent_context_window": CONTEXT_WINDOW,
        "loop_trials_rerun_after_timeout_fix": spent.get(f"{JOBS['loop']}-retried", 0),
        "gpu_hours_of_failed_runs": {
            agent: spent[f"{agent}-failed-run-s"] / 3600
            for agent in JOBS
            if f"{agent}-failed-run-s" in spent
        },
        "trial_exceptions": {
            agent: [e["type"] for e in trial_errors(bench.JOBS / JOBS[agent]) if e["type"]]
            for agent in local
        },
        "loop_base_url": serve.LOCAL_URL,
        "gpu_machine": GPU_MACHINE,
        "gpu_usd_per_hour_assumed": GPU_PRICE,
        "gpu_hours_note": "wall-clock of each job on the GPU machine, all trials sharing one GPU",
        **local,
        "compared_with_tier0": gap_to_api(local, OUT / "step2_baseline.json"),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "tasks"}, indent=1))
    print(f"wrote {write_result(OUT / 'step6_own_model.json', result)}")


if __name__ == "__main__":
    main()
