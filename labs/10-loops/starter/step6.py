# Same as solution/step6.py: nothing to write in this file.
"""Step 6: the Tier 0 baseline again, on an open model served by vLLM on the rented GPU.

Run with ./run.sh step6              on the GPU machine (after ./run.sh setup)
         ./run.sh step6 --loop-only  skip the mini-SWE-agent job (saves about an hour of GPU)
         ./run.sh step6 --smoke      on a laptop: a scripted server instead of vLLM, no Harbor

Status: not run yet. It serves Qwen3-Coder-30B-A3B-Instruct (FP8) with vLLM, then runs the same
Harbor jobs as step 2 on the same 20 Terminal-Bench 2 tasks: this loop with the `baseline`
variant, and mini-SWE-agent. The only differences from step 2 are the model, the job names and
how many trials run at once (8 instead of 4, to save GPU time). The loop's base URL is
http://localhost:8000/v1, as the brief's check asks. mini-SWE-agent runs inside each task's
container, where localhost is the container itself, so it reaches the same server at the Docker
bridge's address instead. If results/step2_baseline.json exists (Tier 0's API run), the result
records the gap in points between the API model and the open model.

A spot VM can be taken back mid-job: a rerun resumes an unfinished job with `harbor jobs
resume` and skips a finished one.
"""

from __future__ import annotations

import json
import os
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
JOBS = {"loop": "tier1-loop-baseline", "mini": "tier1-mini-swe-agent"}
STATE = bench.OUTPUTS / "tier1-step6-state.json"
GPU_PRICE = float(os.environ.get("FLAB_GPU_USD_PER_HOUR", "6.59"))  # a3-highgpu-1g, spot
GPU_MACHINE = os.environ.get("FLAB_GPU_MACHINE", "a3-highgpu-1g (1 x H100 80 GB), spot")


def loop_command(tasks: list[str]) -> list[str]:
    return bench.job_command(
        bench.LOOP_AGENT, tasks, MODEL, JOBS["loop"], "baseline", concurrent=CONCURRENT
    )


def mini_command(tasks: list[str]) -> list[str]:
    return bench.job_command(bench.MINI, tasks, MODEL, JOBS["mini"], concurrent=CONCURRENT)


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


def run_or_resume(cmd: list[str], name: str, env: dict[str, str]) -> float:
    """Run a Harbor job, resume it if a spot preemption cut it short, or skip it if it is done.
    Returns the seconds this call spent."""
    folder = bench.JOBS / name
    state = job_state(folder)
    if state == "done":
        print(f"{name}: finished earlier, not running again")
        return 0.0
    if state == "started":
        print(f"{name}: resuming the unfinished job")
        cmd = ["harbor", "jobs", "resume", "-p", str(folder)]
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
            loop_command(tasks), JOBS["loop"], env
        )
        STATE.write_text(json.dumps(spent))
        if not loop_only:
            bridge = f"http://{docker_bridge_address()}:{serve.PORT}/v1"
            env = client_env(bridge, server.api_key)
            spent["mini"] = spent.get("mini", 0.0) + run_or_resume(
                mini_command(tasks), JOBS["mini"], env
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
    if all(job_state(bench.JOBS / name) == "done" for name in wanted):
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
