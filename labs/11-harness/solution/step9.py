"""Step 9: swap the model. The tuned harness on lab 10's open model, one feature off at a time.

Run with ./run.sh step9                  on the GPU machine: serves the model with vLLM, runs the
                                         Harbor jobs, writes results/step9_model_swap.json
         ./run.sh step9 --harness v03    which harness to swap onto the open model (default: the
                                         best searched version on dev, from step 7's result file)
         ./run.sh step9 --smoke          on a laptop or in CI: a scripted server instead of vLLM,
                                         the loop on a local folder instead of Harbor

Status: ran on 1 January 2027 on one spot H100 80 GB (Linux, Docker), jobs from commit 6468c8a and
the analysis rewritten at c4ea668 (results/step9_model_swap.json; machine and cost in
results/gpu_runs.json). With v06 the open model solved 2 to 6 of 30 dev tasks; no feature's effect,
and not the whole harness's, was larger than the open model's noise band.

The model is lab 10's Tier 1 model, Qwen3-Coder-30B-A3B-Instruct in FP8, served by vLLM 0.36.0
with lab 10's settings (serve.py, tier1/). Harbor runs on the GPU machine too: the loop runs in
Harbor's own process on the host and reaches vLLM at http://localhost:8000/v1, and each task's
container runs natively on the machine's x86 CPUs. (Running Harbor on a Mac over an ssh tunnel
would work with the same code, but the x86 task images run under Rosetta there, Docker on my Mac
has 8 GB, so only about 4 tasks fit at once, and the rented GPU would sit idle while the laptop
catches up.)

The jobs, all on the 30 dev tasks, with the same budgets as the API runs (60 steps, 400,000
tokens a task):

    full            the harness as tuned with the API model, REPEATS times (the open model's
                    own noise band: the larger of the spread and the 95% half-width, as step 2)
    no_<feature>    the harness with one feature taken out, once each
    bare            the plain loop with a stable prompt and nothing else

A job whose settings equal another's is dropped (with a one-feature harness, no_<feature> is
bare). A feature's effect on the open model is the mean of the full runs minus no_<feature>, in
points; full minus bare is the value of the whole harness. `verdict` keeps a feature only if
taking it out costs the open model more than its band (at least one task). The feature's effect
with the API model is reported next to it, from step 7's single-part tests of the same harness
where they exist and from step 4's ladder otherwise; with the API runs' 17.2-point band none of
those effects is measurable, so it cannot change a verdict.

If vLLM dies, the jobs after it would fail every trial with a connection error and look like
zeros. So before each job the server is checked (process alive, /models answers) and restarted if
needed; after each job, trials that ended with a server error (APIConnectionError,
APITimeoutError, InternalServerError) are run again with `harbor jobs resume -f ...` after a
restart, at most MAX_RETRIES times; and a finished job in which every trial failed counts as not
done, as in lab 10's step 6. Each job's exception counts go into the result file. A job that
still has server errors after the retries, or whose trials all failed, is listed in
`incomplete_jobs`, and every verdict that depends on it is `unknown`, not a zero.

GPU time is each server start plus each job's time from Harbor's own trial result files (the
union of the trials' started_at to finished_at, so a resumed job does not count the gap), summed
over the jobs of this harness's plan, times FLAB_GPU_USD_PER_HOUR (default
$6.59, one spot H100 in gpu/README.md). It leaves out setup and idle time, so the real bill comes
from the machine's run time (results/gpu_runs.json). The model costs no tokens, so the harness's
prices are 0.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from flab import results_dir, write_result

from . import bench, meta, serve, stats
from .harbor_agent import ALLOWED_SETTINGS, VARIANTS, build
from .metrics import read_job, summarise

OUT = results_dir(__package__)
INPUTS = bench.LAB / "results"  # the committed results of steps 4 and 7, which step 9 reads
MODEL = f"openai/{serve.SERVED_NAME}"  # Harbor's provider/model form: an OpenAI-compatible API
CONCURRENT = 8  # lab 10's step 6 ran 8 trials at once on the same GPU
REPEATS = 3
MAX_RETRIES = 2  # rounds of rerunning the trials that hit a server error, per job
SERVER_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError")
EPS = 1e-9  # points; differences this small are rounding, not a task
HARNESSES = bench.OUTPUTS / "step9"
STATE = HARNESSES / "state.json"
GPU_PRICE = float(os.environ.get("FLAB_GPU_USD_PER_HOUR", "6.59"))
GPU_MACHINE = os.environ.get("FLAB_GPU_MACHINE", "a3-highgpu-1g (1 x H100 80 GB), spot")

# Each feature a tuned harness can have: the settings key that turns it on, and what it is.
FEATURES = {
    "offload": ("offload_over_chars", "long tool output written to a file"),
    "output_limit": ("output_limit", "a tool result cut to fewer characters than 8,000"),
    "compaction": ("compaction_at", "compaction when the history passes a share of the window"),
    "phase_compaction": ("compact_at_phase", "compaction at phase boundaries"),
    "todo": ("recite_todo", "a to-do list recited at the end"),
    "explore": ("explore_tool", "a read-only explore sub-agent"),
    "fixit_hints": ("fixit_hints", "hints added to failed commands"),
}
# The step 4 rung that added each feature alone, so its gain there is its effect with the API model.
LADDER_RUNG = {
    "offload": "b_offload",
    "todo": "c_todo",
    "phase_compaction": "d_phase_compaction",
    "explore": "e_explore",
}


def search_result() -> dict:
    return json.loads((INPUTS / "step7_search.json").read_text())["result"]


def resolve(name: str) -> str:
    """`best` is the best searched version on dev, as step 7's result file names it."""
    return search_result()["best_on_dev"] if name == "best" else name


def harness_source(name: str) -> tuple[dict, str | None]:
    """The settings and hooks.py of a harness: a ladder rung, or a search version read from the
    committed results/step7_search.json (search/ is not committed, so the GPU machine has only
    that file)."""
    name = resolve(name)
    if name in VARIANTS:
        return dict(VARIANTS[name]), None
    for v in search_result()["versions"]:
        if v["version"] == name:
            return dict(v["settings"]), v.get("hooks_py")
    raise SystemExit(f"{name} is neither a rung of step 4 nor a version in step7_search.json")


def load_hooks_text(hooks_py: str | None) -> dict[str, str]:
    """Each hook a hooks.py defines, with its source (a function) or its value (a string)."""
    if not hooks_py:
        return {}
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "hooks.py").write_text(hooks_py)
        hooks = vars(meta.load_hooks(Path(d)))
        return {
            n: inspect.getsource(h) if callable(h) else repr(h) for n, h in sorted(hooks.items())
        }


def hook_names(hooks_py: str | None) -> list[str]:
    """The hooks a hooks.py defines, found by loading it."""
    return list(load_hooks_text(hooks_py))


def check_covered(settings: dict) -> None:
    """Every setting the harness turns on must be a feature step 9 knows how to take out."""
    known = {key for key, _ in FEATURES.values()}
    left = sorted(k for k, v in settings.items() if v and k in ALLOWED_SETTINGS and k not in known)
    if left:
        raise SystemExit(f"step 9 has no ablation for the setting(s) {left}; add them to FEATURES")


def ablations(settings: dict, hooks: list[str]) -> dict[str, dict]:
    """The settings of every job: `full`, one `no_<feature>` for each feature the harness has
    (a setting from FEATURES, or a hook, named `hook_<name>`), and `bare` (no feature at all).
    A hook is taken out by naming it in `drop_hooks`. A job whose settings equal an earlier one's
    is left out (with a single feature, `bare` is the same as its `no_` job)."""
    # BEGIN SOLUTION
    out = {"full": dict(settings)}
    for feature, (key, _) in FEATURES.items():
        if settings.get(key):
            out[f"no_{feature}"] = {k: v for k, v in settings.items() if k != key}
    for hook in hooks:
        out[f"no_hook_{hook}"] = {**settings, "drop_hooks": [hook]}
    out["bare"] = {"drop_hooks": list(hooks)} if hooks else {}
    unique: dict[str, dict] = {}
    for name, s in out.items():
        if s not in unique.values():
            unique[name] = s
    return unique
    # END SOLUTION


def verdict(
    effect_open: float, band_open: float, effect_api: float | None, band_api: float
) -> tuple[str, str]:
    """Keep or delete a feature after the swap, and why.

    `effect_open` is the open model's pass rate with the feature minus without it, in points;
    `effect_api` the same for the API model where it was measured (None if not). A feature stays
    only if taking it out costs the open model more than its noise band; a difference equal to
    the band is not beyond it (EPS absorbs rounding, as 100 * (20/30 - 19/30) is not exactly
    100/30). The API effect only goes into the reason."""
    # BEGIN SOLUTION
    if effect_api is None:
        api = "its effect with the API model was not measured"
    elif abs(effect_api) <= band_api:
        api = f"its effect with the API model was inside the {band_api:.1f}-point band"
        api += " (not measurable)"
    else:
        api = f"its effect with the API model, {effect_api:+.1f} points, was outside that band"
    if effect_open > band_open + EPS:
        return "keep", f"helps the open model by more than its noise band; {api}"
    if effect_open < -band_open - EPS:
        return "delete", f"hurts the open model by more than its noise band; {api}"
    return "delete", f"no effect larger than the noise band on the open model; {api}"
    # END SOLUTION


def band_points(rates: list[float], tasks: int = 30) -> float:
    """Step 2's rule, the larger of the spread and the 95% half-width, in points, and never less
    than one task (three identical runs would otherwise give a band of 0)."""
    if len(rates) < 2:
        raise ValueError("the open model's band needs at least two runs of the full harness")
    band = 100 * max(max(rates) - min(rates), stats.noise_band(rates)["half_width"])
    return max(band, 100 / tasks)


def code_of(hooks_py: str | None) -> str:
    """A hooks.py without its docstring and blank lines, to tell whether two versions run the
    same code."""
    if not hooks_py:
        return ""
    body = hooks_py.split('"""', 2)[2] if hooks_py.lstrip().startswith('"""') else hooks_py
    return "\n".join(line for line in body.splitlines() if line.strip())


def api_effects(harness: str) -> tuple[dict[str, float], float, dict[str, str]]:
    """Each feature's effect with the API model, the API runs' noise band, and where each effect
    comes from.

    Where step 7 ran the harness with exactly one feature taken out, the effect is the harness's
    dev rate (the mean of its runs with the same settings and code) minus that version's. A
    setting counts as taken out alone if the rest of the settings and the hooks' code are the
    same; a hook, if the settings and the source of every remaining hook are the same. Otherwise
    the effect is the feature's gain on step 4's ladder, where it was added alone to a different
    harness."""
    ladder = json.loads((INPUTS / "step4_ladder.json").read_text())["result"]
    effects = {f: ladder["ladder"][r]["gain_points"] for f, r in LADDER_RUNG.items()}
    source = {f: f"step 4's ladder ({r})" for f, r in LADDER_RUNG.items()}
    versions = {v["version"]: v for v in search_result()["versions"] if v["score"]}
    me = versions.get(harness)
    if me is None:
        return effects, ladder["noise_band_points"], source
    mine = load_hooks_text(me["hooks_py"])
    same = [
        v
        for v in versions.values()
        if v["settings"] == me["settings"] and code_of(v["hooks_py"]) == code_of(me["hooks_py"])
    ]
    rate = sum(v["score"]["pass_rate"] for v in same) / len(same)
    runs = " and ".join(v["version"] for v in same)
    for v in versions.values():
        feature = None
        if code_of(v["hooks_py"]) == code_of(me["hooks_py"]):
            for f, (key, _) in FEATURES.items():
                if me["settings"].get(key) and v["settings"] == {
                    k: x for k, x in me["settings"].items() if k != key
                }:
                    feature = f
        elif v["settings"] == me["settings"]:
            theirs = load_hooks_text(v["hooks_py"])
            missing = set(mine) - set(theirs)
            kept_same = all(theirs.get(n) == mine[n] for n in set(mine) - missing)
            if len(missing) == 1 and set(theirs) < set(mine) and kept_same:
                feature = f"hook_{missing.pop()}"
        if feature:
            effects[feature] = 100 * (rate - v["score"]["pass_rate"])
            source[feature] = f"step 7: {runs} against {v['version']}"
    return effects, ladder["noise_band_points"], source


def malformed_calls(job: Path) -> int:
    """Tool calls whose arguments the loop could not parse (it runs them as an empty command):
    the loop's JSON fallback exists for open models."""
    n = 0
    for log in job.glob("*/agent/trajectory.jsonl"):
        for line in log.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:  # empty, or cut short when a trial was killed
                continue
            n += e.get("event") == "tool_result" and not (e.get("command") or "").strip()
    return n


HARNESS_TIMEOUT = "timed out after "  # how the shell reports its own 120-second cut (loop.py)
REQUIREMENT_CHECK = "check your work once more"  # in v05's and v06's CHECK text (search/ hooks)


def trace_summary(job: Path) -> dict:
    """What the agent's logs of a job show: why each run stopped, commands the harness cut off
    at its 120-second limit, finishes the hooks sent back, compactions, and trials whose
    container stopped. Read from each trial's trajectory.jsonl and result.json; lines cut short
    are skipped.

    A time-out is a result whose output starts with the shell's own "timed out after " message;
    an exit code of 124 from the agent's own `timeout` command does not count. A sent-back finish
    counts as a requirement check if its text has v05's and v06's CHECK wording ("check your
    work once more") and as a finish check otherwise; for a harness with other hooks the split
    means nothing. `commands_after_requirement_check` adds up, over the trials, the agent's
    commands from its first requirement check to the next sent-back finish or the end of the run.
    A trial with neither a stop reason nor an exception is "unknown"."""
    out = {
        "stop_reasons": dict(
            Counter(
                r["stop_reason"] or (f"harbor: {r['exception']}" if r["exception"] else "unknown")
                for r in meta.trial_rows(job)
            )
        ),
        "commands_timed_out": 0,
        "requirement_checks": 0,
        "finish_checks": 0,
        "commands_after_requirement_check": 0,
        "compactions": 0,
        "trials_with_container_stopped": 0,
    }
    for log in job.glob("*/agent/trajectory.jsonl"):
        stopped, after_check = False, None  # None: no check yet; True: counting; False: done
        for line in log.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = e.get("event")
            if kind == "tool_result" and e.get("who") != "explore":
                output = e.get("output") or ""
                out["commands_timed_out"] += e.get("exit_code") == 124 and output.startswith(
                    HARNESS_TIMEOUT
                )
                stopped = stopped or 'service "main" is not running' in output
                out["commands_after_requirement_check"] += after_check is True
            elif kind == "finish_refused":
                check = REQUIREMENT_CHECK in (e.get("reason") or "")
                out["requirement_checks" if check else "finish_checks"] += 1
                after_check = check and after_check is None
            elif kind == "compacted":
                out["compactions"] += 1
        out["trials_with_container_stopped"] += stopped
    return out


def analyse(harness: str, jobs: dict[str, list[dict]], incomplete=()) -> dict:
    """The rows of the table and a verdict for each feature. `jobs` maps each ablation to the
    summaries of its runs (several for `full`). `incomplete` names the ablations with a job whose
    trials still show server errors, or all failed: their zeros are not the model's, so a
    feature that depends on one gets the verdict `unknown` (every feature, if `full` is one)."""
    full = [r["pass_rate"] for r in jobs["full"]]
    band_open = band_points(full, jobs["full"][0].get("tasks", 30))
    full_rate = sum(full) / len(full)
    effects_api, band_api, sources = api_effects(harness)
    features = []
    removals = [n for n in jobs if n.startswith("no_")]
    for name in removals:
        runs = jobs[name]
        feature = name[3:]
        effect = 100 * (full_rate - runs[0]["pass_rate"])
        api = effects_api.get(feature)
        keep, why = verdict(effect, band_open, api, band_api)
        if "full" in incomplete or name in incomplete:
            keep, why = "unknown", "a job it depends on still has server errors or failed entirely"
        features.append(
            {
                "feature": feature,
                "what": FEATURES.get(feature, ("", f"the {feature[5:]} hook"))[1],
                "pass_rate_without": runs[0]["pass_rate"],
                "effect_open_points": effect,
                "effect_api_points": api,
                "effect_api_from": sources.get(feature),
                "tokens_per_task_saved_by_removing": (
                    sum(r["input_tokens_per_task"] for r in jobs["full"]) / len(jobs["full"])
                    - runs[0]["input_tokens_per_task"]
                ),
                "verdict": keep,
                "why": why,
            }
        )
    # the job with no feature at all: `bare`, or the one `no_` job of a one-feature harness
    bare_name = "bare" if "bare" in jobs else (removals[0] if len(removals) == 1 else None)
    whole = None
    if bare_name and not ({"full", bare_name} & set(incomplete)):
        whole = 100 * (full_rate - jobs[bare_name][0]["pass_rate"])
    return {
        "harness": harness,
        "full_pass_rate_mean": full_rate,
        "whole_harness_points": whole,  # None: unknown (no bare job, or an incomplete one)
        "noise_band_open_points": band_open,
        "noise_band_api_points": band_api,
        "features": features,
        "delete": [f["feature"] for f in features if f["verdict"] == "delete"],
    }


def write_harness(folder: Path, settings: dict, hooks_py: str | None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "harness.json").write_text(json.dumps({"settings": settings}, indent=1))
    if hooks_py:
        (folder / "hooks.py").write_text(hooks_py)
    return folder / "harness.json"


def job_names(harness: str, names: list[str], repeats: int) -> list[tuple[str, str]]:
    """(ablation, job name) for every job, the full harness `repeats` times."""
    out = [("full", f"step9-{harness}-full-{i}") for i in range(1, repeats + 1)]
    return out + [(n, f"step9-{harness}-{n}") for n in names if n != "full"]


def client_env(base_url: str, api_key: str) -> dict[str, str]:
    """The open model costs GPU time, not tokens, so the harness's prices are 0."""
    return {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": api_key,
        "FLAB_PRICE_IN": "0",
        "FLAB_PRICE_OUT": "0",
        "PYTHONPATH": str(bench.LAB),
    }


def job_state(folder: Path) -> str:
    """'done' (Harbor wrote a finish time), 'started' (a config.json but no finish) or 'new'."""
    result = folder / "result.json"
    if result.exists() and json.loads(result.read_text()).get("finished_at"):
        return "done"
    return "started" if (folder / "config.json").exists() else "new"


def exceptions(folder: Path) -> dict[str, int]:
    """How many trials of a job ended with each exception type."""
    return dict(Counter(r["exception"] for r in meta.trial_rows(folder) if r["exception"]))


def server_errors(folder: Path) -> int:
    """Trials that ended because the model server failed, not because of the task."""
    return sum(n for kind, n in exceptions(folder).items() if kind in SERVER_ERRORS)


def all_failed(folder: Path) -> bool:
    rows = meta.trial_rows(folder)
    return bool(rows) and all(r["exception"] for r in rows)


def plan_job(job: str, move: bool = True) -> str:
    """'skip', 'resume' or 'run'. A finished job in which every trial failed is not done: with
    `move` it goes to outputs/jobs/failed/ and runs afresh."""
    folder = bench.JOBS / job
    state = job_state(folder)
    if state == "done" and all_failed(folder):
        if move:
            target = bench.JOBS / "failed" / f"{job}-{time.strftime('%Y%m%d-%H%M%S')}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), target)
            print(f"{job}: every trial failed; moved to {target} and starting again")
        return "run"
    return {"done": "skip", "started": "resume", "new": "run"}[state]


def retry_command(job: str) -> list[str]:
    cmd = ["harbor", "jobs", "resume", "-p", str(bench.JOBS / job)]
    for kind in SERVER_ERRORS:
        cmd += ["-f", kind]
    return cmd


def run_or_resume(job: str, tasks: list[str], settings_file: Path, env: dict) -> str:
    """Run a Harbor job, resume it if a spot preemption cut it short, or skip it if finished.
    Returns what it did."""
    action = plan_job(job)
    if action == "skip":
        print(f"{job}: finished earlier, not running again")
        return action
    if action == "resume":
        print(f"{job}: resuming the unfinished job")
        cmd = ["harbor", "jobs", "resume", "-p", str(bench.JOBS / job)]
    else:
        cmd = bench.job_command(
            bench.LOOP_AGENT,
            tasks,
            MODEL,
            job,
            concurrent=CONCURRENT,
            settings_file=str(settings_file),
        )
    subprocess.run(cmd, check=True, env={**os.environ, **env})
    return action


def job_hours(folder: Path) -> float | None:
    """A job's time by Harbor's own record: the union of its trials' started_at to finished_at
    intervals, overlaps merged. Not the job's own started_at to finished_at, because Harbor keeps
    the first started_at when a job is resumed, which would count a preemption's downtime and the
    time between a run and its retry."""
    spans = []
    for path in folder.glob("*/result.json"):
        try:
            r = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if r.get("started_at") and r.get("finished_at"):
            start, end = (
                datetime.fromisoformat(r[k].rstrip("Z")) for k in ("started_at", "finished_at")
            )
            spans.append((start, end))
    if not spans:
        return None
    total, cur_start, cur_end = 0.0, None, None
    for start, end in sorted(spans):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += (cur_end - cur_start).total_seconds()
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    total += (cur_end - cur_start).total_seconds()
    return total / 3600


def read_state() -> dict:
    """Everything in state.json, or {} if it is missing, unreadable or cut short."""
    try:
        return json.loads(STATE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def load_state(harness: str) -> dict:
    """Step 9's state for one harness: each server start's seconds and each job's retries."""
    mine = read_state().get(harness, {})
    mine.setdefault("server_starts_s", [])
    mine.setdefault("retries", {})
    return mine


def save_state(harness: str, mine: dict) -> None:
    everything = read_state()
    everything[harness] = mine
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")  # write, then rename, so a kill never leaves half a file
    tmp.write_text(json.dumps(everything, indent=1))
    os.replace(tmp, STATE)


def run_plan(harness, plan, files, tasks, state, start_server=None) -> None:
    """Run every job of the plan against one server, restarting it when it has died, and rerun
    the trials that hit a server error. `start_server()` returns an entered server (the real one
    starts vLLM); it is called only when some job needs running, so a finished plan never starts
    vLLM."""
    start_server = start_server or (
        lambda: serve.Server(bench.OUTPUTS / "vllm-step9.log").__enter__()
    )
    server = None

    def ensure():
        nonlocal server
        if server is not None and server.alive():
            return server
        if server is not None:
            print("the model server is not answering; restarting it")
            server.__exit__(None, None, None)
        t0 = time.time()
        server = start_server()
        state["server_starts_s"].append(time.time() - t0)
        save_state(harness, state)  # right after the server is up
        return server

    try:
        for ablation, job in plan:
            folder = bench.JOBS / job
            tries = state["retries"].get(job, 0)
            if plan_job(job, move=False) == "skip" and not (
                server_errors(folder) and tries < MAX_RETRIES
            ):
                print(f"{job}: finished earlier, not running again")
                continue
            s = ensure()
            run_or_resume(job, tasks, files[ablation], client_env(s.url, s.api_key))
            while server_errors(folder) and tries < MAX_RETRIES:
                tries += 1
                print(f"{job}: {server_errors(folder)} trial(s) hit a server error; retry {tries}")
                if server is not None:
                    server.__exit__(None, None, None)
                    server = None
                s = ensure()
                subprocess.run(
                    retry_command(job),
                    check=True,
                    env={**os.environ, **client_env(s.url, s.api_key)},
                )
            state["retries"][job] = tries
            save_state(harness, state)
    finally:
        if server is not None:
            server.__exit__(None, None, None)


def smoke() -> None:
    """Every ablation of the chosen harness runs the real loop and client against a scripted
    server, on a local folder instead of a Harbor container; then the Harbor command lines the
    GPU run would use are printed. Nothing is written to results/."""
    from .fakeserver import FakeServer
    from .loop import Agent, LocalShell

    harness = resolve(arg("--harness", "best"))
    settings, hooks_py = harness_source(harness)
    check_covered(settings)
    names = ablations(settings, hook_names(hooks_py))

    def policy(messages):  # one command, then a final answer
        done = any(m["role"] == "tool" for m in messages)
        return "The file is written and checked." if done else ["echo hello > out.txt"]

    with FakeServer(policy) as fake, tempfile.TemporaryDirectory() as d:
        os.environ.update(client_env(fake.url, fake.api_key))
        for name, s in names.items():
            settings_file = write_harness(Path(d) / name, s, hooks_py)
            model, cfg = build(s, settings_file.parent, serve.SERVED_NAME)
            work = Path(d) / name / "work"
            work.mkdir()
            result = Agent(model, LocalShell(work), cfg).run("Write hello to out.txt.")
            ok = result.finished and (work / "out.txt").read_text().strip() == "hello"
            hooks = sorted(vars(cfg.hooks)) if cfg.hooks else []
            print(f"{name:24} finished={result.finished} file written={ok} hooks={hooks}")
            if not ok:
                raise SystemExit(f"smoke run failed for {name}")
        print(f"scripted server answered {fake.calls} requests")
    for ablation, job in job_names(harness, list(names), REPEATS):
        print(job, "->", ablation)
    cmd = bench.job_command(
        bench.LOOP_AGENT, ["TASK"], MODEL, "JOB", concurrent=CONCURRENT, settings_file="HARNESS"
    )
    print("each job runs:", " ".join(cmd))


def arg(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def main() -> None:
    if "--smoke" in sys.argv:
        smoke()
        return
    harness = resolve(arg("--harness", "best"))
    repeats = int(arg("--repeats", str(REPEATS)))
    if repeats < 2:
        raise SystemExit("--repeats must be at least 2: the open model's band needs two runs")
    settings, hooks_py = harness_source(harness)
    check_covered(settings)
    names = ablations(settings, hook_names(hooks_py))
    files = {n: write_harness(HARNESSES / harness / n, s, hooks_py) for n, s in names.items()}
    dev = json.loads(bench.SPLIT_FILE.read_text())["dev"]
    bench.download_dataset()
    plan = job_names(harness, list(names), repeats)
    state = load_state(harness)
    run_plan(harness, plan, files, dev, state)
    jobs: dict[str, list[dict]] = {}
    for ablation, job in plan:
        folder = bench.JOBS / job
        row = summarise(read_job(folder))
        row["job"] = job
        row["exceptions"] = exceptions(folder)
        row["server_error_retries"] = state["retries"].get(job, 0)
        row["malformed_tool_calls"] = malformed_calls(folder)
        row["trace_summary"] = trace_summary(folder)
        row["gpu_hours"] = job_hours(folder)
        row["solved_tasks"] = sorted(r["task"] for r in meta.trial_rows(folder) if r["solved"])
        jobs.setdefault(ablation, []).append(row)
    incomplete_jobs = [
        job
        for _, job in plan
        if server_errors(bench.JOBS / job) > 0 or all_failed(bench.JOBS / job)
    ]
    incomplete = {a for a, job in plan if job in incomplete_jobs}
    if incomplete_jobs:
        print(
            f"incomplete jobs (server errors left after the retries, or every trial failed): "
            f"{incomplete_jobs}. Their features' verdicts are 'unknown'. Check the server log "
            f"(outputs/vllm-step9.log), then run ./run.sh step9 again: it retries server errors "
            f"up to {MAX_RETRIES} rounds a job and reruns a job whose trials all failed; to retry "
            f"a job past that, delete its entry under 'retries' in {STATE}."
        )
    hours = sum(state["server_starts_s"]) / 3600 + sum(
        r["gpu_hours"] or 0.0 for runs in jobs.values() for r in runs
    )
    result = {
        "server": serve.server_info(),
        "harness": harness,
        "settings": names,
        "hooks_py": hooks_py,
        "tasks": dev,
        "concurrent_trials": CONCURRENT,
        "jobs": jobs,
        "incomplete_jobs": incomplete_jobs,
        "analysis": analyse(harness, jobs, incomplete),
        "gpu_machine": GPU_MACHINE,
        "server_starts_s": state["server_starts_s"],
        "gpu_hours": hours,
        "gpu_usd_per_hour_assumed": GPU_PRICE,
        "gpu_cost_usd": hours * GPU_PRICE,
        "gpu_hours_note": "each vLLM start (the first one includes the 31 GB model download if "
        "the weights were not already on the machine) plus each job's time, the union of its "
        "trials' started_at to finished_at in Harbor's result files, for the jobs of this plan "
        "only; setup and idle time are not included, so "
        "the machine's bill is in results/gpu_runs.json",
    }
    print(json.dumps(result["analysis"], indent=1))
    print(f"wrote {write_result(OUT / 'step9_model_swap.json', result)}")


if __name__ == "__main__":
    main()
