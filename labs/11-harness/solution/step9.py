"""Step 9: swap the model. The tuned harness on lab 10's open model, one feature off at a time.

Run with ./run.sh step9                  on the GPU machine: serves the model with vLLM, runs the
                                         Harbor jobs, writes results/step9_model_swap.json
         ./run.sh step9 --harness v03    which harness to swap onto the open model (default: the
                                         best searched version on dev, from step 7's result file)
         ./run.sh step9 --smoke          on a laptop or in CI: a scripted server instead of vLLM,
                                         the loop on a local folder instead of Harbor

Status: not run yet. Needs one H100 80 GB (Linux, Docker), as lab 10's Tier 1 did.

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

A feature's effect on the open model is full minus no_<feature>, in points. It is compared with
the open model's band, and with the same feature's effect with the API model where step 4's
ladder measured it alone. `verdict` turns the two into keep or delete. A feature that helps only
the open model is logic that props up the weaker model; one that helped only the API model no
longer earns its place after the swap.

The GPU time is each job's wall clock plus the server's start, times FLAB_GPU_USD_PER_HOUR
(default $6.59, one spot H100 in gpu/README.md); the model costs no tokens, so the harness's
prices are 0.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from flab import results_dir, write_result

from . import bench, meta, serve, stats
from .harbor_agent import VARIANTS, build
from .metrics import read_job, summarise

OUT = results_dir(__package__)
MODEL = f"openai/{serve.SERVED_NAME}"  # Harbor's provider/model form: an OpenAI-compatible API
CONCURRENT = 8  # lab 10's step 6 ran 8 trials at once on the same GPU
REPEATS = 3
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


def search_versions() -> list[dict]:
    return json.loads((OUT / "step7_search.json").read_text())["result"]["versions"]


def resolve(name: str) -> str:
    """`best` is the best searched version on dev, as step 7's result file names it."""
    if name != "best":
        return name
    return json.loads((OUT / "step7_search.json").read_text())["result"]["best_on_dev"]


def harness_source(name: str) -> tuple[dict, str | None]:
    """The settings and hooks.py of a harness: a ladder rung, or a search version read from the
    committed results/step7_search.json (search/ is not committed, so the GPU machine has only
    that file)."""
    name = resolve(name)
    if name in VARIANTS:
        return dict(VARIANTS[name]), None
    for v in search_versions():
        if v["version"] == name:
            return dict(v["settings"]), v.get("hooks_py")
    raise SystemExit(f"{name} is neither a rung of step 4 nor a version in step7_search.json")


def hook_names(hooks_py: str | None) -> list[str]:
    """The hooks a hooks.py defines, found by loading it."""
    if not hooks_py:
        return []
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "hooks.py").write_text(hooks_py)
        return sorted(vars(meta.load_hooks(Path(d))))


def ablations(settings: dict, hooks: list[str]) -> dict[str, dict]:
    """The settings of every job: `full`, one `no_<feature>` for each feature the harness has
    (a setting from FEATURES, or a hook, named `hook_<name>`), and `bare` (no feature at all).
    A hook is taken out by naming it in `drop_hooks`."""
    # BEGIN SOLUTION
    out = {"full": dict(settings)}
    for feature, (key, _) in FEATURES.items():
        if settings.get(key):
            out[f"no_{feature}"] = {k: v for k, v in settings.items() if k != key}
    for hook in hooks:
        out[f"no_hook_{hook}"] = {**settings, "drop_hooks": [hook]}
    out["bare"] = {"drop_hooks": list(hooks)}
    return out
    # END SOLUTION


def verdict(
    effect_open: float, band_open: float, effect_api: float | None, band_api: float
) -> tuple[str, str]:
    """Keep or delete a feature after the swap, and why.

    `effect_open` is the open model's pass rate with the feature minus without it, in points;
    `effect_api` the same for the API model where it was measured alone (None if not). A feature
    stays only if taking it out costs the open model more than its noise band."""
    # BEGIN SOLUTION
    api_helped = effect_api is not None and effect_api > band_api
    api_flat = effect_api is not None and abs(effect_api) <= band_api
    if effect_open > band_open:
        if api_flat:
            return "keep", "helps the open model only: it props up the weaker model"
        return "keep", "helps the open model by more than its noise band"
    if effect_open < -band_open:
        return "delete", "hurts the open model by more than its noise band"
    if api_helped:
        return "delete", "helped only the API model; no measurable effect after the swap"
    return "delete", "no effect larger than the noise band on the open model"
    # END SOLUTION


def band_points(rates: list[float]) -> float:
    """Step 2's rule: the larger of the spread and the 95% half-width, in points."""
    if len(rates) < 2:
        return float("nan")
    return 100 * max(max(rates) - min(rates), stats.noise_band(rates)["half_width"])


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

    Where step 7 ran the harness with exactly one feature taken out (the same settings minus one
    key, or the same hooks minus one), the effect is the harness's dev rate (the mean of its runs
    with the same settings and code) minus that version's. Otherwise it is the feature's gain on
    step 4's ladder, where it was added alone to a different harness."""
    ladder = json.loads((OUT / "step4_ladder.json").read_text())["result"]
    effects = {f: ladder["ladder"][r]["gain_points"] for f, r in LADDER_RUNG.items()}
    source = {f: f"step 4's ladder ({r})" for f, r in LADDER_RUNG.items()}
    versions = {v["version"]: v for v in search_versions() if v["score"]}
    me = versions.get(harness)
    if me is None:
        return effects, ladder["noise_band_points"], source
    mine = hook_names(me["hooks_py"])
    same = [
        v
        for v in versions.values()
        if v["settings"] == me["settings"] and code_of(v["hooks_py"]) == code_of(me["hooks_py"])
    ]
    rate = sum(v["score"]["pass_rate"] for v in same) / len(same)
    runs = " and ".join(v["version"] for v in same)
    for v in versions.values():
        theirs = hook_names(v["hooks_py"])
        feature = None
        if theirs == mine:
            for f, (key, _) in FEATURES.items():
                if me["settings"].get(key) and v["settings"] == {
                    k: x for k, x in me["settings"].items() if k != key
                }:
                    feature = f
        elif v["settings"] == me["settings"] and set(theirs) < set(mine):
            missing = set(mine) - set(theirs)
            feature = f"hook_{missing.pop()}" if len(missing) == 1 else None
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
            e = json.loads(line) if line.strip() else {}
            n += e.get("event") == "tool_result" and not (e.get("command") or "").strip()
    return n


def analyse(harness: str, jobs: dict[str, list[dict]]) -> dict:
    """The rows of the table and a verdict for each feature. `jobs` maps each ablation to the
    summaries of its runs (several for `full`)."""
    full = [r["pass_rate"] for r in jobs["full"]]
    band_open = band_points(full)
    full_rate = sum(full) / len(full)
    effects_api, band_api, sources = api_effects(harness)
    features = []
    for name, runs in jobs.items():
        if not name.startswith("no_"):
            continue
        feature = name[3:]
        effect = 100 * (full_rate - runs[0]["pass_rate"])
        api = effects_api.get(feature)
        keep, why = verdict(effect, band_open, api, band_api)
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
    return {
        "harness": harness,
        "full_pass_rate_mean": full_rate,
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


def run_or_resume(job: str, tasks: list[str], settings_file: Path, env: dict) -> float:
    """Run a Harbor job, resume it if a spot preemption cut it short, or skip it if finished.
    Returns the seconds it took."""
    folder = bench.JOBS / job
    done = (folder / "result.json").exists() and json.loads(
        (folder / "result.json").read_text()
    ).get("finished_at")
    if done:
        print(f"{job}: finished earlier, not running again")
        return 0.0
    if (folder / "config.json").exists():
        cmd = ["harbor", "jobs", "resume", "-p", str(folder)]
    else:
        cmd = bench.job_command(
            bench.LOOP_AGENT,
            tasks,
            MODEL,
            job,
            concurrent=CONCURRENT,
            settings_file=str(settings_file),
        )
    t0 = time.time()
    subprocess.run(cmd, check=True, env={**os.environ, **env})
    return time.time() - t0


def smoke() -> None:
    """Every ablation of the chosen harness runs the real loop and client against a scripted
    server, on a local folder instead of a Harbor container; then the Harbor command lines the
    GPU run would use are printed. Nothing is written to results/."""
    from .fakeserver import FakeServer
    from .loop import Agent, LocalShell

    harness = resolve(arg("--harness", "best"))
    settings, hooks_py = harness_source(harness)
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
    settings, hooks_py = harness_source(harness)
    names = ablations(settings, hook_names(hooks_py))
    files = {n: write_harness(HARNESSES / harness / n, s, hooks_py) for n, s in names.items()}
    dev = json.loads(bench.SPLIT_FILE.read_text())["dev"]
    bench.download_dataset()
    plan = job_names(harness, list(names), repeats)
    spent = json.loads(STATE.read_text()) if STATE.exists() else {}
    t0 = time.time()
    with serve.Server(bench.OUTPUTS / "vllm-step9.log") as server:
        spent["server_start_s"] = spent.get("server_start_s", 0.0) + time.time() - t0
        env = client_env(server.url, server.api_key)
        for ablation, job in plan:
            spent[job] = spent.get(job, 0.0) + run_or_resume(job, dev, files[ablation], env)
            STATE.write_text(json.dumps(spent))
    jobs: dict[str, list[dict]] = {}
    for ablation, job in plan:
        row = summarise(read_job(bench.JOBS / job))
        row["malformed_tool_calls"] = malformed_calls(bench.JOBS / job)
        row["gpu_hours"] = spent.get(job, 0.0) / 3600
        row["solved_tasks"] = sorted(
            r["task"] for r in meta.trial_rows(bench.JOBS / job) if r["solved"]
        )
        jobs.setdefault(ablation, []).append(row)
    hours = sum(spent.values()) / 3600
    result = {
        "server": serve.server_info(),
        "harness": harness,
        "settings": names,
        "hooks_py": hooks_py,
        "tasks": dev,
        "concurrent_trials": CONCURRENT,
        "jobs": jobs,
        "analysis": analyse(harness, jobs),
        "gpu_machine": GPU_MACHINE,
        "gpu_hours": hours,
        "gpu_usd_per_hour_assumed": GPU_PRICE,
        "gpu_cost_usd": hours * GPU_PRICE,
        "gpu_hours_note": "server start plus each job's wall clock, not setup or download",
    }
    print(json.dumps(result["analysis"], indent=1))
    print(f"wrote {write_result(OUT / 'step9_model_swap.json', result)}")


if __name__ == "__main__":
    main()
