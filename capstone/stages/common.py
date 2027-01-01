"""What the four stages share: configs and their pre-registered values, where files go, how a
stage runs a lab's code in that lab's own environment, and the results/runs.json record.

A stage (train.py, serve.py, run.py, inspect_stage.py) runs in the capstone's environment and
does no heavy work itself. Each piece of work is a driver in drivers/, run with
`uv run --project labs/<lab> python drivers/<driver>.py <spec.json>`, so it gets that lab's
pinned packages, imports that lab's solution/ code and calls its functions. The labs need
packages that conflict (vLLM, MLX, Harbor), which is why they cannot share one environment.

Two modes:

- full: the course's run, on one H100 (Linux, CUDA, vLLM). Results go to results/ and
  results/runs.json. A stage refuses to start while a value it needs is still unset in configs/
  (the values marked PRE-REGISTER), because the course's checks need them written down first.
- small (--small): the same code path on a laptop, with a tiny random model, each lab's own
  smoke sizes and the placeholder values in each config's [small] table. Results go to
  outputs/small/results/, which git ignores. Its numbers test the plumbing and mean nothing.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # capstone/
LABS = ROOT.parent / "labs"
DRIVERS = ROOT / "drivers"
CONFIGS = ROOT / "configs"
STAGES = ("train", "serve", "run", "inspect")

# Exit codes, as in the labs' run.sh: 3 not written; and here 4 for a full run that is not
# allowed to start (a pre-registered value is missing, or the hardware is wrong), 5 for a
# checkpoint that failed the forgetting gate.
EXIT_NOT_READY, EXIT_GATE = 4, 5


def load_configs(folder: Path = CONFIGS) -> dict[str, dict]:
    """Every config, by file stem: {"model": ..., "train": ..., ...}."""
    return {p.stem: tomllib.loads(p.read_text()) for p in sorted(folder.glob("*.toml"))}


def get(cfgs: dict, dotted: str):
    """A value by "file.section.key", such as "train.gate.max_drop_points"."""
    value = cfgs
    for part in dotted.split("."):
        value = value[part]
    return value


# The values each stage needs written down before a full run. A value is unset when it is an
# empty string, zero or missing.
PREREGISTERED = {
    "train": [
        "model.model.revision",
        "train.distill.teacher",
        "train.distill.teacher_revision",
        "train.distill.teacher_prompts",
        "train.distill.traces",
        "train.distill.min_traces",
        "train.grpo.math_steps",
        "train.grpo.sql_steps",
        "train.gate.max_drop_points",
    ],
    "serve": [
        "model.model.revision",
        "serve.server.concurrency",
        "serve.speculative.method",
        "serve.speculative.tokens",
        "serve.target.ttft_ms_p50",
        "serve.target.tpot_ms_p50",
        "serve.cost.gpu_usd_per_hour",
    ],
    "run": [
        "model.model.revision",
        "model.baselines.api_model",
        "run.suites.subset_size",
        "run.api.price_in",
        "run.api.price_out",
        "serve.cost.gpu_usd_per_hour",
    ],
    "inspect": ["model.model.revision"],
}
SPECULATIVE_METHODS = ("eagle3", "dflash", "ngram")


def unset(value) -> bool:
    return value is None or value == "" or (isinstance(value, int | float) and value == 0)


def missing_preregistered(cfgs: dict, stage: str) -> list[str]:
    """What is wrong with the configs for a full run of `stage`; empty if it may start."""
    problems = []
    for dotted in PREREGISTERED[stage]:
        try:
            value = get(cfgs, dotted)
        except KeyError:
            problems.append(f"{dotted} is missing")
            continue
        if unset(value):
            problems.append(f"{dotted} is not set")
    if stage == "train" and not problems:
        d = cfgs["train"]["distill"]
        if not d["min_traces"] <= d["traces"] <= d["teacher_prompts"]:
            problems.append("train.distill needs min_traces <= traces <= teacher_prompts")
        if cfgs["train"]["gate"]["max_drop_points"] < 0:
            problems.append("train.gate.max_drop_points must not be negative")
    if stage == "serve" and not problems:
        s = cfgs["serve"]["speculative"]
        if s["method"] not in SPECULATIVE_METHODS:
            problems.append(f"serve.speculative.method must be one of {SPECULATIVE_METHODS}")
        elif s["method"] != "ngram" and unset(s["drafter"]):
            problems.append(f"serve.speculative.drafter is not set (method {s['method']})")
        elif s["method"] != "ngram" and unset(s["drafter_revision"]):
            problems.append("serve.speculative.drafter_revision is not set")
    return problems


def uncommitted_configs() -> bool:
    """True if git sees changes to configs/ that are not committed (False outside git)."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", str(CONFIGS)],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(out.strip())


def has_cuda() -> bool:
    return shutil.which("nvidia-smi") is not None


def refuse_full(cfgs: dict, stage: str, need_cuda: bool = True) -> None:
    """Exit with EXIT_NOT_READY if a full run of `stage` may not start, saying why."""
    problems = missing_preregistered(cfgs, stage)
    if not problems and uncommitted_configs():
        problems.append(
            "configs/ has uncommitted changes: commit the pre-registered values first, so the "
            "result file's git commit shows they were written before the run"
        )
    if need_cuda and not has_cuda():
        problems.append("a full run needs an NVIDIA GPU (nvidia-smi not found); try --small")
    if problems:
        print(f"Not starting the full {stage} stage. Status: not run yet.", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("Write the values in configs/ before measuring (README.md).", file=sys.stderr)
        sys.exit(EXIT_NOT_READY)


@dataclass
class Mode:
    """Which run this is, and where its files go."""

    small: bool
    stage: str

    @property
    def name(self) -> str:
        return "small" if self.small else "full"

    @property
    def outputs(self) -> Path:
        """Models, data and logs (never committed)."""
        return ROOT / "outputs" / self.name

    @property
    def work(self) -> Path:
        return self.outputs / self.stage

    @property
    def results(self) -> Path:
        """Result files: results/ for a full run, outputs/small/results/ for --small."""
        return ROOT / "outputs" / "small" / "results" if self.small else ROOT / "results"

    @property
    def runs_json(self) -> Path:
        return self.results / "runs.json"


# --- running a lab's code ---------------------------------------------------------------------


def project(lab: str, env: str | None = None) -> Path:
    """The uv project to run in: the lab's main environment, or one of its other environments
    (tier1, tier1/vllm, ...)."""
    return LABS / lab / env if env else LABS / lab


def driver_command(lab: str, driver: str, spec_path: Path, env: str | None = None) -> list[str]:
    """`uv run --project <lab environment> python drivers/<driver> <spec>`."""
    return [
        "uv", "run", "--project", str(project(lab, env)),
        "python", str(DRIVERS / driver), str(spec_path),
    ]  # fmt: skip


def run_driver(
    mode: Mode,
    name: str,
    lab: str,
    driver: str,
    spec: dict,
    env: str | None = None,
    extra_env: dict | None = None,
) -> dict:
    """Run one driver action in `lab`'s environment and return the record it wrote.

    The driver runs in <work>/<lab>/, so a lab's paths relative to its own folder (its
    outputs/) land in the capstone's outputs, and with the lab folder on PYTHONPATH, so it and
    every process it starts can import the lab's solution/ package. Its record is
    {"result": ..., "environment": ...} from flab.write_result, so the lab environment's
    package versions travel with it.
    """
    cwd = mode.work / lab
    cwd.mkdir(parents=True, exist_ok=True)
    out = mode.work / "parts" / f"{name}.json"
    spec = {**spec, "lab_dir": str(LABS / lab), "small": mode.small, "out": str(out), "name": name}
    spec_path = mode.work / "specs" / f"{name}.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=1))
    cmd = driver_command(lab, driver, spec_path, env)
    environ = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}  # the lab's, not ours
    environ |= {"PYTHONPATH": str(LABS / lab), "TQDM_DISABLE": "1", **(extra_env or {})}
    environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")  # deprecation notes only
    # As the labs' run.sh: vLLM must spawn its engine once the process has used CUDA.
    environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    print(
        f"== {mode.stage} / {name}: {driver} in {project(lab, env).relative_to(ROOT.parent)}",
        flush=True,
    )
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, env=environ, check=True)
    record = json.loads(out.read_text())
    record["seconds"] = time.perf_counter() - t0
    return record


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def lab_config(lab: str, overrides: dict, path: Path) -> Path:
    """Write the lab's tier1.toml with the capstone's `overrides` merged in, to `path`.

    The labs read it through FLAB_TIER1_CONFIG (labs 07, 08 and 09's config loaders), so the
    lab's own checks on its settings still run, and every process the lab starts reads the same
    file. The lab's [smoke] tables are kept, so --small still uses the lab's smoke sizes."""
    import tomli_w

    raw = tomllib.loads((LABS / lab / "tier1.toml").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(deep_merge(raw, overrides)))
    return path


# --- results ----------------------------------------------------------------------------------


def shown(value):
    """`value` with absolute paths made relative to the repository, and the home folder as "~",
    so a committed result file doesn't name the machine or its user."""
    if isinstance(value, dict):
        return {k: shown(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [shown(v) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        repo = str(ROOT.parent)
        value = value.replace(repo + "/", "").replace(repo, ".")
        return value.replace(str(Path.home()), "~")
    return value


def write_stage(mode: Mode, result: dict) -> Path:
    """The stage's result file: <results>/<stage>.json, with the capstone environment."""
    from flab import write_result

    body = shown({"stage": mode.stage, "mode": mode.name, **result})
    if mode.small:
        body["note"] = (
            "--small: a tiny random model, each lab's smoke sizes and placeholder settings. "
            "These numbers test the code path and say nothing about the method."
        )
    path = write_result(mode.results / f"{mode.stage}.json", body)
    print(f"wrote {shown(path)}")
    return path


def read_stage(mode: Mode, stage: str) -> dict | None:
    """A finished stage's result (the "result" part of its file), or None."""
    path = mode.results / f"{stage}.json"
    return json.loads(path.read_text())["result"] if path.exists() else None


RUN_FIELDS = ("model", "suite", "task", "attempt", "reward", "cost_usd", "seconds")


def check_run(record: dict) -> None:
    """Raise ValueError unless `record` has every field dashboard.py reads, with sane values."""
    missing = [k for k in RUN_FIELDS if k not in record]
    if missing:
        raise ValueError(f"run record lacks {missing}: {record}")
    if not 0.0 <= float(record["reward"]) <= 1.0:
        raise ValueError(f"reward out of [0, 1]: {record}")
    if record["cost_usd"] is not None and record["cost_usd"] < 0:
        raise ValueError(f"negative cost: {record}")


def merge_runs(old: list[dict], new: list[dict]) -> list[dict]:
    """runs.json after a run stage: every (model, suite) pair in `new` replaces that pair's
    earlier records, so a rerun of one model on one suite does not mix with the last run's
    attempts. Pairs that `new` does not touch are kept."""
    for r in new:
        check_run(r)
    replaced = {(r["model"], r["suite"]) for r in new}
    kept = [r for r in old if (r["model"], r["suite"]) not in replaced]
    key = lambda r: (r["model"], r["suite"], r["task"], r["attempt"])  # noqa: E731
    return sorted(kept + new, key=key)


def update_runs(path: Path, new: list[dict]) -> list[dict]:
    old = json.loads(path.read_text()) if path.exists() else []
    merged = merge_runs(old, new)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1) + "\n")
    print(f"wrote {len(new)} run records to {shown(path)} ({len(merged)} in all)")
    return merged


def model_ref(path_or_id, revision: str | None = None) -> dict:
    """A model as the drivers take it: a folder (absolute, or relative to the repository) or a
    Hub id with its revision."""
    return {"path": shown(str(path_or_id)), "revision": revision or None}


def base_model(mode: Mode, cfgs: dict) -> dict:
    """The base model: the pinned Hub model in a full run, the tiny random one in --small (made
    by the train stage; see train.py)."""
    if mode.small:
        return model_ref(mode.outputs / "models" / "base")
    m = cfgs["model"]["model"]
    return model_ref(m["base"], m["revision"])


def trained_model(mode: Mode, planned: bool = False) -> dict:
    """The train stage's final model, from its result file. With `planned`, where the train
    stage will put it, for --plan before any training."""
    if planned:
        return model_ref(mode.outputs / "models" / "trained")
    train = read_stage(mode, "train")
    if not train or not train.get("final_model"):
        flag = " --small" if mode.small else ""
        sys.exit(f"no trained model yet: run ./run.sh train{flag} first")
    return train["final_model"]


def stage_args(stage: str, argv: list[str] | None = None, extra=None):
    """The command-line options every stage takes."""
    import argparse

    p = argparse.ArgumentParser(
        prog=f"./run.sh {stage}", description=f"The capstone's {stage} stage."
    )
    p.add_argument("--small", action="store_true", help="the laptop run (tiny model, few steps)")
    p.add_argument("--plan", action="store_true", help="print what would run, run nothing")
    if extra:
        extra(p)
    return p.parse_args(argv)
