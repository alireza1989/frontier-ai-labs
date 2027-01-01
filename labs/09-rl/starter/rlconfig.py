# Same as solution/rlconfig.py: nothing to write in this file.
"""Tier 1's settings (tier1.toml), where its files go, and the rules the comparisons depend on."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tomllib
from pathlib import Path

# The capstone (capstone/stages/) runs this lab's code with its own copy of this file, merged
# with the capstone's settings, and points FLAB_TIER1_CONFIG at it, so every process the lab
# starts reads the same settings. Unset, it is this lab's tier1.toml.
CONFIG = Path(
    os.environ.get("FLAB_TIER1_CONFIG") or Path(__file__).resolve().parents[1] / "tier1.toml"
)
# What each run may change from [train] besides its length. Step 8 compares lags, step 9 the
# importance sampling and the precision, step 7 the number of turns.
TESTS = {
    "main": set(),
    "lag1": {"lag"},
    "lag2": {"lag"},
    "no_tis": {"tis"},
    "fp16": {"dtype"},
    "turns2": {"max_turns"},
    "turns6": {"max_turns"},
}
COMPARED_WITH_MAIN = ("lag1", "lag2", "no_tis", "fp16")


def load(smoke: bool = False, path: Path = CONFIG) -> dict:
    """tier1.toml as a dict, with [smoke] applied if `smoke` and each run's settings filled in
    from [train], checked by `check`. cfg["runs"][name] is the full setting of one run."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = {k: copy.deepcopy(v) for k, v in raw.items() if k != "smoke"}
    if smoke:
        for section, values in raw.get("smoke", {}).items():
            if section == "runs":
                for name, run in values.items():
                    cfg["runs"][name] = {**cfg["runs"].get(name, {}), **run}
            else:
                cfg[section] = {**cfg[section], **values}
    cfg["runs"] = {name: {**cfg["train"], **run} for name, run in cfg["runs"].items()}
    cfg["smoke"] = smoke
    check(cfg)
    return cfg


def check(cfg: dict) -> None:
    """Raise ValueError if the settings break a rule a comparison depends on.

    - Each run differs from [train] only in the setting it tests and in `steps`, so step 8 and
      step 9 compare one thing at a time.
    - The runs compared with `main` are no longer than it: they are set against its first steps.
    - The training sampling is plain (temperature 1, no top-p or top-k in the code), because the
      log-probabilities vLLM returns are those of the unmodified distribution.
    """
    train = cfg["train"]
    for name, run in cfg["runs"].items():
        if name not in TESTS:
            raise ValueError(f"unknown run {name!r}; runs are {sorted(TESTS)}")
        for key, value in run.items():
            if key in ("steps", *TESTS[name]) or value == train.get(key):
                continue
            raise ValueError(
                f"runs.{name}.{key} differs from train.{key}; it may change only "
                f"{sorted(TESTS[name]) or 'its length'}"
            )
    main_steps = cfg["runs"]["main"]["steps"]
    for name in COMPARED_WITH_MAIN:
        if cfg["runs"][name]["steps"] > main_steps:
            raise ValueError(f"runs.{name} is longer than runs.main, which it is compared with")
    for name, run in cfg["runs"].items():
        if run["temperature"] != 1.0:
            raise ValueError(f"runs.{name}.temperature must be 1.0 (see the docstring)")
        if run["layout"] not in ("split", "colocate"):
            raise ValueError(f"runs.{name}.layout must be 'split' or 'colocate'")
        if run["lag"] < 0 or run["max_turns"] < 1:
            raise ValueError(f"runs.{name}: lag must be 0 or more and max_turns 1 or more")
    if cfg["sigmoid"]["run"] not in cfg["runs"]:
        raise ValueError("sigmoid.run must name a run")


def root(package: str | None, smoke: bool) -> Path:
    """Where Tier 1 keeps its databases, runs and evaluations (outputs/ is not committed).

    Relative to the lab folder, which run.sh changes into. Starter and solution code, and smoke
    runs, get separate folders, so they never reuse each other's checkpoints."""
    name = "tier1" + ("" if package in (None, "solution") else f"-{package}")
    return Path("outputs") / (name + ("-smoke" if smoke else ""))


def results(package: str | None, smoke: bool) -> Path:
    """Where result files go: results/ for a full run of the solution, outputs/ otherwise."""
    from flab import results_dir

    return root(package, True) / "results" if smoke else results_dir(package)


def run_dir(root_: Path, name: str) -> Path:
    return root_ / "runs" / name


def digest(obj) -> str:
    """A short hash of settings, so a saved evaluation is reused only with the same settings."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
