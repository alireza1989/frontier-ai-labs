# Same as solution/tier1_config.py: nothing to write in this file.
"""Tier 1's settings (tier1.toml), where its files go, and the rules the comparisons depend on."""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

# The capstone (capstone/stages/) runs this lab's code with its own copy of this file, merged
# with the capstone's settings, and points FLAB_TIER1_CONFIG at it, so every process the lab
# starts reads the same settings. Unset, it is this lab's tier1.toml.
CONFIG = Path(
    os.environ.get("FLAB_TIER1_CONFIG") or Path(__file__).resolve().parents[1] / "tier1.toml"
)
RUNS = ("countdown", "gsm8k", "gsm8k_fixed", "distill_rl")
# Step 9's run may differ from runs.gsm8k only in these (the two fixes), and step 11's GRPO run
# only in its starting point and length.
FIXES = {"loss_type", "scale_rewards", "epsilon_high"}
DISTILL_RL_MAY_DIFFER = {"start", "steps"}
# Settings that change what is saved, not what is trained; any run may set them its own way.
BOOKKEEPING = {"snapshot_steps", "sample_every", "save_steps", "logging_steps"}
GRPO_LOSSES = {"grpo", "dr_grpo", "dapo", "bnpo"}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load(smoke: bool = False, path: Path = CONFIG) -> dict:
    """tier1.toml as a dict: [smoke] applied if `smoke`, each run filled in from [grpo], checked.

    After loading, cfg["runs"][name] holds every GRPO setting of that run, so a run's settings can
    be compared key by key.
    """
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = {k: v for k, v in raw.items() if k != "smoke"}
    if smoke:
        cfg = _merge(cfg, raw.get("smoke", {}))
    cfg["runs"] = {name: {**cfg["grpo"], **cfg["runs"][name]} for name in RUNS}
    cfg["smoke"] = smoke
    check(cfg)
    return cfg


def check(cfg: dict) -> None:
    """Raise ValueError if the settings break a rule a comparison depends on.

    - Step 9: runs.gsm8k_fixed differs from runs.gsm8k only in the fixes (FIXES), and it really
      changes the loss (otherwise the rerun compares a run with itself). Settings that only
      decide what is saved (BOOKKEEPING) may differ in any run.
    - Step 11: runs.distill_rl differs from runs.gsm8k only in its start and length, and
      runs.gsm8k saves a snapshot at that length, so the two can be compared after the same
      number of identical GRPO steps.
    - Batches split evenly: a rollout into optimizer steps, an optimizer step into micro-batches,
      and checkpoints fall on rollout boundaries, so a resumed run starts a fresh rollout.
    - SFT's max_length holds a whole kept trace: prompt plus a reply of GRPO's length limit.
    """
    runs = cfg["runs"]
    rl, fixed, d_rl = runs["gsm8k"], runs["gsm8k_fixed"], runs["distill_rl"]
    for key in rl:
        if key not in FIXES | BOOKKEEPING and fixed[key] != rl[key]:
            raise ValueError(f"runs.gsm8k_fixed.{key} differs from runs.gsm8k; only {FIXES} may")
    if all(fixed[k] == rl[k] for k in FIXES):
        raise ValueError("runs.gsm8k_fixed has the same loss settings as runs.gsm8k")
    for key in rl:
        if key not in DISTILL_RL_MAY_DIFFER | BOOKKEEPING and d_rl[key] != rl[key]:
            raise ValueError(f"runs.distill_rl.{key} differs from runs.gsm8k")
    if d_rl["start"] != "distill":
        raise ValueError("runs.distill_rl must start from the distilled model")
    if d_rl["steps"] not in rl["snapshot_steps"] and d_rl["steps"] != rl["steps"]:
        raise ValueError(
            f"runs.gsm8k needs a snapshot at step {d_rl['steps']} (runs.distill_rl.steps) "
            "so step 11 can compare the same number of GRPO steps"
        )
    for name, run in runs.items():
        completions = run["prompts_per_rollout"] * run["generations"]
        if completions % run["updates_per_rollout"]:
            raise ValueError(f"runs.{name}: a rollout must split into updates_per_rollout steps")
        if (completions // run["updates_per_rollout"]) % run["micro_batch"]:
            raise ValueError(f"runs.{name}: an optimizer step must split into micro-batches")
        if run["save_steps"] % run["updates_per_rollout"]:
            raise ValueError(f"runs.{name}: save_steps must be a multiple of updates_per_rollout")
        if run["loss_type"] not in GRPO_LOSSES:
            raise ValueError(f"runs.{name}: loss_type must be one of {sorted(GRPO_LOSSES)}")
        if run["task"] not in ("countdown", "gsm8k"):
            raise ValueError(f"runs.{name}: task must be countdown or gsm8k")
    s = cfg["sft"]
    if s["batch_size"] % s["micro_batch"]:
        raise ValueError("sft: batch_size must be a multiple of micro_batch")
    if s["max_length"] < rl["max_prompt_length"] + rl["max_completion_length"]:
        raise ValueError("sft.max_length must hold a prompt and a reply of GRPO's length")


def completions_per_update(run: dict) -> int:
    return run["prompts_per_rollout"] * run["generations"] // run["updates_per_rollout"]


def on_gpu(cfg: dict) -> bool:
    """True if a run uses CUDA and vLLM. Full runs always do. Smoke runs do when the machine has
    both (the Tier 1 environment on the GPU machine: `./run.sh tier1-smoke`), and otherwise run
    on the CPU with transformers' `generate` in place of vLLM."""
    if not cfg["smoke"]:
        return True
    import importlib.util

    import torch

    return torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None


def root(package: str | None, smoke: bool) -> Path:
    """Where Tier 1 keeps data, models and evaluations (outputs/ is not committed).

    Relative to the lab folder, which run.sh changes into. Starter and solution code get separate
    folders, so a starter run never reuses the solution's models.
    """
    return Path("outputs") / (package or "script") / ("tier1-smoke" if smoke else "tier1")


def results(package: str | None, smoke: bool) -> Path:
    """Where result files go: results/ for a full run of the solution, outputs/ otherwise."""
    from flab import results_dir

    return Path("outputs") / f"{package or 'script'}-smoke" if smoke else results_dir(package)
