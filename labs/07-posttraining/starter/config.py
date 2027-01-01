# Same as solution/config.py: nothing to write in this file.
"""Tier 1's settings (tier1.toml), where its files go, and the rules the course sets on them."""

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
STAGES = ("sft", "dpo", "grpo", "grpo_lora", "distill")
# The model each stage starts from. "base" is the pinned base model from [models].
START = {"sft": "base", "dpo": "sft", "grpo": "dpo", "grpo_lora": "dpo", "distill": "sft"}
# grpo_lora must match grpo in everything but these, so step 7 compares only the method.
LORA_ONLY = {"lr", "rank", "alpha", "snapshot_every"}


def load(smoke: bool = False, path: Path = CONFIG) -> dict:
    """tier1.toml as a dict, with [smoke] applied if `smoke`, [grpo_lora] filled from [grpo],
    and checked by `check`."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = {k: v for k, v in raw.items() if k != "smoke"}
    if smoke:
        for section, values in raw.get("smoke", {}).items():
            cfg[section] = {**cfg[section], **values}
    cfg["grpo_lora"] = {**copy.deepcopy(cfg["grpo"]), **cfg["grpo_lora"]}
    cfg["smoke"] = smoke
    check(cfg)
    return cfg


def check(cfg: dict) -> None:
    """Raise ValueError if the settings break a rule the comparisons depend on.

    - Step 7: LoRA's learning rate is higher than full fine-tuning's, and the two GRPO runs
      differ in nothing else.
    - Step 6: distillation samples completions with GRPO's length and temperature and uses its
      learning rate, so the GPU-hours compare the training signal, not the settings.
    - Each optimizer step's batch splits into whole micro-batches.
    """
    grpo, lora, distill = cfg["grpo"], cfg["grpo_lora"], cfg["distill"]
    if not lora["lr"] > grpo["lr"]:
        raise ValueError(
            f"grpo_lora.lr ({lora['lr']}) must be higher than grpo.lr ({grpo['lr']}): "
            "at the same learning rate LoRA looks worse for the wrong reason"
        )
    for key in grpo:
        if key not in LORA_ONLY and lora[key] != grpo[key]:
            raise ValueError(f"grpo_lora.{key} differs from grpo.{key}; only {LORA_ONLY} may")
    for key in lora:  # a setting only LoRA's run has would also make the two runs differ
        if key not in grpo and key not in LORA_ONLY:
            raise ValueError(f"grpo_lora.{key} has no counterpart in [grpo]; only {LORA_ONLY} may")
    for key in ("max_completion_length", "temperature", "lr"):
        if distill[key] != grpo[key]:
            raise ValueError(f"distill.{key} ({distill[key]}) differs from grpo.{key}")
    if (grpo["prompts_per_step"] * grpo["generations"]) % grpo["micro_batch"]:
        raise ValueError("grpo: prompts_per_step * generations must be a multiple of micro_batch")
    for name in ("sft", "dpo"):
        if cfg[name]["batch_size"] % cfg[name]["micro_batch"]:
            raise ValueError(f"{name}: batch_size must be a multiple of micro_batch")
    if distill["prompts_per_step"] % distill["micro_batch"]:
        raise ValueError("distill: prompts_per_step must be a multiple of micro_batch")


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

    Relative to the lab folder, which run.sh changes into. Starter and solution code get
    separate folders, so a starter run never reuses the solution's models.
    """
    return Path("outputs") / (package or "script") / ("tier1-smoke" if smoke else "tier1")


def results(package: str | None, smoke: bool) -> Path:
    """Where result files go: results/ for a full run of the solution, outputs/ otherwise."""
    from flab import results_dir

    return Path("outputs") / f"{package or 'script'}-smoke" if smoke else results_dir(package)


def stage_dir(root_dir: Path, stage: str) -> Path:
    return root_dir / "models" / stage


def final_dir(root_dir: Path, stage: str) -> Path:
    """A stage's finished model. It exists only once the stage has finished (see train.py)."""
    return stage_dir(root_dir, stage) / "final"
