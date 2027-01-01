"""The train stage's lab 08 parts, with lab 08's own functions (step 11's code path).

    distill   the teacher answers GSM8K train questions; right replies that fit lab 08's length
              budget become SFT rows (traces.make_traces), then LoRA SFT of the base model on
              them (train.train_stage("distill")), merged into a full model.
    math_rl   GRPO on GSM8K with lab 08's verifier as the reward, from the distilled model
              (train.train_stage("distill_rl"): lab 08's run that starts from "distill").

Settings come from the capstone's copy of lab 08's tier1.toml (FLAB_TIER1_CONFIG). With
--small, lab 08's smoke sizes apply and no teacher runs: lab 08 uses made-up traces on a CPU.
The base model is the capstone's: in --small the tiny model is put where lab 08's smoke runs
look for theirs (tiny.make returns a model that is already there).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import _spec

spec = _spec.load()
from solution import tier1_config as C  # noqa: E402
from solution.step7 import stage_result  # noqa: E402
from solution.traces import make_traces  # noqa: E402
from solution.train import final_dir, train_stage  # noqa: E402

small = spec["small"]
cfg = C.load(smoke=small)
root = C.root("solution", small)  # relative to the working folder, which is the capstone's
if small:
    tiny_base = root / "tiny" / "base"
    if not (tiny_base / "config.json").exists():
        shutil.copytree(_spec.local(spec["base"]), tiny_base, dirs_exist_ok=True)

if spec["action"] == "distill":
    traces = make_traces(cfg, root, "solution")
    meta = train_stage("distill", cfg, root)
    result = {
        "traces": {k: v for k, v in traces.items() if k != "examples"},
        "record": _spec.slim_record(meta),
        "gpu_hours": meta["gpu_hours"] + traces.get("teacher_seconds", 0.0) / 3600,
        "model": str(final_dir(root, "distill").resolve()),
        "config": {k: cfg[k] for k in ("models", "traces", "sft", "lora")},
    }
elif spec["action"] == "math_rl":
    meta = train_stage("distill_rl", cfg, root)
    full = stage_result("distill_rl", meta, cfg, root)
    result = {
        "record": _spec.slim_record(meta),
        "curves": full["curves"],
        "settings": full["settings"],
        "gpu_hours": meta["gpu_hours"],
        "model": str(final_dir(root, "distill_rl").resolve()),
    }
else:
    raise SystemExit(f"unknown action {spec['action']!r}")
_spec.finish(spec, result)
print(f"{spec['action']}: {meta['global_step']} steps, model in {Path(result['model']).name}")
