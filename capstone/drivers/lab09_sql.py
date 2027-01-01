"""The train stage's lab 09 parts, with lab 09's own functions.

    tiny     the --small base model: lab 09's tiny random Qwen3 (tiny.make), whose tokenizer has
             Qwen3's chat format and tool tags, so every later lab can use it
    harbor_tasks  the run stage's SQL suite: lab 09's held-out tasks as Harbor task folders
             (harbor_tasks.write_all, the step 5 code), the first n in a seeded order
    sql_rl   lab 09's calibration (keep the training tasks the start model solves 20 to 80% of
             the time) and its GRPO loop (loop.run_training("main")) on the SQL environment,
             starting from the math model, then the LoRA adapter merged into a full model

Settings come from the capstone's copy of lab 09's tier1.toml (FLAB_TIER1_CONFIG). Lab 09
starts from Qwen3-1.7B; here `loop.model_ref`, the one function that names the start model, is
replaced so the loop starts from the capstone's model instead. Nothing else in the loop changes.
"""

from __future__ import annotations

from pathlib import Path

import _spec

spec = _spec.load()

if spec["action"] == "tiny":
    from solution import tiny

    path = tiny.make(Path(spec["dest"]))
    _spec.finish(spec, {"model": str(path.resolve()), "made_by": "labs/09-rl/solution/tiny.py"})
    raise SystemExit(0)

if spec["action"] == "harbor_tasks":
    import random

    from solution import harbor_tasks
    from solution import tasks as T

    held_out = T.read_jsonl(Path(spec["lab_dir"]) / "tasks" / "heldout.jsonl")
    picked = sorted(random.Random(0).sample(held_out, spec["n"]), key=lambda t: t["id"])
    dbs = T.build_dbs(Path("dbs"))
    folders = harbor_tasks.write_all(Path(spec["dest"]), picked, dbs)
    _spec.finish(
        spec, {"path": str(Path(spec["dest"]).resolve()), "tasks": [f.name for f in folders]}
    )
    raise SystemExit(0)

from solution import loop, rlconfig  # noqa: E402

small = spec["small"]
cfg = rlconfig.load(small)
root = rlconfig.root("solution", small)
start = _spec.local(spec["start"])
loop.model_ref = lambda cfg, root: (start, None)
cfg["model"] = {"name": start, "revision": None}

calibration = loop.run_calibration(cfg, root)
print(f"calibration: {len(calibration['selected'])} tasks in the band")
meta = loop.run_training("main", cfg, root, out=Path("lab09-results"))
adapter = rlconfig.run_dir(root, "main") / "final"


def merge(base: str, adapter: Path, dest: Path) -> None:
    """The start model with the trained LoRA adapter added into its weights, saved in full."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if small else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(dest)
    AutoTokenizer.from_pretrained(base).save_pretrained(dest)


dest = Path(spec["dest"])
merge(start, adapter, dest)
keep = ("run", "steps", "elapsed_seconds", "train_seconds", "settings", "pool")
result = {
    "calibration": {k: v for k, v in calibration.items() if k not in ("pass_rates",)},
    "record": {k: v for k, v in meta.items() if k in keep or not isinstance(v, list | dict)},
    "gpu_hours": meta.get("elapsed_seconds", 0.0) / 3600,
    "model": str(dest.resolve()),
}
_spec.finish(spec, result)
print(f"sql_rl: merged model in {dest}")
