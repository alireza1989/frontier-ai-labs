"""The train stage's lab 09 parts, with lab 09's own functions.

    tiny     the --small base model: lab 09's tiny random Qwen3 (tiny.make), whose tokenizer has
             Qwen3's chat format and tool tags, so every later lab can use it
    harbor_tasks  the run stage's SQL suite: lab 09's held-out tasks as Harbor task folders
             (harbor_tasks.write_all, the step 5 code), the first n in a seeded order
    sql_calibrate  lab 09's calibration: keep the training tasks the start model (the maths
             model) solves 20 to 80% of the time (loop.run_calibration)
    sql_rl   lab 09's GRPO loop (loop.run_training("main")) on those tasks, then the LoRA
             adapter merged into a full model. A separate process from the calibration, as in
             lab 09 (loop.ensure), because vLLM holds its GPU memory until its process ends

Settings come from the capstone's copy of lab 09's tier1.toml (FLAB_TIER1_CONFIG). Lab 09
starts from Qwen3-1.7B; here `loop.model_ref`, the one function that names the start model, is
replaced so the loop starts from the capstone's model instead. Nothing else in the loop changes.

The work runs under `if __name__ == "__main__"`: vLLM starts its engine in a spawned process,
which imports this file again, and the work must not start a second time there.
"""

from __future__ import annotations

from pathlib import Path

import _spec


def tiny(spec: dict) -> None:
    from solution import tiny

    path = tiny.make(Path(spec["dest"]))
    _spec.finish(spec, {"model": str(path.resolve()), "made_by": "labs/09-rl/solution/tiny.py"})


def harbor_tasks(spec: dict) -> None:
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


def merge(base: str, adapter: Path, dest: Path, small: bool) -> None:
    """The start model with the trained LoRA adapter added into its weights, saved in full."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if small else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(dest)
    AutoTokenizer.from_pretrained(base).save_pretrained(dest)


def sql(spec: dict) -> None:
    from solution import loop, rlconfig

    small = spec["small"]
    cfg = rlconfig.load(small)
    root = rlconfig.root("solution", small)
    start = _spec.local(spec["start"])
    loop.model_ref = lambda cfg, root: (start, None)
    cfg["model"] = {"name": start, "revision": None}

    if spec["action"] == "sql_calibrate":
        calibration = loop.run_calibration(cfg, root)
        print(f"calibration: {len(calibration['selected'])} tasks in the band")
        keep = {k: v for k, v in calibration.items() if k != "pass_rates"}
        _spec.finish(spec, {"calibration": keep})
        return

    # sql_rl, in a fresh process: lab 09's calibration is already saved, and run_calibration
    # returns it without loading a model when its settings digest matches (the same config and
    # start model).
    if not (root / "calibration.json").exists():
        raise SystemExit("no calibration.json: the sql_calibrate part runs first")
    calibration = loop.run_calibration(cfg, root)
    if not calibration.get("skipped"):
        raise SystemExit("the calibration was redone here; its settings changed between the parts")
    meta = loop.run_training("main", cfg, root, out=Path("lab09-results"))
    adapter = rlconfig.run_dir(root, "main") / "final"
    dest = Path(spec["dest"])
    merge(start, adapter, dest, small)
    keep = ("run", "steps", "elapsed_seconds", "train_seconds", "settings", "pool")
    result = {
        "calibration": {k: v for k, v in calibration.items() if k not in ("pass_rates",)},
        "record": {k: v for k, v in meta.items() if k in keep or not isinstance(v, list | dict)},
        "gpu_hours": meta.get("elapsed_seconds", 0.0) / 3600,
        "model": str(dest.resolve()),
    }
    _spec.finish(spec, result)
    print(f"sql_rl: merged model in {dest}")


if __name__ == "__main__":
    spec = _spec.load()
    actions = {"tiny": tiny, "harbor_tasks": harbor_tasks}
    actions.get(spec["action"], sql)(spec)
