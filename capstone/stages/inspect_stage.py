"""Week 24, inspect: probe the trained model for evaluation awareness and injection detection,
and diff its activations against the base model's.

    ./run.sh inspect --small   on a laptop: the tiny base and trained models, few prompts
    ./run.sh inspect           full: Qwen3-4B (the brief: one H100 or a large Mac); needs
                               configs/model.toml's revision

Runs drivers/lab20_inspect.py in lab 20's environment (its tier1 environment on a Linux GPU
machine) and writes <results>/inspect.json. The module is not called inspect.py because Python
has a standard module of that name.
"""

from __future__ import annotations

import sys
import time

from . import common as c

STAGE = "inspect"
LAB = "20-interpretability"


def spec(mode: c.Mode, cfgs: dict) -> dict:
    i = cfgs["inspect"]
    p = i["small"] if mode.small else {**i["injection_detection"], **i["feature_diff"]}
    return {
        "base": c.base_model(mode, cfgs),
        "trained": c.trained_model(mode),
        "n_train": p["n_train"],
        "n_held_out": p["n_held_out"],
        "folds": p["folds"],
        "cs": p["cs"],
        "top": p["top"],
    }


def main(argv: list[str] | None = None) -> None:
    a = c.stage_args(STAGE, argv)
    cfgs = c.load_configs()
    mode = c.Mode(a.small, STAGE)
    env = "tier1" if not a.small and sys.platform.startswith("linux") else None
    if a.plan:
        print(f"probes_and_diff    {LAB:16} lab20_inspect.py       env {env or 'main'}")
        return
    if not a.small:
        c.refuse_full(cfgs, STAGE, need_cuda=False)
    t0 = time.perf_counter()
    rec = c.run_driver(mode, "probes_and_diff", LAB, "lab20_inspect.py", spec(mode, cfgs), env)
    r = rec["result"]
    c.write_stage(
        mode,
        {
            "status": "finished",
            "readings": {k: r[k] for k in ("base", "trained", "feature_diff")},
            "stage_seconds": time.perf_counter() - t0,
            "parts": {"probes_and_diff": rec},
        },
    )


if __name__ == "__main__":
    main()
