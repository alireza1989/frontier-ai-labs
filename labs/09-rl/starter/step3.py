# Same as solution/step3.py: nothing to write in this file.
"""Step 3: calibrate difficulty with repeated samples.

Run with ./run.sh step3 --local   (Qwen3-1.7B 4-bit on this Mac, free)
        ./run.sh step3 --api MODEL (an OpenAI-compatible API; costs money, asks first)

For --api, set FLAB_PRICE_IN and FLAB_PRICE_OUT (dollars per million tokens) to record the cost.

Each held-out-excluded task is sampled K times per condition at temperature 0.7. The pass rate is
the share of samples with reward at least 0.9. Tasks with a pass rate from 0.2 to 0.8 are the ones
worth training on. Both a single-turn and a multi-turn condition (with the run_sql tool) are run.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from flab import results_dir, write_result

from . import calibrate
from . import tasks as T
from ._local import REPO

OUT = results_dir(__package__)
K = 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--api")
    ap.add_argument("--per-level", type=int, default=20)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if not (a.local or a.api):
        sys.exit("pass --local or --api MODEL")
    from openai import OpenAI

    dbs = T.build_dbs(Path("outputs/dbs"))
    train = T.read_jsonl(Path("tasks/train.jsonl"))
    tasks = [
        t
        for level in ("easy", "medium", "hard")
        for t in [x for x in train if x["level"] == level][: a.per_level]
    ]
    extra = None
    if a.local:
        from ._local import server

        ctx, port, model = server(), 8089, None
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    else:
        if not a.yes:
            sys.exit(
                f"this calls {a.api}: {len(tasks)} tasks x {K} samples x 2 conditions. "
                "Check the price and run again with --yes."
            )
        import contextlib

        ctx, model = contextlib.nullcontext(), a.api
        port = None
    with ctx as path:
        model = model or path
        client = OpenAI(
            base_url=f"http://127.0.0.1:{port}/v1" if port else None,
            api_key=os.environ.get("OPENAI_API_KEY", "none"),
        )
        prices = [os.environ.get(v) for v in ("FLAB_PRICE_IN", "FLAB_PRICE_OUT")]
        priced = not a.local and all(prices)  # without prices the cost is unknown, not zero
        p_in, p_out = (float(x) for x in prices) if priced else (0.0, 0.0)
        result = {
            "model": REPO if a.local else model,
            "prices_per_million_tokens": [p_in, p_out] if priced else None,
            "tasks": len(tasks),
            "samples_per_task": K,
            "conditions": {},
        }
        for name, multi in (("single_turn", False), ("multi_turn", True)):
            t0 = time.time()
            rows = calibrate.run_all(
                client,
                model,
                tasks,
                dbs,
                k=K,
                workers=1 if a.local else 8,
                multi_turn=multi,
                extra=extra,
            )
            rates = calibrate.pass_rates(rows)
            tin, tout = sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows)
            result["conditions"][name] = {
                "mean_pass_rate": sum(rates.values()) / len(rates),
                "kept_20_to_80": len(calibrate.keep(rates)),
                "by_level": calibrate.by_level(rates, tasks),
                "mean_turns": sum(r["turns"] for r in rows) / len(rows),
                "output_tokens": tout,
                "input_tokens": tin,
                "cost_usd": round((tin * p_in + tout * p_out) / 1e6, 6) if priced else None,
                "seconds": round(time.time() - t0),
                "pass_rates": rates,
            }
            print(name, {k: v for k, v in result["conditions"][name].items() if k != "pass_rates"})
    # one file per API model, so a second model does not replace the first
    kind = "local" if a.local else "api_" + model.replace("/", "_")
    print(f"wrote {write_result(OUT / f'step3_{kind}.json', result)}")


if __name__ == "__main__":
    main()
