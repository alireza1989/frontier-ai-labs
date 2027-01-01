"""Week 22, serve: the trained model behind a server, measured on agent traffic against a latency
target written down before the run, with its cost and a roofline estimate.

    ./run.sh serve --small    on a Mac: mlx_lm server (lab 06's Tier 0 path), the tiny model
    ./run.sh serve            on one H100: vLLM, FP8 weights and speculative decoding (lab 06's
                              Tier 1 path); needs every PRE-REGISTER value in configs/serve.toml
    ./run.sh serve --plan     the parts, and in a full run the vLLM commands, without running

Writes <results>/serve.json: p50 TTFT and TPOT against the target at the stated concurrency,
throughput, dollars per million output tokens at the configured GPU price, and the roofline
estimate (lab 06's cost model and lab 01's per-layer sheet). See drivers/lab06_serve.py.
"""

from __future__ import annotations

import time

from . import common as c

STAGE = "serve"
LAB = "06-serving"


def spec(mode: c.Mode, cfgs: dict, planned: bool = False) -> dict:
    s = cfgs["serve"]
    model = c.trained_model(mode, planned)
    if mode.small:
        p = s["small"]
        return {
            "action": "measure",
            "model": model,
            "sessions": p["sessions"],
            "turns": p["turns"],
            "max_tokens": p["max_tokens"],
            "target": {"ttft_ms_p50": p["ttft_ms_p50"], "tpot_ms_p50": p["tpot_ms_p50"]},
            "gpu_usd_per_hour": p["gpu_usd_per_hour"],
            "placeholders": True,
        }
    return {
        "action": "measure",
        "model": model,
        "concurrency": s["server"]["concurrency"],
        "speculative": s["speculative"],
        "target": dict(s["target"]),
        "gpu_usd_per_hour": s["cost"]["gpu_usd_per_hour"],
        "replay": s["replay"],
        "max_model_len": s["replay"]["max_model_len"],
        "placeholders": False,
    }


def main(argv: list[str] | None = None) -> None:
    a = c.stage_args(STAGE, argv)
    cfgs = c.load_configs()
    mode = c.Mode(a.small, STAGE)
    if a.plan:
        engine = "mlx_lm server (lab 06 step 3)" if a.small else "vLLM (lab 06 engines.Server)"
        print(f"measure            {LAB:16} lab06_serve.py         {engine}")
        if not a.small:
            body = spec(mode, cfgs, planned=True) | {"action": "plan"}
            rec = c.run_driver(mode, "plan", LAB, "lab06_serve.py", body)
            for name, cmd in rec["result"]["commands"].items():
                print(f"  {name}: {' '.join(cmd)}")
        return
    if not a.small:
        c.refuse_full(cfgs, STAGE)
    t0 = time.perf_counter()
    body = spec(mode, cfgs)
    rec = c.run_driver(mode, "measure", LAB, "lab06_serve.py", body)
    r = rec["result"]
    served = r["served"]
    print(
        f"p50 TTFT {served['ttft_ms_p50']:.1f} ms, p50 TPOT {served['tpot_ms_p50']:.2f} ms, "
        f"target {served['target']}: {'met' if served['meets_target'] else 'NOT met'}"
    )
    c.write_stage(
        mode,
        {
            "status": "finished",
            "model": body["model"],
            "concurrency": r["concurrency"],
            "target_placeholders": body["placeholders"],
            "speculative": None
            if mode.small
            else {
                **cfgs["serve"]["speculative"],
                "outside_brief": cfgs["serve"]["speculative"]["method"] == "ngram",
            },
            "served": served,
            "roofline": r["roofline"],
            "stage_seconds": time.perf_counter() - t0,
            "parts": {"measure": rec},
        },
    )


if __name__ == "__main__":
    main()
