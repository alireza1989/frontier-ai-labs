# Same as solution/step7.py: nothing to write in this file.
"""Step 7: MFU for every configuration of steps 4 and 5, and the communication behind it.

Run anywhere after steps 4 to 6 (it only reads their result files): ./run.sh step7.
Writes step7_mfu.json.

For each run it computes model FLOPs per token (flops.py), the achieved FLOPs per second
per GPU, MFU against the GPU's dense bfloat16 peak (and, for Float8, against the FP8
peak too) and, for checkpointed runs, HFU, which counts the recomputed forward pass.

For the explanation it adds, per layout, the bytes each GPU sends per step and how long
they take at the bus bandwidth step 6 measured, and, from step 6's traces, how much
communication was left exposed. Those are the numbers the README's explanation uses.

The course's check: MFU = achieved model FLOPs per second / peak FLOPs, counting about
6 x parameters FLOPs per token for the forward and backward pass, plus attention.
"""

from __future__ import annotations

import json

from flab import results_dir, write_result

from .flops import bytes_on_the_wire, flops_per_token, hardware_flops_per_token, mfu, peak_for
from .llama import SHAPES

OUT = results_dir(__package__)


def load(name: str) -> dict:
    path = OUT / name
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run steps 4 to 6 first")
    return json.loads(path.read_text())["result"]


def bus_bandwidth(nccl: dict, op: str) -> float:
    """The largest bus bandwidth measured for this collective, in bytes per second."""
    return max(r["bus_gbs"] for r in nccl["rows"] if r["op"] == op) * 1e9


def comm_time(shape, layout: str, gpus: int, nccl: dict, float8: bool = False) -> dict:
    wire = bytes_on_the_wire(shape, layout, gpus, float8)
    return {
        op: {"bytes": b, "seconds_at_measured_bus_bandwidth": b / bus_bandwidth(nccl, op)}
        for op, b in wire.items()
    }


def mfu_row(name, layout, ac, precision, shape, seq, gpus, tokens_per_s_per_gpu, gpu, step_s):
    peak = peak_for(gpu)
    model_flops = flops_per_token(shape, seq)
    hw_flops = hardware_flops_per_token(shape, seq, full_ac=ac == "full")
    achieved = tokens_per_s_per_gpu * model_flops
    row = {
        "name": name,
        "layout": layout,
        "ac": ac,
        "precision": precision,
        "tokens_per_s_per_gpu": tokens_per_s_per_gpu,
        "median_step_s": step_s,
        "model_flops_per_token": model_flops,
        "achieved_tflops_per_gpu": achieved / 1e12,
        "gpu": gpu,
        "peak": peak.__dict__ if peak else None,
        "mfu_bf16_peak": mfu(tokens_per_s_per_gpu, model_flops, peak.bf16) if peak else None,
        "hfu_bf16_peak": mfu(tokens_per_s_per_gpu, hw_flops, peak.bf16) if peak else None,
        "mfu_fp8_peak": None,
    }
    if precision == "float8" and peak and peak.fp8:
        row["mfu_fp8_peak"] = mfu(tokens_per_s_per_gpu, model_flops, peak.fp8)
    return row


def main() -> None:
    step4, step5, step6 = (
        load("step4_fsdp_vs_ddp.json"),
        load("step5_float8.json"),
        load("step6_profile.json"),
    )
    sizes = step4["sizes"]
    shape, seq, gpus = SHAPES[sizes["model"]], sizes["seq"], step4["gpus"]
    rows = [
        mfu_row(
            r["name"],
            r["layout"],
            r["ac"],
            "bf16",
            shape,
            seq,
            gpus,
            r["tokens_per_s_per_gpu"],
            r["gpu"],
            r["median_step_s"],
        )
        for r in step4["rows"]
    ]
    for key, precision in (("bf16", "bf16"), ("float8", "float8")):
        r = step5["rows"][key]
        rows.append(
            mfu_row(
                f"fsdp-ac_none-{precision} (step 5)",
                "fsdp",
                "none",
                precision,
                shape,
                seq,
                step5["gpus"],
                r["tokens_per_s_per_gpu"],
                r["gpu"],
                r["median_step_s"],
            )
        )
    nccl = step6["nccl"]
    communication = {}
    if nccl:  # None after a CPU dry run of step 6
        communication = {
            "ddp and replicate": comm_time(shape, "ddp", gpus, nccl),
            "fsdp": comm_time(shape, "fsdp", gpus, nccl),
            "fsdp, float8": comm_time(shape, "fsdp", gpus, nccl, float8=True),
        }
    exposed = {
        layout: {
            rank: {
                "span_ms": s["span_ms"],
                "communication_exposed_ms": s["communication_exposed_ms"],
                "idle_ms": s["idle_ms"],
            }
            for rank, s in data["ranks"].items()
        }
        for layout, data in step6["layouts"].items()
    }
    print(f"{'run':<34} {'tokens/s/GPU':>12} {'TFLOP/s':>8} {'MFU':>6} {'HFU':>6}")
    for r in rows:
        m = f"{r['mfu_bf16_peak']:.1%}" if r["mfu_bf16_peak"] is not None else "n/a"
        h = f"{r['hfu_bf16_peak']:.1%}" if r["hfu_bf16_peak"] is not None else "n/a"
        print(
            f"{r['name']:<34} {r['tokens_per_s_per_gpu']:>12,.0f} "
            f"{r['achieved_tflops_per_gpu']:>8.1f} {m:>6} {h:>6}"
        )
    for layout, ops in communication.items():
        for op, c in ops.items():
            print(
                f"{layout:<18} {op:<15} {c['bytes'] / 1e9:6.2f} GB per GPU per step, "
                f"{c['seconds_at_measured_bus_bandwidth'] * 1e3:7.2f} ms at measured bus bandwidth"
            )
    result = {
        "model": sizes["model"],
        "seq": seq,
        "gpus": gpus,
        "flops_rule": "PaLM appendix B: 6 x matmul weights (block matrices and output head) + "
        "12 x layers x heads x head_dim x seq per token; HFU adds one forward pass of the "
        "blocks for full activation checkpointing",
        "rows": rows,
        "communication": communication,
        "exposed_from_step6": exposed,
    }
    path = write_result(OUT / "step7_mfu.json", result)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
