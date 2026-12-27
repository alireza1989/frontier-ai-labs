# Same as solution/step4.py: nothing to write in this file.
"""Step 4: the cost model. TPOT against batch size, and dollars per million tokens.

Run with ./run.sh step4 (about 75 seconds on an M1 Pro, after step 3's download). Writes
step4_cost_model.json and a figure.

Part A predicts, for Qwen3-8B on an H100, TPOT and cost per million tokens against batch
size. There is no H100 here, so these are predictions that Tier 1 step 8 will compare with
vLLM and SGLang. They are written to the result file before any such measurement exists.

Part B checks the same model on hardware I do have: decode on the M1 Pro with mlx-lm's batch
generator and a 4-bit Qwen3-1.7B. It predicts TPOT at batch sizes 1 to 32 in four stages: from
the chip's spec (bandwidth from Apple's announcement, matmul peak measured here, the share
of bandwidth a copy kernel reached in lab 01), then with one parameter fitted at batch 1, a
second at batch 4 and a third at batch 32. Batches 2, 8 and 16 are fitted to nothing, so they
are the test, though all three lie between fitted batches, so it is interpolation.
A timing of single 4-bit matmuls (`kernel_probe`) is recorded as the reason for the
second parameter. The brief's success criterion is a prediction within 25% across batch sizes.
"""

from __future__ import annotations

import os
import statistics as st
from dataclasses import replace

from flab import plot, results_dir, write_result

from .costmodel import (
    bound,
    input_cost_per_million,
    max_batch,
    output_cost_per_million,
    request_cost,
    tpot,
)
from .roofline import H100, QWEN3_1_7B_4BIT, QWEN3_8B, Hardware, StepWork, step_bytes, step_flops
from .serving import MODEL_REPO, MODEL_REVISION, model_path

SMALL = os.environ.get("FLAB_SMALL") == "1"
OUT = results_dir(__package__)
GPU_PRICE = 3.00  # dollars per GPU-hour: an example, not a quote. Put the price you pay.
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
CONTEXTS = (1000, 8000)
MAC_BATCHES = [1, 2, 4, 8] if SMALL else [1, 2, 4, 8, 16, 32]
MAC_REPEATS = 1 if SMALL else 3
MAC_PROMPT, MAC_STEPS = 256, (16 if SMALL else 48)
MAC_CONTEXT = MAC_PROMPT + MAC_STEPS // 2


def part_a() -> dict:
    fp8 = replace(QWEN3_8B, weight_bytes=1.0)
    out: dict = {"price_per_hour_usd": GPU_PRICE, "price_note": "an example price, not a quote"}
    for name, model in (("bf16", QWEN3_8B), ("fp8 weights", fp8)):
        per_ctx = {}
        for ctx in CONTEXTS:
            fit = max_batch(model, H100, ctx)
            rows = []
            for b in BATCHES:
                if b > fit:
                    continue
                rows.append(
                    {
                        "batch": b,
                        "tpot_ms": tpot(model, H100, b, ctx) * 1000,
                        "bound": bound(model, H100, b, ctx),
                        "usd_per_million_output_tokens": output_cost_per_million(
                            model, H100, GPU_PRICE, b, ctx
                        ),
                    }
                )
            per_ctx[str(ctx)] = {"max_batch_that_fits": fit, "rows": rows}
        out[name] = per_ctx
    out["input_usd_per_million_tokens"] = {
        f"hit_rate_{h}": input_cost_per_million(QWEN3_8B, H100, GPU_PRICE, 4000, h)
        for h in (0.0, 0.9)
    }
    out["agent_request_usd"] = {
        f"hit_rate_{h}": request_cost(QWEN3_8B, H100, GPU_PRICE, 6000, 150, 32, h)
        for h in (0.0, 0.9)
    }
    out["agent_request_note"] = "6,000 prompt tokens, 150 output tokens, batch 32"
    for name, per_ctx in out.items():
        if name in ("bf16", "fp8 weights"):
            for ctx, d in per_ctx.items():
                print(f"{name}, context {ctx}: fits {d['max_batch_that_fits']} sequences")
                for r in d["rows"]:
                    print(
                        f"  batch {r['batch']:4}  TPOT {r['tpot_ms']:7.2f} ms  {r['bound']:7}  "
                        f"${r['usd_per_million_output_tokens']:.3f} per M output tokens"
                    )
    print(
        "input $/M tokens:",
        out["input_usd_per_million_tokens"],
        " agent request $:",
        out["agent_request_usd"],
    )
    return out


def predict(hw: Hardware, batches) -> dict[int, float]:
    return {b: tpot(QWEN3_1_7B_4BIT, hw, b, MAC_CONTEXT) for b in batches}


def fit_mbu(hw: Hardware, measured: float) -> Hardware:
    """The share of bandwidth that explains the batch-1 step, with no overhead term. At batch 1
    the step is memory-bound, so this is a measurement of how fast the chip really reads weights."""
    work = StepWork(decode=[MAC_CONTEXT])
    return replace(
        hw, mbu=step_bytes(QWEN3_1_7B_4BIT, work) / (hw.bandwidth * measured), overhead_s=0.0
    )


def fit_mbu_batched(hw: Hardware, batch: int, measured: float) -> Hardware:
    """The share of bandwidth for steps with more than one row, from a batch where the step is
    still memory-bound. 4-bit matmuls on this chip read weights more slowly from the second row
    on (see `kernel_probe`), which the roofline would otherwise miss."""
    work = StepWork(decode=[MAC_CONTEXT] * batch)
    return replace(hw, mbu_batched=step_bytes(QWEN3_1_7B_4BIT, work) / (hw.bandwidth * measured))


def fit_mfu(hw: Hardware, batch: int, measured: float) -> Hardware:
    """The share of the matmul peak that explains a step that is compute-bound at `batch`."""
    work = StepWork(decode=[MAC_CONTEXT] * batch)
    return replace(hw, mfu=step_flops(QWEN3_1_7B_4BIT, work) / (hw.peak_flops * measured))


def part_b() -> dict:
    import mlx.core as mx
    from mlx_lm import load

    from .mac_decode import kernel_probe, matmul_peak_flops, measure_tpot

    peak = matmul_peak_flops()
    print(f"measured float16 matmul peak: {peak / 1e12:.2f} TFLOP/s")
    model, tokenizer = load(model_path())
    mac = Hardware(
        name="Apple M1 Pro, 16-core GPU",
        peak_flops=peak,
        bandwidth=200e9,  # Apple's announcement: 200 GB/s. Source in labs/01-gpu's step 4 result.
        memory_bytes=16 * 2**30,
        mfu=1.0,  # peak_flops is already a measured matmul rate
        mbu=0.82,  # the best copy kernel in lab 01's step 4 reached 82% of 200 GB/s
        overhead_s=0.0,
    )
    measured: dict[int, list[float]] = {b: [] for b in MAC_BATCHES}
    for rep in range(MAC_REPEATS):
        for b in MAC_BATCHES:
            t = measure_tpot(model, tokenizer, b, MAC_PROMPT, MAC_STEPS)
            measured[b].append(t)
            print(f"  repeat {rep + 1} batch {b:3}: TPOT {t * 1000:7.2f} ms", flush=True)
            mx.clear_cache()
    med = {b: st.median(v) for b, v in measured.items()}
    first, last = MAC_BATCHES[0], MAC_BATCHES[-1]
    mid = 4  # a batch on the plateau where the step is still limited by reading weights
    fitted = (first, mid, last)

    stages = {"from the spec": mac}
    stage1 = fit_mbu(mac, med[first])
    stages[f"1. fit bandwidth share at batch {first}"] = stage1
    stage2 = fit_mbu_batched(stage1, mid, med[mid])
    stages[f"2. also fit bandwidth share for batch above 1, at batch {mid}"] = stage2
    stages[f"3. also fit matmul share at batch {last}"] = fit_mfu(stage2, last, med[last])
    probe = kernel_probe()
    for name, v in probe.items():
        print(
            f"  4-bit matmul, {name}: "
            + ", ".join(f"{m} rows {r['microseconds']:.0f} us" for m, r in v["rows"].items())
        )
    out = {
        "model": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "context_tokens": MAC_CONTEXT,
        "measured_matmul_peak_tflops": peak / 1e12,
        "batches": MAC_BATCHES,
        "measured_tpot_ms": {
            str(b): {"median": med[b] * 1000, "min": min(v) * 1000, "max": max(v) * 1000}
            for b, v in measured.items()
        },
        "kernel_probe": probe,
        "fitted_batches": list(fitted),
        "stages": {},
    }
    for name, hw in stages.items():
        pred = predict(hw, MAC_BATCHES)
        errors = {b: pred[b] / med[b] - 1 for b in MAC_BATCHES}
        out["stages"][name] = {
            "mbu": hw.mbu,
            "mbu_batched": hw.mbu_batched,
            "mfu": hw.mfu,
            "predicted_tpot_ms": {str(b): pred[b] * 1000 for b in MAC_BATCHES},
            "error": {str(b): errors[b] for b in MAC_BATCHES},
            "worst_abs_error_all_batches": max(abs(e) for e in errors.values()),
            "worst_abs_error_unfitted_batches": max(
                abs(errors[b]) for b in MAC_BATCHES if b not in fitted
            ),
        }
        print(f"{name}: mbu {hw.mbu:.2f} mbu_batched {hw.mbu_batched} mfu {hw.mfu:.3f}")
        for b in MAC_BATCHES:
            print(
                f"  batch {b:3}: predicted {pred[b] * 1000:7.2f} ms, "
                f"measured {med[b] * 1000:7.2f} ms, error {errors[b]:+.0%}"
            )
    return out


def draw(b: dict, a: dict, path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 2, figsize=(10, 3.9))
    ax = axes[0]
    xs = b["batches"]
    ax.plot(
        xs,
        [b["measured_tpot_ms"][str(x)]["median"] for x in xs],
        "o",
        color=plot.INK,
        label="measured (median of repeats)",
    )
    for color, (name, s) in zip(plot.COLORS, b["stages"].items(), strict=False):
        ax.plot(xs, [s["predicted_tpot_ms"][str(x)] for x in xs], color=color, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("TPOT (ms)")
    ax.set_title("Qwen3-1.7B 4-bit on the M1 Pro", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[1]
    for color, ctx in zip(plot.COLORS, CONTEXTS, strict=False):
        rows = a["bf16"][str(ctx)]["rows"]
        ax.plot(
            [r["batch"] for r in rows],
            [r["usd_per_million_output_tokens"] for r in rows],
            marker="o",
            color=color,
            label=f"context {ctx}",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("$ per million output tokens")
    ax.set_title(f"Qwen3-8B on an H100 at ${GPU_PRICE:.2f}/h (prediction)", fontsize=10)
    ax.legend()
    plot.save(fig, path)


def main() -> None:
    print("Part A: predictions for Qwen3-8B on an H100")
    a = part_a()
    print("Part B: the model against this Mac")
    b = part_b()
    draw(b, a, OUT / "step4_cost_model.png")
    path = write_result(
        OUT / "step4_cost_model.json",
        {
            "h100_prediction": a,
            "h100_assumptions": {
                "hardware": vars(H100),
                "note": "datasheet peaks; mfu, mbu and overhead are assumptions until Tier 1",
            },
            "mac_check": b,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
