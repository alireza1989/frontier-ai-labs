"""Step 4: DDP against FSDP2, with and without activation checkpointing.

Run on a node with 2 to 4 GPUs: ./run.sh step4. Writes step4_fsdp_vs_ddp.json and .png.

Six short runs of the same job, the Llama-3.2-1B-shaped model on 2,048-token sequences,
4 per GPU, in bfloat16 with torch.compile: three layouts (ddp, replicate, fsdp; see
parallel.py) each with no activation checkpointing and with full checkpointing. Each run
takes 30 steps and measures the last 20: tokens per second and the peak memory of each GPU.

The course's check: FSDP2 should need less memory per GPU than DDP at the same batch, and
checkpointing should cut it further, at some cost in tokens per second. The lab's first
success criterion is checked here too: step 1's memory calculator should land within 15%
of the measured peak.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import memory
from .llama import SHAPES
from .runs import SIZES, SMALL, add_device_args, launch, processes

OUT = results_dir(__package__)
LAYOUT_ORDER = ("ddp", "replicate", "fsdp")
CALCULATOR_TOLERANCE = 0.15  # the lab's success criterion: within 15% of measured peak
LOGIT_BYTES_PER_VALUE = 10  # bf16 logits (2) + their float32 copy (4) + float32 log-softmax (4)


def run_name(layout: str, ac: str, precision: str = "bf16", seed: int = 0) -> str:
    name = f"{layout}-ac_{ac}-{precision}"
    return name if seed == 0 else f"{name}-seed{seed}"


def predicted_peak_bytes(
    shape: memory.ModelShape, layout: str, ac: str, gpus: int, micro_batch: int, seq: int
) -> dict[str, float]:
    """Step 1's calculator for one run of this step, part by part, in bytes per GPU.

    - static: memory.static_bytes for 16 bytes per parameter, with layout "fsdp" as
      ZeRO-3 over `gpus` GPUs and "ddp" and "replicate" as plain data parallelism.
    - activations: memory.activation_bytes, with selective recomputation for ac "none"
      (FlashAttention keeps no attention scores, which is what "selective" leaves out) and
      full recomputation for ac "full", plus one block's activations for "full", since the
      backward pass recomputes and holds one block at a time.
    - logits: micro_batch x seq x vocab x LOGIT_BYTES_PER_VALUE, which step 1 left out.

    Return a dict with "static", "activations", "logits", "calculator" (static +
    activations, step 1's total) and "total" (all three).
    """
    # BEGIN SOLUTION
    if layout == "fsdp":
        lay = memory.Layout("fsdp", dp=gpus, zero=3)
    else:
        lay = memory.Layout(layout, dp=gpus)
    static = sum(memory.static_bytes(shape, lay).values())
    if ac == "full":
        acts = memory.activation_bytes(shape, seq, micro_batch, recompute="full")
        acts += (
            memory.activation_bytes(shape, seq, micro_batch, recompute="selective") / shape.layers
        )
    else:
        acts = memory.activation_bytes(shape, seq, micro_batch, recompute="selective")
    logits = micro_batch * seq * shape.vocab * LOGIT_BYTES_PER_VALUE
    return {
        "static": static,
        "activations": acts,
        "logits": logits,
        "calculator": static + acts,
        "total": static + acts + logits,
    }
    # END SOLUTION


def check_rows(rows: list[dict]) -> list[dict]:
    """The course's checks and the calculator criterion, on the measured rows."""
    by = {(r["layout"], r["ac"]): r for r in rows}
    checks = []
    for ac in ("none", "full"):
        f = by[("fsdp", ac)]["peak_allocated_gb"]
        for other in ("ddp", "replicate"):
            o = by[(other, ac)]["peak_allocated_gb"]
            checks.append(
                {
                    "check": f"fsdp needs less memory per GPU than {other} (ac {ac})",
                    "passed": f < o,
                    "detail": f"{f:.2f} GB against {o:.2f} GB",
                }
            )
    for layout in LAYOUT_ORDER:
        none, full = by[(layout, "none")], by[(layout, "full")]
        checks.append(
            {
                "check": f"checkpointing cuts peak memory ({layout})",
                "passed": full["peak_allocated_gb"] < none["peak_allocated_gb"],
                "detail": f"{full['peak_allocated_gb']:.2f} GB against "
                f"{none['peak_allocated_gb']:.2f} GB",
            }
        )
        checks.append(
            {
                "check": f"checkpointing costs tokens per second ({layout})",
                "passed": full["tokens_per_s_per_gpu"] < none["tokens_per_s_per_gpu"],
                "detail": f"{full['tokens_per_s_per_gpu']:,.0f} against "
                f"{none['tokens_per_s_per_gpu']:,.0f} tokens/s per GPU",
            }
        )
    for r in rows:
        ratio = r["peak_allocated_gb"] / (r["predicted"]["total"] / 1e9)
        checks.append(
            {
                "check": f"calculator plus logits within 15% of measured peak ({r['name']})",
                "passed": abs(ratio - 1) <= CALCULATOR_TOLERANCE,
                "detail": f"measured / predicted = {ratio:.3f}",
            }
        )
    return checks


def plot(rows: list[dict], path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    labels = [f"{r['layout']}\n{'checkpointed' if r['ac'] == 'full' else 'no AC'}" for r in rows]
    x = range(len(rows))
    ax1.bar(x, [r["peak_allocated_gb"] for r in rows], color=fplot.COLORS[0], label="measured")
    ax1.scatter(
        x,
        [r["predicted"]["total"] / 1e9 for r in rows],
        color=fplot.INK,
        marker="_",
        s=400,
        label="calculator + logits",
        zorder=3,
    )
    ax1.set_xticks(list(x), labels, fontsize=8)
    ax1.set_ylabel("peak memory allocated per GPU (GB)")
    ax1.set_title("Peak memory")
    ax1.legend()
    ax2.bar(x, [r["tokens_per_s_per_gpu"] for r in rows], color=fplot.COLORS[1])
    ax2.set_xticks(list(x), labels, fontsize=8)
    ax2.set_ylabel("tokens per second per GPU")
    ax2.set_title("Throughput")
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_args(parser)
    args = parser.parse_args()
    gpus, device = processes(args, "step 4")
    s = SIZES
    shape = SHAPES[s.model]
    rows = []
    for layout in LAYOUT_ORDER:
        for ac in ("none", "full"):
            name = run_name(layout, ac)
            rec = launch(
                __package__,
                name,
                gpus,
                model=s.model,
                seq=s.seq,
                micro_batch=s.micro_batch,
                layout=layout,
                ac=ac,
                steps=s.steps,
                measure_from=s.measure_from,
                **device,
            )
            rows.append(
                {
                    "name": name,
                    "layout": layout,
                    "ac": ac,
                    "tokens_per_s_per_gpu": rec["tokens_per_s_per_gpu"],
                    "tokens_per_s": rec["tokens_per_s"],
                    "median_step_s": rec["median_step_s"],
                    "timed_steps": rec["timed_steps"],
                    "peak_allocated_gb": max(rec["peak_allocated_bytes"]) / 1e9,
                    "peak_reserved_gb": max(rec["peak_reserved_bytes"]) / 1e9,
                    "peak_allocated_gb_per_rank": [b / 1e9 for b in rec["peak_allocated_bytes"]],
                    "first_loss": rec["train_loss"][0],
                    "last_loss": rec["train_loss"][-1],
                    "predicted": predicted_peak_bytes(
                        shape, layout, ac, gpus, s.micro_batch, s.seq
                    ),
                    "gpu": rec["gpu"],
                    "record": rec,
                }
            )

    checks = check_rows(rows)
    print(f"\n{'run':<24} {'tokens/s/GPU':>13} {'peak GB':>8} {'predicted':>10}")
    for r in rows:
        print(
            f"{r['name']:<24} {r['tokens_per_s_per_gpu']:>13,.0f} {r['peak_allocated_gb']:>8.2f} "
            f"{r['predicted']['total'] / 1e9:>10.2f}"
        )
    for c in checks:
        print(f"[{'pass' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    result = {
        "small": SMALL,
        "gpus": gpus,
        "device": args.device,
        "sizes": s.__dict__,
        "model_parameters": memory.param_count(shape),
        "rows": rows,
        "checks": checks,
        "notes": "peak_allocated_gb is torch.cuda.max_memory_allocated over the measured steps, "
        "the largest over the ranks; GB are 10^9 bytes. tokens_per_s is from the median "
        "step time over the measured steps.",
    }
    path = write_result(OUT / "step4_fsdp_vs_ddp.json", result)
    plot(rows, OUT / "step4_fsdp_vs_ddp.png")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
