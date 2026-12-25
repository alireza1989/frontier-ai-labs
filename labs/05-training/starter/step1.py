# Same as solution/step1.py: nothing to write in this file.
"""Step 1: training memory per GPU for 1B, 8B and 70B models under six layouts.

Run with ./run.sh step1. Prints the tables, checks the course's numbers and the
playbook's charts, and writes step1_memory.json and step1_memory_per_gpu.png.
"""

from __future__ import annotations

import sys

from flab import plot, results_dir, write_result

from . import memory
from .memory import GB, LAYOUTS, MIXED_ADAMW, MODELS, GiB, Layout, Recipe
from .playbook_figures import CASES, SOURCE

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)

SEQ = 4096  # tokens per sequence for the main table
MICRO_BATCH = 1
GPU_GB = 80  # an H100 or A100 with 80 GB, for the chart
PLAYBOOK_TOLERANCE = 0.01  # the playbook rounds 8B to "15 GiB" of weights, 0.3% off


def table_rows() -> list[dict]:
    rows = []
    for m in MODELS:
        for layout in LAYOUTS:
            mem = memory.memory_per_gpu(m, layout, SEQ, MICRO_BATCH, "selective")
            acts = {
                r: memory.activation_bytes(m, SEQ, MICRO_BATCH, layout.tp, layout.sp, r)
                for r in memory.RECOMPUTE
            }
            rows.append(
                {
                    "model": m.name,
                    "params": memory.param_count(m),
                    "layout": layout.name,
                    "gpus": layout.gpus,
                    "weights_gb": mem.weights / GB,
                    "gradients_gb": mem.gradients / GB,
                    "optimizer_gb": mem.optimizer / GB,
                    "static_gb": mem.static / GB,
                    "activations_gb": {r: b / GB for r, b in acts.items()},
                    "total_gb_selective": mem.total / GB,
                }
            )
    return rows


def print_tables(rows: list[dict]) -> None:
    print(
        f"Memory per GPU in GB (10^9 bytes), mixed-precision AdamW "
        f"({MIXED_ADAMW.bytes_per_param} bytes per parameter), {SEQ}-token sequences, "
        f"micro-batch {MICRO_BATCH}, 8 GPUs."
    )
    print("Total uses selective recomputation; the last three columns are activations alone.\n")
    head = (
        f"{'model':14} {'layout':10} {'weights':>8} {'grads':>8} {'optim':>8} "
        f"{'total':>8} | {'act none':>9} {'selective':>9} {'full':>7}"
    )
    print(head)
    for r in rows:
        a = r["activations_gb"]
        print(
            f"{r['model']:14} {r['layout']:10} {r['weights_gb']:8.1f} {r['gradients_gb']:8.1f} "
            f"{r['optimizer_gb']:8.1f} {r['total_gb_selective']:8.1f} | "
            f"{a['none']:9.1f} {a['selective']:9.1f} {a['full']:7.2f}"
        )


def course_check() -> dict:
    """With mixed-precision AdamW, DDP needs about 16 bytes per parameter, so 8B is
    about 128 GB per GPU under DDP and about 16 GB under ZeRO-3 on 8 GPUs."""
    m = memory.LLAMA_8B
    ddp = memory.memory_per_gpu(m, Layout("DDP", dp=8), SEQ).static / GB
    zero3 = memory.memory_per_gpu(m, Layout("ZeRO-3", dp=8, zero=3), SEQ).static / GB
    check = {
        "bytes_per_param": MIXED_ADAMW.bytes_per_param,
        "llama_8b_ddp_gb": ddp,
        "llama_8b_zero3_dp8_gb": zero3,
        "expected": {"bytes_per_param": 16, "ddp_gb": 128, "zero3_gb": 16},
    }
    # "About" 128 and 16 GB: the model has 8.03B parameters, not exactly 8B.
    check["passed"] = (
        MIXED_ADAMW.bytes_per_param == 16
        and abs(ddp / 128 - 1) < 0.02
        and abs(zero3 / 16 - 1) < 0.02
    )
    return check


def playbook_check() -> dict:
    """Recompute every bar of four playbook charts with the charts' own assumptions."""
    chart_recipe = Recipe(master_bytes=0)  # the charts leave out the FP32 master copy
    by_name = {m.name: m for m in MODELS}
    worst, cases = 0.0, []
    for chart, panel, model, settings, seqs, bars in CASES:
        m = by_name[model]
        layout = Layout(panel, **settings)
        static = memory.static_bytes(m, layout, chart_recipe)
        diffs = {}
        for part in ("weights", "gradients", "optimizer"):
            diffs[part] = static[part] / GiB / bars[part] - 1
        for seq, expected in zip(seqs, bars["activations"], strict=True):
            got = memory.activation_bytes(m, seq, 1, layout.tp, layout.sp, "selective") / GiB
            diffs[f"activations_{seq}"] = got / expected - 1
        case_worst = max(abs(d) for d in diffs.values())
        worst = max(worst, case_worst)
        cases.append(
            {
                "chart": chart,
                "panel": panel,
                "model": model,
                "max_rel_diff": case_worst,
                "rel_diff": diffs,
            }
        )
    return {
        "source": SOURCE,
        "assumptions": "micro-batch 1, selective recomputation, 12 bytes per parameter, GiB",
        "cases": cases,
        "max_rel_diff": worst,
        "tolerance": PLAYBOOK_TOLERANCE,
        "passed": worst <= PLAYBOOK_TOLERANCE,
    }


def draw(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    parts = [
        ("weights_gb", "Weights"),
        ("gradients_gb", "Gradients"),
        ("optimizer_gb", "Optimizer state"),
        ("activations", "Activations (selective)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, m in zip(axes, MODELS, strict=True):
        model_rows = [r for r in rows if r["model"] == m.name]
        names = [r["layout"] for r in model_rows]
        bottom = [0.0] * len(model_rows)
        for color, (key, label) in zip(plot.COLORS, parts, strict=False):
            values = [
                r["activations_gb"]["selective"] if key == "activations" else r[key]
                for r in model_rows
            ]
            ax.bar(names, values, bottom=bottom, color=color, label=label, width=0.7)
            bottom = [b + v for b, v in zip(bottom, values, strict=True)]
        for x, total in enumerate(bottom):
            ax.annotate(
                f"{total:.0f}",
                (x, total),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
                color=plot.INK,
            )
        if max(bottom) > GPU_GB:
            ax.axhline(GPU_GB, color=plot.INK_SECONDARY, linewidth=1, linestyle="--")
            # Label the line just outside the plot's right edge, clear of the bars.
            ax.annotate(
                f"{GPU_GB} GB\nGPU",
                (1.0, GPU_GB),
                xycoords=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=8,
                color=plot.INK_SECONDARY,
                xytext=(3, 0),
                textcoords="offset points",
            )
        ax.set_title(f"{m.name}")
        ax.set_ylabel("GB per GPU")
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_ylim(0, max(bottom) * 1.12)
    axes[0].legend(loc="upper right")
    fig.suptitle(
        f"Training memory per GPU on 8 GPUs: mixed-precision AdamW, {SEQ}-token sequences, "
        f"micro-batch {MICRO_BATCH}",
        x=0.01,
        ha="left",
        fontsize=11,
        color=plot.INK,
    )
    fig.tight_layout()
    path = plot.save(fig, OUT / "step1_memory_per_gpu.png")
    print(f"Wrote {path}")


def main() -> int:
    rows = table_rows()
    print_tables(rows)

    course = course_check()
    verdict = "passed" if course["passed"] else "FAILED"
    print(
        f"\nCourse check {verdict}: {course['bytes_per_param']} bytes per parameter; Llama-3.1-8B "
        f"needs {course['llama_8b_ddp_gb']:.1f} GB per GPU under DDP and "
        f"{course['llama_8b_zero3_dp8_gb']:.1f} GB under ZeRO-3 on 8 GPUs, before activations "
        "(the course says about 128 and 16)."
    )

    playbook = playbook_check()
    verdict = "passed" if playbook["passed"] else "FAILED"
    print(
        f"Playbook check {verdict}: {len(playbook['cases'])} chart panels, every bar within "
        f"{playbook['max_rel_diff']:.2%} of the playbook's value (tolerance "
        f"{PLAYBOOK_TOLERANCE:.0%}), using the charts' assumptions: {playbook['assumptions']}."
    )
    for case in playbook["cases"]:
        print(f"   {case['chart']:32} {case['panel']:16} max difference {case['max_rel_diff']:.3%}")

    draw(rows)
    path = write_result(
        OUT / "step1_memory.json",
        {
            "step": "step1",
            "settings": {
                "seq": SEQ,
                "micro_batch": MICRO_BATCH,
                "recipe": {
                    "weight_bytes": MIXED_ADAMW.weight_bytes,
                    "grad_bytes": MIXED_ADAMW.grad_bytes,
                    "master_bytes": MIXED_ADAMW.master_bytes,
                    "moment_bytes": MIXED_ADAMW.moment_bytes,
                },
                "unit": "GB = 10^9 bytes",
            },
            "rows": rows,
            "check_course": course,
            "check_playbook": playbook,
        },
    )
    print(f"Wrote {path}")
    return 0 if course["passed"] and playbook["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
