# Same as solution/step2.py: nothing to write in this file.
"""Step 2: KV memory against context length, and 128k-token sessions per 80 GB GPU.

Run with ./run.sh step2. Writes step2_capacity.json and step2_kv_vs_context.png.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flab import plot, results_dir, write_result

from . import capacity, kv_calc
from .capacity import GB, GiB
from .hub import MODELS, GatedModel, load_config, param_count

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)

SESSION_TOKENS = 128 * 1024  # "128k" means 131,072 tokens
GPU_BYTES = 80 * GB
CONTEXTS = np.unique(np.geomspace(4 * 1024, 1024 * 1024, 33).round().astype(int))


def short(repo: str) -> str:
    return repo.split("/")[1]


def draw(curves: list[dict], path: Path) -> None:
    """Log-log chart of KV memory per sequence, one line per model, labelled at its end."""
    plot.use_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ends = []
    for color, c in zip(plot.COLORS, curves, strict=False):
        x, y = np.array(c["tokens"]), np.array(c["gib"])
        limit = c["max_context"] or x[-1]
        inside = x <= limit
        ax.plot(x[inside], y[inside], color=color, linewidth=2)
        # Beyond the config's max context, draw the line dotted.
        tail = x >= x[inside][-1]
        ax.plot(x[tail], y[tail], color=color, linewidth=2, linestyle=(0, (1, 2)))
        ends.append([math.log10(y[-1]), c["label"], color])

    # Direct labels at the right end, nudged apart so they don't overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.11)
    for logy, label, _ in ends:
        ax.annotate(
            label,
            (CONTEXTS[-1], 10**logy),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=plot.INK,
        )

    gpu_gib = GPU_BYTES / GiB
    ax.axhline(gpu_gib, color=plot.INK_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate(
        f"all of one 80 GB GPU ({gpu_gib:.1f} GiB)",
        (CONTEXTS[0], gpu_gib),
        xytext=(6, 4),
        textcoords="offset points",
        fontsize=8,
        color=plot.INK_SECONDARY,
    )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [4, 16, 64, 128, 256, 1024]
    ax.set_xticks([t * 1024 for t in ticks], [f"{t}k" if t < 1024 else "1M" for t in ticks])
    ax.set_xlim(CONTEXTS[0], CONTEXTS[-1])
    ax.set_xlabel("Context length (tokens, 1k = 1,024)")
    ax.set_ylabel("KV cache per sequence (GiB, log scale)")
    ax.set_title("KV cache for one sequence, BF16")
    fig.text(
        0.125,
        -0.04,
        "Hybrid models include their fixed linear-attention state. "
        "Dotted: longer than the context the model's config allows.",
        fontsize=8,
        color=plot.INK_SECONDARY,
    )
    plot.save(fig, path)


def main() -> int:
    curves, rows, skipped = [], [], []
    for repo, revision in MODELS:
        try:
            cfg = load_config(repo, revision)
        except GatedModel as err:
            print(f"Skipped: {err}\n")
            skipped.append({"model": repo, "reason": str(err)})
            continue
        spec = kv_calc.kv_spec(cfg, repo)
        params = param_count(repo, revision)
        curves.append(
            {
                "label": short(repo),
                "max_context": spec.max_context,
                "tokens": CONTEXTS.tolist(),
                "gib": [capacity.kv_bytes(spec, int(t)) / GiB for t in CONTEXTS],
            }
        )
        rows.append(
            {
                "model": repo,
                "params": params,
                "weights_bf16_bytes": params * 2,
                "kv_bytes_per_session_bf16": capacity.kv_bytes(spec, SESSION_TOKENS, 2),
                "kv_bytes_per_session_fp8": capacity.kv_bytes(spec, SESSION_TOKENS, 1),
                "sessions_bf16_weights_bf16_cache": capacity.sessions_per_gpu(
                    spec, params, SESSION_TOKENS, GPU_BYTES, cache_bytes=2, weight_bytes=2
                ),
                "sessions_bf16_weights_fp8_cache": capacity.sessions_per_gpu(
                    spec, params, SESSION_TOKENS, GPU_BYTES, cache_bytes=1, weight_bytes=2
                ),
                "sessions_fp8_weights_fp8_cache": capacity.sessions_per_gpu(
                    spec, params, SESSION_TOKENS, GPU_BYTES, cache_bytes=1, weight_bytes=1
                ),
            }
        )

    print(
        f"128k-token sessions ({SESSION_TOKENS:,} tokens) on one 80 GB GPU "
        f"({GPU_BYTES:,} bytes), after the weights, with no runtime overhead.\n"
    )
    print(
        f"{'model':34} {'params':>8} {'weights BF16':>13} {'KV BF16':>9} {'KV FP8':>9} "
        f"{'sessions: BF16 w, BF16 KV':>26} {'BF16 w, FP8 KV':>15} {'FP8 w, FP8 KV':>14}"
    )
    for r in rows:
        print(
            f"{short(r['model']):34} {r['params'] / 1e9:>7.2f}B "
            f"{r['weights_bf16_bytes'] / GB:>10.1f} GB "
            f"{r['kv_bytes_per_session_bf16'] / GiB:>5.2f} GiB "
            f"{r['kv_bytes_per_session_fp8'] / GiB:>5.2f} GiB "
            f"{r['sessions_bf16_weights_bf16_cache']:>26} "
            f"{r['sessions_bf16_weights_fp8_cache']:>15} "
            f"{r['sessions_fp8_weights_fp8_cache']:>14}"
        )
    print("\nKV includes the fixed linear-attention state of the hybrids. 0 sessions means not")
    print("even one session fits: here, because the weights alone are bigger than the GPU.")

    # The course's check: about 18 GiB of BF16 cache per 128k session, about 16 GB of
    # weights, so roughly three sessions, and about twice that with an FP8 cache.
    qwen = next((r for r in rows if r["model"] == "Qwen/Qwen3-8B"), None)
    check = None
    if qwen is not None:
        check = {
            "kv_gib_per_session_bf16": qwen["kv_bytes_per_session_bf16"] / GiB,
            "weights_gb_bf16": qwen["weights_bf16_bytes"] / GB,
            "sessions_bf16_cache": qwen["sessions_bf16_weights_bf16_cache"],
            "sessions_fp8_cache": qwen["sessions_bf16_weights_fp8_cache"],
        }
        check["passed"] = (
            abs(check["kv_gib_per_session_bf16"] - 18) <= 0.5
            and abs(check["weights_gb_bf16"] - 16) <= 1
            and check["sessions_bf16_cache"] == 3
            and abs(check["sessions_fp8_cache"] - 2 * check["sessions_bf16_cache"]) <= 1
        )
        print(
            f"\nCheck {'passed' if check['passed'] else 'FAILED'}: Qwen3-8B needs "
            f"{check['kv_gib_per_session_bf16']:.2f} GiB of BF16 cache per 128k session, "
            f"its BF16 weights take {check['weights_gb_bf16']:.2f} GB, so "
            f"{check['sessions_bf16_cache']} sessions fit with a BF16 cache and "
            f"{check['sessions_fp8_cache']} with FP8 (the course: about 18 GiB, about "
            "16 GB, roughly three, about twice that)."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    draw(curves, OUT / "step2_kv_vs_context.png")
    path = write_result(
        OUT / "step2_capacity.json",
        {
            "step": "step2",
            "session_tokens": SESSION_TOKENS,
            "gpu_bytes": GPU_BYTES,
            "models": rows,
            "curves": curves,
            "skipped": skipped,
            "check_qwen3_8b": check,
        },
    )
    print(f"Wrote {path} and {OUT / 'step2_kv_vs_context.png'}")
    return 0 if check is not None and check["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
