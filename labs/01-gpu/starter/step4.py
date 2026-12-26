# Same as solution/step4.py: nothing to write in this file.
"""Step 4: achieved memory bandwidth of the step 3 kernels, over a range of sizes.

Run with ./run.sh step4 on a Mac with Apple silicon (a minute or two). Writes
results/step4_bandwidth.json and .png.

Achieved bandwidth is the least number of bytes the operation must move (bandwidth.py)
divided by the time of one call, and the share of the chip's published peak is that over
200 GB/s. Each call is timed with `mx.eval` inside the timer, since MLX is lazy.

Two things keep the numbers honest:
- An array that fits in the chip's last-level cache (reported to be about 24 MB on the
  M1 Pro; Apple doesn't publish it) would be read from cache, not from memory, and could
  appear to beat the peak. So each size gets enough different input arrays that together
  they are far bigger than the cache, and the calls take them in turn.
- A plain copy kernel runs at every size as well. It does no arithmetic, so what it
  reaches is the most any kernel doing this much memory traffic can hope for.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

import mlx.core as mx

from flab import plot, results_dir, seed_everything, time_fn, write_result

from . import metal_kernels as mk
from .bandwidth import (
    M1_PRO_PEAK_GBS,
    achieved_gbs,
    min_bytes_copy,
    min_bytes_rmsnorm,
    min_bytes_swiglu,
    percent_of_peak,
    unfused_rmsnorm_bytes,
)

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

D = 4096  # row length of the RMSNorm inputs (Llama-3-8B and Qwen3-8B use 4096)
EPS = 1e-5
SEED = 0
# Sizes are the number of bf16 values in each input array.
LOG2_SIZES = [18, 20, 22, 24] if SMALL else [18, 20, 22, 23, 24, 25, 26, 27, 28]
# The unfused versions allocate float32 intermediates (twice the bytes per value, several
# of them at once), so they stop one size earlier to stay well inside 16 GB.
UNFUSED_MAX_LOG2 = 24 if SMALL else 27
CACHE_BUSTING_BYTES = 256 * 2**20  # distinct inputs per size add up to at least this
MAX_COPIES = 512
REPEATS = 5 if SMALL else 25


def gpu_cores() -> int | None:
    """The GPU core count from macOS's system_profiler, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"Total Number of Cores:\s*(\d+)", out)
    return int(found.group(1)) if found else None


def make_inputs(n: int, count: int, arrays_per_call: int):
    """`count` sets of `arrays_per_call` random bf16 arrays of n values, all evaluated."""
    sets = [
        tuple(mx.random.normal((n,)).astype(mx.bfloat16) for _ in range(arrays_per_call))
        for _ in range(count)
    ]
    mx.eval(sets)
    return sets


def kernels(d: int, weight: mx.array, compiled_rms, compiled_swiglu):
    """name -> (function of one input set, minimum bytes, arrays per call, largest log2 n)."""
    to_rows = lambda a: a.reshape(-1, d)  # noqa: E731
    return {
        "plain copy": (lambda x: mk.copy(x[0]), min_bytes_copy, 1, 99),
        "RMSNorm, fused (mine)": (
            lambda x: mk.rmsnorm(to_rows(x[0]), weight, EPS),
            min_bytes_rmsnorm,
            1,
            99,
        ),
        "RMSNorm, mx.fast.rms_norm": (
            lambda x: mx.fast.rms_norm(to_rows(x[0]), weight, EPS),
            min_bytes_rmsnorm,
            1,
            99,
        ),
        "RMSNorm, unfused MLX ops": (
            lambda x: mk.rmsnorm_unfused(to_rows(x[0]), weight, EPS),
            min_bytes_rmsnorm,
            1,
            UNFUSED_MAX_LOG2,
        ),
        "RMSNorm, unfused, mx.compile": (
            lambda x: compiled_rms(to_rows(x[0]), weight),
            min_bytes_rmsnorm,
            1,
            UNFUSED_MAX_LOG2,
        ),
        "SwiGLU, fused (mine)": (lambda x: mk.swiglu(x[0], x[1]), min_bytes_swiglu, 2, 99),
        "SwiGLU, unfused MLX ops": (
            lambda x: mk.swiglu_unfused(x[0], x[1]),
            min_bytes_swiglu,
            2,
            UNFUSED_MAX_LOG2,
        ),
        "SwiGLU, unfused, mx.compile": (
            lambda x: compiled_swiglu(x[0], x[1]),
            min_bytes_swiglu,
            2,
            UNFUSED_MAX_LOG2,
        ),
    }


def measure(name: str, fn, min_bytes, arrays_per_call: int, n: int) -> dict:
    copies = max(1, min(MAX_COPIES, -(-CACHE_BUSTING_BYTES // (n * 2 * arrays_per_call))))
    inputs = make_inputs(n, copies, arrays_per_call)
    turn = iter(range(10**9))

    def one_call():
        mx.eval(fn(inputs[next(turn) % copies]))

    timing = time_fn(one_call, warmup=max(5, copies if SMALL else 5), repeats=REPEATS, device="mlx")
    moved = min_bytes(n)
    gbs = achieved_gbs(moved, timing.median_s)
    row = {
        "n": n,
        "array_mib": n * 2 / 2**20,
        "distinct_input_sets": copies,
        "min_bytes": moved,
        "median_ms": timing.median_s * 1e3,
        "min_ms": timing.min_s * 1e3,
        "stdev_ms": timing.stdev_s * 1e3,
        "gbs": gbs,
        "percent_of_peak": percent_of_peak(gbs),
    }
    if name == "RMSNorm, unfused MLX ops":
        # What the chain really moves, by the count in bandwidth.py: an estimate, not a
        # measurement. It doesn't apply to the mx.compile version, which fuses some steps.
        # Shown so that the low percentage above can be read as "this much traffic for this
        # little useful work".
        row["estimated_traffic_gbs"] = achieved_gbs(unfused_rmsnorm_bytes(n), timing.median_s)
    return row


def figure(rows: dict, path) -> None:
    import matplotlib.pyplot as plt

    plot.use_style()
    # One colour per kind of implementation, the same in both panels.
    role_colour = {
        "fused (mine)": plot.COLORS[0],
        "mx.fast.rms_norm": plot.COLORS[1],
        "unfused MLX ops": plot.COLORS[2],
        "unfused, mx.compile": plot.COLORS[3],
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, op in zip(axes, ("RMSNorm", "SwiGLU"), strict=True):
        for name, pts in rows.items():
            if name != "plain copy" and not name.startswith(op):
                continue
            role = name.removeprefix(f"{op}, ")
            copy = name == "plain copy"
            ax.plot(
                [p["array_mib"] for p in pts],
                [p["gbs"] for p in pts],
                "--" if copy else "-",
                marker="o",
                markersize=4,
                color=plot.INK_SECONDARY if copy else role_colour[role],
                label=name if copy else role,
            )
        ax.axhline(M1_PRO_PEAK_GBS, color="black", linewidth=0.8)
        ax.text(0.5, M1_PRO_PEAK_GBS + 4, "published peak, 200 GB/s", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("size of one input array (MiB)")
        ax.set_title(op)
        ax.set_ylim(0, 220)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    axes[0].set_ylabel("achieved bandwidth (GB/s)")
    fig.suptitle("Memory bandwidth reached on an M1 Pro, bf16, counting the minimum bytes")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    if not mx.metal.is_available():
        print("This step needs a Mac with Apple silicon (Metal).", file=sys.stderr)
        return 1
    started = time.perf_counter()
    seed_everything(SEED)
    mx.random.seed(SEED)

    weight = mx.random.normal((D,)).astype(mx.bfloat16)
    compiled_rms = mx.compile(lambda a, w: mk.rmsnorm_unfused(a, w, EPS))
    compiled_swiglu = mx.compile(mk.swiglu_unfused)
    table = kernels(D, weight, compiled_rms, compiled_swiglu)

    rows: dict[str, list[dict]] = {name: [] for name in table}
    for log2 in LOG2_SIZES:
        n = 2**log2
        print(f"n = 2^{log2} ({n * 2 / 2**20:g} MiB per array)")
        for name, (fn, min_bytes, arrays, max_log2) in table.items():
            if log2 > max_log2:
                continue
            row = measure(name, fn, min_bytes, arrays, n)
            rows[name].append(row)
            print(
                f"  {name:<30} {row['median_ms']:8.3f} ms  {row['gbs']:6.1f} GB/s  "
                f"{row['percent_of_peak']:5.1f}% of peak"
            )

    path = OUT / "step4_bandwidth.json"
    write_result(
        path,
        {
            "peak_gbs": M1_PRO_PEAK_GBS,
            "peak_source": "https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/",
            "gpu_cores": gpu_cores(),
            "mlx_device": mx.device_info(),
            "rmsnorm_row_length": D,
            "bytes_counted": "minimum: RMSNorm and copy 2n x 2, SwiGLU 3n x 2 (n bf16 values)",
            "kernels": rows,
            "total_seconds": time.perf_counter() - started,
        },
    )
    print(f"Wrote {path}")
    figure(rows, path.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
