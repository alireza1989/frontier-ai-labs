# Same as solution/step3.py: nothing to write in this file.
"""Step 3: a fused RMSNorm and a fused SwiGLU as Metal kernels, checked and compared.

Run with ./run.sh step3 on a Mac with Apple silicon (seconds). Writes
results/step3_metal_kernels.json.

First the checks, before any timing: on random inputs the fused kernels must match
`mx.fast.rms_norm` (for RMSNorm) and a float32 calculation (for both) to within bfloat16
rounding. bfloat16 keeps 8 significant bits, so two correct answers can differ by a
step, the "ulp". `metal_kernels.max_ulp_error` measures a difference in those steps.
Then each kernel is timed against the same operation written as ordinary MLX calls, and
against `mx.compile` of those calls.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import mlx.core as mx

from flab import results_dir, seed_everything, time_fn, write_result

from . import metal_kernels as mk

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

EPS = 1e-5
SEED = 0
# (rows, row length). 3584 is Qwen2.5-7B's hidden size: not a power of two.
SHAPES = [(1, 1024), (7, 2048), (64, 4096), (33, 3584), (16, 8192)]
SWIGLU_SIZES = [4096, 100_000, 11008 * 17]
# What counts as matching: RMSNorm rounds twice (once before the weight, once after), so
# its error against the exact answer can reach about 1.5 steps; SwiGLU rounds once.
RMSNORM_TRUTH_ULPS = 2.0
SWIGLU_TRUTH_ULPS = 1.0
MLX_ULPS = 1.0
TIMED_ROWS, TIMED_D = (256, 4096) if SMALL else (8192, 4096)


def rmsnorm_inputs(rows: int, d: int):
    x = (mx.random.normal((rows, d)) * 3).astype(mx.bfloat16)
    w = mx.random.normal((d,)).astype(mx.bfloat16)
    return x, w


def rmsnorm_truth(x: mx.array, w: mx.array) -> mx.array:
    """RMSNorm in float32 from the bfloat16 inputs, with no intermediate rounding."""
    x32 = x.astype(mx.float32)
    return x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + EPS) * w.astype(mx.float32)


def swiglu_truth(gate: mx.array, up: mx.array) -> mx.array:
    g = gate.astype(mx.float32)
    return g / (1.0 + mx.exp(-g)) * up.astype(mx.float32)


def check_rmsnorm() -> list[dict]:
    rows_out = []
    for rows, d in SHAPES:
        x, w = rmsnorm_inputs(rows, d)
        reference, truth = mx.fast.rms_norm(x, w, EPS), rmsnorm_truth(x, w)
        unfused = mk.rmsnorm_unfused(x, w, EPS)
        for vec in (1, 2, 4):
            mine = mk.rmsnorm(x, w, EPS, vec=vec)
            mx.eval(mine, reference, truth, unfused)
            rows_out.append(
                {
                    "rows": rows,
                    "d": d,
                    "vec": vec,
                    "threads": mk.threads_for(d, vec),
                    "identical_to_mlx_fraction": float((mine == reference).mean().item()),
                    "ulp_vs_mlx": mk.max_ulp_error(mine, reference),
                    "ulp_vs_float32": mk.max_ulp_error(mine, truth),
                    "mlx_ulp_vs_float32": mk.max_ulp_error(reference, truth),
                    "unfused_ulp_vs_float32": mk.max_ulp_error(unfused, truth),
                }
            )
    return rows_out


def check_swiglu() -> list[dict]:
    rows_out = []
    for n in SWIGLU_SIZES:
        gate = (mx.random.normal((n,)) * 3).astype(mx.bfloat16)
        up = mx.random.normal((n,)).astype(mx.bfloat16)
        truth, unfused = swiglu_truth(gate, up), mk.swiglu_unfused(gate, up)
        for vec in (1, 2, 4):
            mine = mk.swiglu(gate, up, vec=vec)
            mx.eval(mine, truth, unfused)
            rows_out.append(
                {
                    "n": n,
                    "vec": vec,
                    "ulp_vs_float32": mk.max_ulp_error(mine, truth),
                    "unfused_ulp_vs_float32": mk.max_ulp_error(unfused, truth),
                }
            )
    return rows_out


def time_variants(variants: dict) -> dict:
    """Median time of each zero-argument function, which must evaluate its own result."""
    out = {}
    for name, fn in variants.items():
        timing = time_fn(fn, warmup=5, repeats=20, device="mlx")
        out[name] = timing.summary()
        print(f"  {name:<28} {timing.median_s * 1e3:8.3f} ms (stdev {timing.stdev_s * 1e3:.3f})")
    return out


def run_timings() -> dict:
    rows, d = TIMED_ROWS, TIMED_D
    x, w = rmsnorm_inputs(rows, d)
    n = rows * d
    gate = (mx.random.normal((n,)) * 3).astype(mx.bfloat16)
    up = mx.random.normal((n,)).astype(mx.bfloat16)
    mx.eval(x, w, gate, up)
    compiled_rms = mx.compile(lambda a, b: mk.rmsnorm_unfused(a, b, EPS))
    compiled_swiglu = mx.compile(mk.swiglu_unfused)

    def run(fn, *args):
        return lambda: mx.eval(fn(*args))

    print(f"RMSNorm, {rows} rows of {d} bf16 values ({n * 2 / 2**20:.0f} MiB in, same out):")
    rms = time_variants(
        {
            "fused, 1 value per load": run(lambda a, b: mk.rmsnorm(a, b, EPS, vec=1), x, w),
            "fused, 2 values per load": run(lambda a, b: mk.rmsnorm(a, b, EPS, vec=2), x, w),
            "fused, 4 values per load": run(lambda a, b: mk.rmsnorm(a, b, EPS, vec=4), x, w),
            "mx.fast.rms_norm": run(lambda a, b: mx.fast.rms_norm(a, b, EPS), x, w),
            "unfused MLX ops": run(lambda a, b: mk.rmsnorm_unfused(a, b, EPS), x, w),
            "unfused, mx.compile": run(compiled_rms, x, w),
        }
    )
    print(f"SwiGLU, {n} bf16 values per input ({n * 2 / 2**20:.0f} MiB each):")
    swi = time_variants(
        {
            "fused, 1 value per load": run(lambda a, b: mk.swiglu(a, b, vec=1), gate, up),
            "fused, 4 values per load": run(lambda a, b: mk.swiglu(a, b, vec=4), gate, up),
            "unfused MLX ops": run(mk.swiglu_unfused, gate, up),
            "unfused, mx.compile": run(compiled_swiglu, gate, up),
        }
    )
    return {"rows": rows, "d": d, "rmsnorm": rms, "swiglu_n": n, "swiglu": swi}


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    if not mx.metal.is_available():
        print("This step needs a Mac with Apple silicon (Metal).", file=sys.stderr)
        return 1
    started = time.perf_counter()
    seed_everything(SEED)
    mx.random.seed(SEED)

    print("Checks, before any timing:")
    rms_checks, swiglu_checks = check_rmsnorm(), check_swiglu()
    worst_vs_mlx = max(c["ulp_vs_mlx"] for c in rms_checks)
    worst_rms = max(c["ulp_vs_float32"] for c in rms_checks)
    worst_swiglu = max(c["ulp_vs_float32"] for c in swiglu_checks)
    print(f"  RMSNorm vs mx.fast.rms_norm: worst {worst_vs_mlx:.2f} bf16 steps")
    print(f"  RMSNorm vs float32:          worst {worst_rms:.2f} bf16 steps")
    print(f"  SwiGLU vs float32:           worst {worst_swiglu:.2f} bf16 steps")
    ok = (
        worst_vs_mlx <= MLX_ULPS
        and worst_rms <= RMSNORM_TRUTH_ULPS
        and worst_swiglu <= SWIGLU_TRUTH_ULPS
    )
    if not ok:
        print("A kernel does not match its reference; not timing it.", file=sys.stderr)
        return 1

    timings = run_timings()
    path = write_result(
        OUT / "step3_metal_kernels.json",
        {
            "limits_bf16_steps": {
                "rmsnorm_vs_mlx": MLX_ULPS,
                "rmsnorm_vs_float32": RMSNORM_TRUTH_ULPS,
                "swiglu_vs_float32": SWIGLU_TRUTH_ULPS,
            },
            "rmsnorm_checks": rms_checks,
            "swiglu_checks": swiglu_checks,
            "timings": timings,
            "total_seconds": time.perf_counter() - started,
        },
    )
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
