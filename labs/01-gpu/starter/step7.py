# Same as solution/step7.py: nothing to write in this file.
"""Step 7: fused residual add + RMSNorm in Triton and Helion, against eager and torch.compile.

Run with ./run.sh step7 on a machine with an NVIDIA GPU (Tier 1 environment).

First the check: at several shapes, including row counts and widths that are not powers of
two, torch.compile, Triton and Helion must give the same `out` and new residual as eager
PyTorch to within bf16 tolerance (torch.testing.assert_close's bf16 defaults: rtol 1.6e-2,
atol 1e-5). If one doesn't, the step stops before timing anything.

Then the timing: for Qwen3-8B's width (4,096) and row counts from 1 (decode at batch 1) to
131,072, each version's median kernel time (triton.testing.do_bench, which clears the L2
cache before each call), the bytes it must move (addnorm.min_bytes), achieved GB/s and the
share of the GPU's datasheet bandwidth. A plain copy of the same bytes (torch's copy_) is
timed too, as a practical ceiling. Helion autotunes each shape on its first call; the chosen
configs are saved. Writes step7_fuse.json and step7_fuse.png.
"""

from __future__ import annotations

import argparse
import time

from flab import results_dir, write_result

from . import addnorm, gpu

OUT = results_dir(__package__)
HIDDEN = 4096
CHECK_SHAPES = [(1, 4096), (7, 4096), (333, 4096), (64, 3584), (5, 1000)]


def row_counts() -> list[int]:
    if gpu.SMALL:
        return [1, 256, 8192]
    return [1, 16, 256, 2048, 8192, 32768, 131072]


def versions():
    """name -> function(x, residual, weight) returning (out, new residual)."""
    from .addnorm_helion import add_rmsnorm_helion
    from .addnorm_triton import add_rmsnorm_triton

    return {
        "eager PyTorch": addnorm.add_rmsnorm_eager,
        "torch.compile": None,  # made per shape, see compiled_for()
        "Triton": add_rmsnorm_triton,
        "Helion": add_rmsnorm_helion,
    }


def compiled_for(torch):
    """A fresh torch.compile of the eager function. Dynamo's cache is reset first, so each
    shape compiles on its own and the recompile limit is never reached."""
    torch._dynamo.reset()
    return addnorm.compiled()


def check(torch, fns) -> list[dict]:
    rows = []
    for shape in CHECK_SHAPES:
        x, r, w = addnorm.make_inputs(*shape, "cuda", seed=sum(shape))
        want_out, want_res = addnorm.add_rmsnorm_eager(x, r, w)
        for name, fn in fns.items():
            if name == "eager PyTorch":
                continue
            fn = compiled_for(torch) if fn is None else fn
            got_out, got_res = fn(x, r, w)
            torch.testing.assert_close(got_out, want_out)
            torch.testing.assert_close(got_res, want_res)
            rows.append(
                {
                    "shape": list(shape),
                    "version": name,
                    "out_max_abs": (got_out.float() - want_out.float()).abs().max().item(),
                    "out_max_ulp": gpu.max_ulp_error(got_out, want_out),
                    "residual_max_ulp": gpu.max_ulp_error(got_res, want_res),
                }
            )
            print(
                f"  {name:<14} {str(shape):<12} matches eager: out within "
                f"{rows[-1]['out_max_ulp']:.2f} bf16 steps"
            )
    return rows


def time_row(torch, hw, fns, helion_kernel, rows: int, results: dict) -> dict:
    """Time every version at one row count, append to `results`, return Helion's config."""
    x, r, w = addnorm.make_inputs(rows, HIDDEN, "cuda")
    nbytes = addnorm.min_bytes(rows, HIDDEN)
    start = time.perf_counter()
    config = helion_kernel.autotune((x, r, w), force=True)
    helion = {"config": config.to_json(), "autotune_seconds": time.perf_counter() - start}
    timed = dict(fns, **{"torch.compile": compiled_for(torch)})
    calls = {name: (lambda fn=fn: fn(x, r, w)) for name, fn in timed.items()}
    # The copy moves the same bytes: it reads two arrays (x and residual, as one buffer of
    # twice the rows) and writes two.
    src = torch.cat([x, r])
    dst = torch.empty_like(src)
    calls["plain copy"] = lambda: dst.copy_(src)
    for name, call in calls.items():
        t = gpu.bench_ms(call)
        gbs = nbytes / (t["median_ms"] / 1e3) / 1e9
        pct = 100 * gbs * 1e9 / hw.bandwidth
        results[name].append(
            {
                "rows": rows,
                "hidden": HIDDEN,
                "min_bytes": nbytes,
                **t,
                "gbs": gbs,
                "percent_of_peak": pct,
            }
        )
        print(
            f"  rows {rows:>7}  {name:<14} {t['median_ms'] * 1e3:>9.2f} us  "
            f"{gbs:>7.0f} GB/s  {pct:5.1f}% of {hw.bandwidth / 1e12:.2f} TB/s"
        )
    return helion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="run even if the result exists")
    parser.add_argument("--peak-tflops", type=float, help="override the datasheet peak")
    parser.add_argument("--peak-tbs", type=float, help="override the datasheet bandwidth")
    args = parser.parse_args()
    path = OUT / "step7_fuse.json"
    if gpu.done(path, args.force):
        return
    torch = gpu.require_cuda()
    hw = gpu.hardware(args.peak_tflops, args.peak_tbs)
    from .addnorm_helion import add_rmsnorm_helion

    fns = versions()
    print("Correctness against eager PyTorch (before any timing):")
    checks = check(torch, fns)

    results: dict[str, list[dict]] = {name: [] for name in [*fns, "plain copy"]}
    helion_configs = {}
    for rows in row_counts():
        helion_configs[rows] = time_row(torch, hw, fns, add_rmsnorm_helion, rows, results)
        torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    plot(results, hw, OUT / "step7_fuse.png")
    result = {
        "gpu": gpu.gpu_name(),
        "hardware": hw.__dict__,
        "eps": addnorm.EPS,
        "dtype": "bfloat16",
        "timer": "triton.testing.do_bench: CUDA events, L2 cleared before each call; "
        "median and 20th/80th percentiles",
        "tolerance": "torch.testing.assert_close defaults for bf16 (rtol 1.6e-2, atol 1e-5)",
        "checks": checks,
        "helion_configs": helion_configs,
        "versions": results,
    }
    print(f"wrote {write_result(path, result)}")


def plot(results, hw, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots()
    for i, (name, rows) in enumerate(results.items()):
        ax.plot(
            [r["rows"] for r in rows],
            [r["percent_of_peak"] for r in rows],
            marker="o",
            color=fplot.COLORS[i % len(fplot.COLORS)],
            label=name,
            linestyle="--" if name == "plain copy" else "-",
        )
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 100)
    ax.set_xlabel(f"rows of {HIDDEN} (bf16)")
    ax.set_ylabel(f"% of {hw.bandwidth / 1e12:.2f} TB/s")
    ax.set_title("Residual add + RMSNorm: share of peak memory bandwidth")
    ax.legend()
    fplot.save(fig, path)


if __name__ == "__main__":
    main()
