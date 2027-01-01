# Same as solution/step8.py: nothing to write in this file.
"""Step 8: the attention curve, from 1k to 32k tokens.

Run with ./run.sh step8 on a machine with an NVIDIA GPU (Tier 1 environment).

Causal attention with Qwen3-8B's shape (32 query heads, 8 K/V heads, head_dim 128, bf16,
batch 1), forward only, at 1,024 to 32,768 tokens, in four versions (attention.py): naive
PyTorch, PyTorch SDPA with its default backend, SDPA with its FlashAttention-2 backend
forced, and Dao-AILab's FlashAttention (flash-attn-4).

First the check: at 1,000 tokens (not a multiple of any tile size) every version must match
PyTorch's plain math backend run in float32, with at most twice the error of the naive version in
bf16 (attention.close_enough). Then, for each length:
median time (triton.testing.do_bench), achieved TFLOP/s, and the peak extra GPU memory a call
allocates beyond its inputs (torch.cuda.max_memory_allocated). A version that runs out of
memory is recorded as such and not tried at longer lengths. A short torch.profiler run
records which kernels SDPA's default choice launched. Writes step8_attention.json and
step8_attention.png.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import attention, gpu

OUT = results_dir(__package__)
VERSIONS = {
    "naive PyTorch": attention.naive_attention,
    "SDPA (default backend)": attention.sdpa,
    "SDPA (FlashAttention-2 backend)": attention.sdpa_flash,
    "FlashAttention (flash-attn-4)": attention.flash_attn4,
}


def lengths() -> list[int]:
    if gpu.SMALL:
        return [1024, 2048, 4096]
    return [1024, 2048, 4096, 8192, 16384, 32768]


def check(torch) -> list[dict]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = attention.make_qkv(1, 1000, "cuda", seed=1)
    with sdpa_kernel(SDPBackend.MATH):
        want = attention.sdpa(q.float(), k.float(), v.float())
    baseline = attention.naive_attention(q, k, v)
    rows = []
    for name, fn in VERSIONS.items():
        verdict = attention.close_enough(fn(q, k, v), want, baseline)
        rows.append({"version": name, "length": 1000, **verdict})
        print(
            f"  {name:<32} max error {verdict['max_abs_error']:.5f} against float32 "
            f"(allowed {verdict['allowed']:.5f})"
        )
        if not verdict["ok"]:
            raise SystemExit(f"{name} does not match the float32 reference; not timing anything")
    return rows


def default_sdpa_kernels(torch, length: int = 4096) -> list[str]:
    """Names of the GPU kernels SDPA's default choice launches, from torch.profiler."""
    q, k, v = attention.make_qkv(1, length, "cuda")
    attention.sdpa(q, k, v)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        attention.sdpa(q, k, v)
        torch.cuda.synchronize()
    names = {e.name for e in prof.events() if e.device_type.name == "CUDA"}
    return sorted(names)


def measure(torch, fn, length: int) -> dict:
    """One version at one length. Its tensors are freed when this returns; the caller then
    empties PyTorch's cache, so an out-of-memory failure doesn't carry over."""
    q, k, v = attention.make_qkv(1, length, "cuda")
    try:
        fn(q, k, v)  # warm-up, and compiles flash-attn-4's kernel on its first call
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(q, k, v)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - base
        t = gpu.bench_ms(
            lambda: fn(q, k, v), warmup_ms=10, rep_ms=500
        )  # 500 ms: the H100 run used 50, which timed calls over 25 ms only once
    except Exception as e:  # noqa: BLE001
        if not attention.is_out_of_memory(e):
            raise
        return {"length": length, "status": "out of memory", "error": str(e).splitlines()[0]}
    flops = attention.causal_flops(1, attention.HEADS, length, attention.HEAD_DIM)
    return {
        "length": length,
        "status": "ok",
        **t,
        "peak_extra_bytes": extra,
        "tflops": flops / (t["median_ms"] / 1e3) / 1e12,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="run even if the result exists")
    args = parser.parse_args()
    path = OUT / "step8_attention.json"
    if gpu.done(path, args.force):
        return
    torch = gpu.require_cuda()
    print("Correctness against float32 math (before any timing):")
    checks = check(torch)
    kernels = default_sdpa_kernels(torch)
    print(f"SDPA's default choice launched: {kernels}")

    results: dict[str, list[dict]] = {name: [] for name in VERSIONS}
    # no_grad, not inference_mode: flash-attn-4 runs as an autograd Function
    with torch.no_grad():
        for name, fn in VERSIONS.items():
            for length in lengths():
                if results[name] and results[name][-1]["status"] != "ok":
                    results[name].append(
                        {"length": length, "status": "not run: out of memory at a shorter length"}
                    )
                    continue
                row = measure(torch, fn, length)
                torch.cuda.empty_cache()
                results[name].append(row)
                if row["status"] == "ok":
                    print(
                        f"  {name:<32} T={length:>6}  {row['median_ms']:>9.3f} ms  "
                        f"{row['tflops']:>6.1f} TFLOP/s  extra memory "
                        f"{row['peak_extra_bytes'] / 2**30:>7.2f} GiB"
                    )
                else:
                    print(f"  {name:<32} T={length:>6}  out of memory")

    OUT.mkdir(parents=True, exist_ok=True)
    plot(results, OUT / "step8_attention.png")
    result = {
        "gpu": gpu.gpu_name(),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "shape": {
            "batch": 1,
            "heads": attention.HEADS,
            "kv_heads": attention.KV_HEADS,
            "head_dim": attention.HEAD_DIM,
            "causal": True,
            "dtype": "bfloat16",
        },
        "timer": "triton.testing.do_bench median, L2 cleared before each call",
        "memory": "torch.cuda.max_memory_allocated during one call, minus memory before it",
        "naive_score_matrix_bytes": {
            str(t): attention.naive_score_bytes(1, attention.HEADS, t) for t in lengths()
        },
        "checks": checks,
        "sdpa_default_kernels": kernels,
        "versions": results,
    }
    print(f"wrote {write_result(path, result)}")


def plot(results, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for i, (name, rows) in enumerate(results.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        color = fplot.COLORS[i % len(fplot.COLORS)]
        left.plot(
            [r["length"] for r in ok],
            [r["median_ms"] for r in ok],
            marker="o",
            color=color,
            label=name,
        )
        right.plot(
            [r["length"] for r in ok],
            [r["peak_extra_bytes"] / 2**30 for r in ok],
            marker="o",
            color=color,
            label=name,
        )
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("tokens")
    left.set_ylabel("milliseconds per call")
    left.set_title("Time")
    right.set_ylabel("extra GPU memory per call, GiB")
    right.set_title("Memory")
    left.legend(fontsize=8)
    fplot.save(fig, path)


if __name__ == "__main__":
    main()
