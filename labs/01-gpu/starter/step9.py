# Same as solution/step9.py: nothing to write in this file.
"""Step 9 (stretch): my FlashAttention-2 in Triton, checked and timed.

Run with ./run.sh step9 on a machine with an NVIDIA GPU (Tier 1 environment).

First the checks, before any timing: the forward output and the gradients of q, k and v from
flash_triton.py must match PyTorch's math backend in float32, causal and not, at 1,000 tokens
(not a multiple of the 128- or 64-row tiles) and 512 tokens, with at most twice the error of
plain bf16 PyTorch (attention.close_enough). Then, with Qwen3-8B's attention shape (32 query
heads, 8 K/V heads, head_dim 128, bf16, batch 1, causal), it times the forward pass at 1k to
16k tokens and forward plus backward at 1k to 8k, against PyTorch SDPA's FlashAttention-2
backend and Dao-AILab's flash-attn-4. Writes step9_flash_triton.json and
step9_flash_triton.png.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import attention, gpu

OUT = results_dir(__package__)


def forward_lengths():
    return [1024, 4096] if gpu.SMALL else [1024, 2048, 4096, 8192, 16384]


def backward_lengths():
    return [1024, 2048] if gpu.SMALL else [1024, 2048, 4096, 8192]


def check(torch, flash_attention) -> list[dict]:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rows = []
    for length in (512, 1000):
        for causal in (True, False):
            q, k, v = attention.make_qkv(1, length, "cuda", heads=8, kv_heads=2, seed=length)
            grad = torch.randn_like(q)
            ref = [t.float().requires_grad_() for t in (q, k, v)]
            with sdpa_kernel(SDPBackend.MATH):
                want = torch.nn.functional.scaled_dot_product_attention(
                    *ref, is_causal=causal, enable_gqa=True
                )
            want.backward(grad.float())
            low = [t.clone().requires_grad_() for t in (q, k, v)]
            # Plain PyTorch in bf16, for the error baseline.
            group = q.shape[1] // k.shape[1]
            s = (low[0] @ low[1].repeat_interleave(group, 1).transpose(-1, -2)) / q.shape[-1] ** 0.5
            if causal:
                s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), float("-inf"))
            base = torch.softmax(s, -1) @ low[2].repeat_interleave(group, 1)
            base.backward(grad)
            mine = [t.clone().requires_grad_() for t in (q, k, v)]
            got = flash_attention(*mine, causal=causal)
            got.backward(grad)
            for name, g, w, bl in [("out", got, want, base)] + [
                (f"d{n}", m.grad, r.grad, b.grad)
                for n, m, r, b in zip("qkv", mine, ref, low, strict=True)
            ]:
                verdict = attention.close_enough(g, w.detach(), bl.detach())
                rows.append({"length": length, "causal": causal, "tensor": name, **verdict})
                if not verdict["ok"]:
                    raise SystemExit(
                        f"{name} at T={length}, causal={causal} does not match: "
                        f"{verdict}; not timing anything"
                    )
            print(f"  T={length:>5} causal={causal!s:<5} out, dq, dk, dv match float32")
    return rows


def time_versions(torch, versions: dict, lengths: list[int], backward: bool) -> dict:
    results: dict[str, list[dict]] = {name: [] for name in versions}
    for length in lengths:
        for name, fn in versions.items():
            row = time_one(torch, fn, length, backward)
            torch.cuda.empty_cache()
            results[name].append(row)
            if row["status"] == "ok":
                print(
                    f"  {name:<40} T={length:>6}  {row['median_ms']:>8.3f} ms  "
                    f"{row['tflops']:>6.1f} TFLOP/s"
                )
            else:
                print(f"  {name:<40} T={length:>6}  out of memory")
    return results


def time_one(torch, fn, length: int, backward: bool) -> dict:
    """One version at one length, forward only or forward and backward."""
    q, k, v = attention.make_qkv(1, length, "cuda")
    flops = attention.causal_flops(1, attention.HEADS, length, attention.HEAD_DIM)
    grad = None
    if backward:
        for t in (q, k, v):
            t.requires_grad_()
        grad = torch.randn_like(q)
        flops *= 3.5  # backward: 5 matmuls of the same size against the forward's 2

    def call():
        out = fn(q, k, v)
        if backward:
            for t in (q, k, v):
                t.grad = None  # so no time goes into adding to old gradients
            out.backward(grad)

    try:
        call()
        t = gpu.bench_ms(
            call, warmup_ms=10, rep_ms=500
        )  # 500 ms: the H100 run used 50, which timed calls over 25 ms only once
    except Exception as e:  # noqa: BLE001
        if not attention.is_out_of_memory(e):
            raise
        return {"length": length, "status": "out of memory"}
    return {"length": length, "status": "ok", **t, "tflops": flops / (t["median_ms"] / 1e3) / 1e12}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="run even if the result exists")
    args = parser.parse_args()
    path = OUT / "step9_flash_triton.json"
    if gpu.done(path, args.force):
        return
    torch = gpu.require_cuda()
    from .flash_triton import flash_attention

    print("Correctness against float32 math (before any timing):")
    checks = check(torch, flash_attention)
    versions = {
        "mine (Triton forward, PyTorch backward)": flash_attention,
        "SDPA (FlashAttention-2 backend)": attention.sdpa_flash,
        "FlashAttention (flash-attn-4)": attention.flash_attn4,
    }
    print("Forward pass:")
    # no_grad, not inference_mode: the versions call autograd Functions (mine, flash-attn-4)
    with torch.no_grad():
        forward = time_versions(torch, versions, forward_lengths(), backward=False)
    print("Forward and backward:")
    both = time_versions(torch, versions, backward_lengths(), backward=True)

    OUT.mkdir(parents=True, exist_ok=True)
    plot(forward, both, OUT / "step9_flash_triton.png")
    result = {
        "gpu": gpu.gpu_name(),
        "shape": {
            "batch": 1,
            "heads": attention.HEADS,
            "kv_heads": attention.KV_HEADS,
            "head_dim": attention.HEAD_DIM,
            "causal": True,
            "dtype": "bfloat16",
        },
        "blocks": {"block_q": 128, "block_k": 64, "num_warps": 8, "num_stages": 3},
        "timer": "triton.testing.do_bench median, L2 cleared before each call",
        "flops_note": "forward: 4 x d per (query, key) pair; forward + backward counted as "
        "3.5 times the forward",
        "checks": checks,
        "forward": forward,
        "forward_backward": both,
    }
    print(f"wrote {write_result(path, result)}")


def plot(forward, both, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, results, title in (
        (axes[0], forward, "Forward"),
        (axes[1], both, "Forward + backward"),
    ):
        for i, (name, rows) in enumerate(results.items()):
            ok = [r for r in rows if r["status"] == "ok"]
            ax.plot(
                [r["length"] for r in ok],
                [r["tflops"] for r in ok],
                marker="o",
                color=fplot.COLORS[i % len(fplot.COLORS)],
                label=name,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("tokens")
        ax.set_ylabel("TFLOP/s")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fplot.save(fig, path)


if __name__ == "__main__":
    main()
