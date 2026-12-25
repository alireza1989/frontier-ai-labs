# Same as solution/step3.py: nothing to write in this file.
"""Step 3: check each attention variant against an MHA reference, then measure its cache.

Run with ./run.sh step3 (add --device mps to use the Apple GPU). Writes
step3_variants_cpu.json (or _mps.json).

Part 1 checks that every variant computes the same function as plain MHA with
equivalent weights, both over a whole sequence at once and fed through its cache (in
chunks, then one token at a time). Part 2 feeds 256, 1,024 and 4,096 tokens through one
layer of each variant and measures what its cache holds.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from flab import results_dir, seed_everything, write_result

from .attention import GQA, MHA, MLA, Cache, SlidingWindow, mha_reference

# results/ for a full run of the solution, outputs/ (gitignored) otherwise.
OUT = results_dir(__package__)

# Shapes scaled down from real models while keeping their ratios: four query heads per
# KV head (like Qwen3-8B's 32 and 8), and an MLA latent four times the head size
# with a rotary key half the head size (like DeepSeek-V3's 512 and 64, with heads of 128).
D_MODEL, N_HEADS, HEAD_DIM = 1024, 16, 64
N_KV_HEADS = 4
KV_RANK, ROPE_DIM = 4 * HEAD_DIM, HEAD_DIM // 2
WINDOW = 256

CHECK_TOKENS = 512  # longer than the window, so the window matters
CHUNK = 32
SMALL = os.environ.get("FLAB_SMALL") == "1"
TABLE_TOKENS = (256, 1024) if SMALL else (256, 1024, 4096)


def build_variants() -> dict[str, torch.nn.Module]:
    return {
        "MHA": MHA(D_MODEL, N_HEADS, HEAD_DIM),
        "GQA": GQA(D_MODEL, N_HEADS, N_KV_HEADS, HEAD_DIM),
        "MLA": MLA(
            D_MODEL, N_HEADS, nope_dim=HEAD_DIM, rope_dim=ROPE_DIM, v_dim=HEAD_DIM, kv_rank=KV_RANK
        ),
        "Sliding window": SlidingWindow(D_MODEL, N_HEADS, HEAD_DIM, window=WINDOW),
    }


def predicted_per_token(name: str) -> int:
    """Numbers per token per layer, from the formulas of step 1."""
    return {
        "MHA": 2 * N_HEADS * HEAD_DIM,
        "GQA": 2 * N_KV_HEADS * HEAD_DIM,
        "MLA": KV_RANK + ROPE_DIM,
        "Sliding window": 2 * N_HEADS * HEAD_DIM,
    }[name]


def run_in_pieces(module, x: torch.Tensor, **kwargs) -> torch.Tensor:
    """Feed x through the cache: chunks of CHUNK tokens, then the last CHUNK one at a time."""
    cache, outs = Cache(), []
    T = x.shape[1]
    starts = list(range(0, T - CHUNK, CHUNK)) + list(range(T - CHUNK, T))
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else T
        y, cache = module(x[:, start:end], cache, **kwargs)
        outs.append(y)
    return torch.cat(outs, dim=1)


def check_equivalence(variants, device: str, dtype: torch.dtype, tol: float) -> list[dict]:
    """Largest difference between each variant's output and the reference, run whole and
    through the cache, and between the cached run and the whole run."""
    x = torch.randn(2, CHECK_TOKENS, D_MODEL, device=device, dtype=dtype)
    results = []
    for name, module in variants.items():
        options = {"": {}}
        if name == "MLA":
            options = {
                " (absorbed)": {"absorb": True},
                " (keys and values rebuilt)": {"absorb": False},
            }
        with torch.no_grad():
            ref = mha_reference(x, module.mha_weights(), window=getattr(module, "window", None))
            for suffix, opt in options.items():
                whole = module(x, **opt)[0]
                cached = run_in_pieces(module, x, **opt)
                for mode, a, b in [
                    ("whole vs reference", whole, ref),
                    ("cached vs reference", cached, ref),
                    ("cached vs whole", cached, whole),
                ]:
                    diff = (a - b).abs().max().item()
                    results.append(
                        {
                            "variant": name + suffix,
                            "mode": mode,
                            "max_abs_diff": diff,
                            "passed": diff <= tol,
                        }
                    )
    return results


def cache_table(variants, device: str, dtype: torch.dtype) -> list[dict]:
    rows = []
    for name, module in variants.items():
        for tokens in TABLE_TOKENS:
            x = torch.randn(1, tokens, D_MODEL, device=device, dtype=dtype)
            cache = Cache()
            with torch.no_grad():
                for start in range(0, tokens, 256):  # chunked prefill keeps memory small
                    _, cache = module(x[:, start : start + 256], cache)
            numel = sum(t.numel() for t in cache.tensors.values())
            rows.append(
                {
                    "variant": name,
                    "tokens_seen": tokens,
                    "cached_shapes": cache.shapes(),
                    "cached_numbers": numel,
                    "cache_bytes": cache.nbytes(),
                    "predicted_numbers": predicted_per_token(name)
                    * min(tokens, WINDOW if name == "Sliding window" else tokens),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()
    seed_everything(0)
    # The checks use float64 on the CPU so any difference is rounding, not a bug. MPS has
    # no float64, so there they use float32 with a looser tolerance.
    check_dtype, tol = (torch.float64, 1e-9) if args.device == "cpu" else (torch.float32, 1e-4)
    table_dtype = torch.float32

    variants = {n: m.to(args.device, check_dtype) for n, m in build_variants().items()}
    print(
        f"Part 1: each variant against the MHA reference, run over the whole sequence and "
        f"through its cache ({CHECK_TOKENS} tokens, batch 2, "
        f"{str(check_dtype).removeprefix('torch.')}, {args.device})."
    )
    checks = check_equivalence(variants, args.device, check_dtype, tol)
    for c in checks:
        verdict = "ok" if c["passed"] else "FAILED"
        print(
            f"  {c['variant']:30} {c['mode']:20} max |difference| {c['max_abs_diff']:.1e}  "
            f"{verdict}"
        )

    variants = {n: m.to(table_dtype) for n, m in variants.items()}
    print(f"\nPart 2: what one layer caches (batch 1, {str(table_dtype).removeprefix('torch.')}).")
    rows = cache_table(variants, args.device, table_dtype)
    print(f"  {'variant':16} {'tokens':>7} {'numbers/token':>13} {'cache':>10}  cached tensors")
    for r in rows:
        shapes = ", ".join(f"{k} {list(v)}" for k, v in r["cached_shapes"].items())
        print(
            f"  {r['variant']:16} {r['tokens_seen']:>7,} "
            f"{r['cached_numbers'] / r['tokens_seen']:>13,.0f} "
            f"{r['cache_bytes'] / 2**20:>6.2f} MiB  {shapes}"
        )

    def size(name: str, tokens: int) -> int:
        return next(
            r["cache_bytes"] for r in rows if r["variant"] == name and r["tokens_seen"] == tokens
        )

    big = TABLE_TOKENS[-1]
    summary = {
        "outputs_match_reference": all(c["passed"] for c in checks),
        "sizes_match_formulas": all(r["cached_numbers"] == r["predicted_numbers"] for r in rows),
        "shrink_mha_gqa_mla": all(
            size("MHA", t) > size("GQA", t) > size("MLA", t) for t in TABLE_TOKENS
        ),
        "window_stops_growing": all(
            size("Sliding window", t) == size("Sliding window", WINDOW)
            for t in TABLE_TOKENS
            if t >= WINDOW
        ),
    }
    print(f"\nChecks at up to {big:,} tokens:")
    for key, text in [
        ("outputs_match_reference", "every variant matches the MHA reference, whole and cached"),
        ("sizes_match_formulas", "every cache holds exactly what the step 1 formulas predict"),
        ("shrink_mha_gqa_mla", "cache sizes shrink in the order MHA, GQA, MLA"),
        ("window_stops_growing", f"the sliding-window cache stops at {WINDOW} tokens"),
    ]:
        print(f"  {'passed' if summary[key] else 'FAILED'}: {text}")

    config = {
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "n_kv_heads": N_KV_HEADS,
        "kv_rank": KV_RANK,
        "rope_dim": ROPE_DIM,
        "window": WINDOW,
        "check_tokens": CHECK_TOKENS,
        "check_dtype": str(check_dtype),
        "table_dtype": str(table_dtype),
        "device": args.device,
        "small": SMALL,
    }
    path = write_result(
        OUT / f"step3_variants_{args.device}.json",
        {
            "step": "step3",
            "config": config,
            "checks": checks,
            "cache_sizes": rows,
            "summary": summary,
        },
    )
    print(f"Wrote {path}")
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
