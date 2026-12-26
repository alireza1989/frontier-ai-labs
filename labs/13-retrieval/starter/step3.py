# Same as solution/step3.py: nothing to write in this file.
"""Step 3: add embeddings, alone and fused with BM25 by reciprocal rank fusion.

Run with ./run.sh step3 (under a minute on an M1 Pro; downloads BAAI/bge-small-en-v1.5, 130 MB).
Writes step3_embeddings.json. Add --models bge-small qwen3-0.6b to also try
Qwen/Qwen3-Embedding-0.6B (1.2 GB download; see the README for why I did not run it).

The chunks go into LanceDB with each embedding model's vectors, and each model's top 50
is fused with BM25's top 50 by RRF with k = 60 (the constant from the original paper,
not tuned). Gains over BM25 come with the number of questions gained and lost and a
bootstrap interval for the difference in recall@10.
"""

from __future__ import annotations

import argparse
import time

import torch

from flab import results_dir, write_result

from .metrics import paired_gain, rrf
from .shared import (
    DATA,
    EMBEDDERS,
    SMALL,
    bm25_rankings,
    dense_rankings,
    json_safe,
    load_data,
    print_by_type,
    print_recalls,
    recalls,
)

OUT = results_dir(__package__)
WORK = DATA.parent / "work" / (__package__ or "script")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(EMBEDDERS),
        default=["bge-small"],
        help="embedding models to try; qwen3-0.6b needs several GB of free memory",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    data = load_data(WORK)
    bm25 = bm25_rankings(data)
    base = recalls(data, bm25)
    print_recalls("BM25", base)
    result = {"bm25": json_safe(base), "models": {}}
    for name in args.models:
        t = time.perf_counter()
        dense = dense_rankings(data, name, args.device, WORK)
        seconds = time.perf_counter() - t
        fused = [rrf([b, d], k=60, top=50) for b, d in zip(bm25, dense, strict=True)]
        d_r, f_r = recalls(data, dense), recalls(data, fused)
        print(f"\n{name} ({EMBEDDERS[name]}), embedding and search took {seconds:.0f} s")
        print_recalls(f"{name} alone", d_r)
        print_recalls(f"BM25 + {name}, RRF", f_r)
        for label, r in (("alone", d_r), ("fused", f_r)):
            print_by_type(f"{name} {label}", r, 10)
            gained, lost, low, high = paired_gain(base["hits"][10], r["hits"][10])
            print(
                f"  {name} {label} against BM25 at recall@10: {gained} gained, {lost} lost, "
                f"difference {r['recall'][10] - base['recall'][10]:+.1%} "
                f"(95% interval {low:+.1%} to {high:+.1%})"
            )
        result["models"][name] = {
            "model": EMBEDDERS[name],
            "seconds_to_embed_and_search": seconds,
            "alone": json_safe(d_r),
            "fused": json_safe(f_r),
            "fused_vs_bm25_at_10": dict(
                zip(
                    ("gained", "lost", "low", "high"),
                    paired_gain(base["hits"][10], f_r["hits"][10]),
                    strict=True,
                )
            ),
            "alone_vs_bm25_at_10": dict(
                zip(
                    ("gained", "lost", "low", "high"),
                    paired_gain(base["hits"][10], d_r["hits"][10]),
                    strict=True,
                )
            ),
        }
    # With FLAB_SMALL=1 there are only 12 questions and BM25 finds all of them, so "at least".
    fused_beats = {
        n: m["fused"]["recall"]["10"] >= base["recall"][10]
        if SMALL
        else m["fused"]["recall"]["10"] > base["recall"][10]
        for n, m in result["models"].items()
    }
    checks = {
        f"fusion_with_{n.replace('-', '_')}_beats_bm25_alone_at_10": v
        for n, v in fused_beats.items()
    }
    for name, ok in checks.items():
        print(f"Check {'passed' if ok else 'FAILED'}: {name.replace('_', ' ')}.")
    write_result(
        OUT / "step3_embeddings.json",
        {
            "step": "13-retrieval step3",
            "checks": checks,
            **result,
            "seconds": time.perf_counter() - started,
        },
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
