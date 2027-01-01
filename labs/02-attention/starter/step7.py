# Same as solution/step7.py: nothing to write in this file.
"""Step 7: put steps 4 to 6 side by side: where the hybrid wins on throughput, and where it
loses on recall.

Run with ./run.sh step7 after steps 4, 5 and 6. It needs no GPU, so it also runs on a laptop
after the results are copied back. It reads step4_serving.json, step5_calculator_check.json
and step6_effective_context.json and, at each context length, compares Kimi-Linear with
Qwen3-8B:

- throughput: maximum concurrency, decode speed of one request, and decode speed with the
  cache full (step 4), as Kimi-Linear / Qwen3-8B ratios, both with the same KV cache dtype
  (BF16, the only one Kimi-Linear can use in vLLM 0.36.0 on an H100);
- recall: accuracy on each benchmark (step 6), as Kimi-Linear minus Qwen3-8B in points, and
  each model's effective context.

It lists the lengths where the hybrid is ahead on each throughput number and behind on each
benchmark, and writes step7_tradeoff.json and step7_tradeoff.png. The words of the write-up
go in the README, next to these numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

from flab import write_result

from .tier1 import KIMI, OUT, QWEN, length_axis, load, plain_log_y

THROUGHPUT = ("max_concurrency", "decode_tok_s_single", "decode_tok_s_full")


def compare(step4: dict, step6: dict | None) -> dict:
    """The hybrid against the dense model at each length: throughput ratios from step 4 and
    accuracy differences from step 6, plus the lists of where the hybrid is ahead or behind."""
    # Both models are compared with the same KV cache dtype: BF16 ("auto") where both have it,
    # which on an H100 is the only one Kimi-Linear can use, else FP8.
    rows = {
        (r["model"], r["max_model_len"], r.get("kv_cache_dtype", "fp8")): r for r in step4["rows"]
    }
    lengths = sorted({L for (_, L, _) in rows})
    throughput = []
    for L in lengths:
        kv = next(
            (d for d in ("auto", "fp8") if (QWEN.key, L, d) in rows and (KIMI.key, L, d) in rows),
            None,
        )
        q, k = rows.get((QWEN.key, L, kv)), rows.get((KIMI.key, L, kv))
        row = {"length": L, "kv_cache_dtype": kv}
        for name in THROUGHPUT:
            qv, kv = (q or {}).get(name), (k or {}).get(name)
            row[name] = {"qwen": qv, "kimi": kv, "ratio": kv / qv if qv and kv else None}
        throughput.append(row)

    recall, effective = [], []
    if step6:
        acc = {(r["model"], r["benchmark"], r["length"]): r["accuracy"] for r in step6["rows"]}
        for bench in ("ruler", "nolima"):
            for L in sorted({L for (_, b, L) in acc if b == bench}):
                qv, kv = acc.get((QWEN.key, bench, L)), acc.get((KIMI.key, bench, L))
                recall.append(
                    {
                        "benchmark": bench,
                        "length": L,
                        "qwen": qv,
                        "kimi": kv,
                        "kimi_minus_qwen": kv - qv if qv is not None and kv is not None else None,
                    }
                )
        effective = step6["effective"]

    wins = {
        name: [r["length"] for r in throughput if r[name]["ratio"] and r[name]["ratio"] > 1]
        for name in THROUGHPUT
    }
    losses = {
        bench: [
            r["length"]
            for r in recall
            if r["benchmark"] == bench
            and r["kimi_minus_qwen"] is not None
            and r["kimi_minus_qwen"] < 0
        ]
        for bench in ("ruler", "nolima")
    }
    return {
        "throughput": throughput,
        "recall": recall,
        "effective": effective,
        "hybrid_ahead_on_throughput_at": wins,
        "hybrid_behind_on_recall_at": losses,
    }


def draw(summary: dict, path: Path) -> None:
    """Left: Kimi-Linear / Qwen3-8B on each throughput number (above 1, the hybrid is ahead).
    Right: Kimi-Linear minus Qwen3-8B accuracy (below 0, the hybrid is behind)."""
    import matplotlib.pyplot as plt

    from flab import plot

    plot.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    names = {
        "max_concurrency": "maximum concurrency",
        "decode_tok_s_single": "decode, one request",
        "decode_tok_s_full": "decode, cache full",
    }
    for color, (name, label) in zip(plot.COLORS, names.items(), strict=False):
        pts = [(r["length"], r[name]["ratio"]) for r in summary["throughput"] if r[name]["ratio"]]
        if pts:
            left.plot(*zip(*pts, strict=True), "o-", color=color, label=label)
    left.axhline(1, color=plot.INK_SECONDARY, linewidth=1)
    plain_log_y(left)
    left.set_ylabel("Kimi-Linear / Qwen3-8B")
    left.set_title("Throughput (step 4)")
    for color, bench in zip(plot.COLORS, ("ruler", "nolima"), strict=False):
        pts = [
            (r["length"], r["kimi_minus_qwen"])
            for r in summary["recall"]
            if r["benchmark"] == bench and r["kimi_minus_qwen"] is not None
        ]
        if pts:
            right.plot(
                *zip(*pts, strict=True),
                "o-",
                color=color,
                label="RULER subset" if bench == "ruler" else "NoLiMa",
            )
    right.axhline(0, color=plot.INK_SECONDARY, linewidth=1)
    right.set_ylabel("Kimi-Linear minus Qwen3-8B (accuracy points)")
    right.set_title("Recall (step 6)")
    lengths = sorted({r["length"] for r in summary["throughput"]})
    recall_lengths = sorted({r["length"] for r in summary["recall"]})
    length_axis(left, lengths)
    if recall_lengths:
        length_axis(right, recall_lengths)
    else:
        right.text(0.5, 0.5, "no step 6 results", ha="center", transform=right.transAxes)
    for ax in (left, right):
        ax.set_xlabel("context length (tokens)")
        if ax.get_legend_handles_labels()[0]:
            if ax is left:  # below the panel: its lines leave no empty corner
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
            else:
                ax.legend()
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    p4, p5, p6 = (
        OUT / "step4_serving.json",
        OUT / "step5_calculator_check.json",
        OUT / "step6_effective_context.json",
    )
    if not p4.is_file():
        print(f"{p4} is missing: run step 4 first.")
        return 1
    step4 = load(p4)
    step5 = load(p5) if p5.is_file() else None
    step6 = load(p6) if p6.is_file() else None
    missing = [str(p) for p, v in ((p5, step5), (p6, step6)) if v is None]
    summary = compare(step4, step6)

    for r in summary["throughput"]:
        parts = [f"{name} x{r[name]['ratio']:.2f}" for name in THROUGHPUT if r[name]["ratio"]]
        print(f"{r['length']:>7} tokens, Kimi-Linear / Qwen3-8B: {', '.join(parts) or '-'}")
    for r in summary["recall"]:
        if r["kimi_minus_qwen"] is not None:
            print(
                f"{r['benchmark']:7} {r['length']:>7} tokens: Qwen3-8B {r['qwen']:.1f}%, "
                f"Kimi-Linear {r['kimi']:.1f}% ({r['kimi_minus_qwen']:+.1f} points)"
            )
    print(f"Hybrid ahead on throughput at: {summary['hybrid_ahead_on_throughput_at']}")
    print(f"Hybrid behind on recall at: {summary['hybrid_behind_on_recall_at']}")
    if step5:
        print(f"Calculator within 10% of vLLM everywhere: {step5['check_within_10pct_everywhere']}")
    if missing:
        print(f"Not found (that part is left out): {', '.join(missing)}")

    OUT.mkdir(parents=True, exist_ok=True)
    draw(summary, OUT / "step7_tradeoff.png")
    path = write_result(
        OUT / "step7_tradeoff.json",
        {
            "step": "step7",
            "missing_inputs": missing,
            "calculator_within_10pct": step5["check_within_10pct_everywhere"] if step5 else None,
            **summary,
        },
    )
    print(f"Wrote {path} and {OUT / 'step7_tradeoff.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
