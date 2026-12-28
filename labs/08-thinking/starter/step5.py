# Same as solution/step5.py: nothing to write in this file.
"""Step 5: plot accuracy against tokens spent, one line per method.

Run with ./run.sh step5 (a few seconds). Needs steps 3 and 4. Writes step5_curve.json and
step5_curve.png.

x is the mean number of generated tokens per problem, measured in steps 3 and 4; y is accuracy
on the same 200 problems. Methods with one setting are a point; methods with several (N, or the
budget) are a line. The script also prints the check from the brief: whether self-consistency
rises with N and flattens, whether pass@N stays above every other method, and the best
method at each token budget.
"""

from __future__ import annotations

import json

from flab import plot, results_dir, write_result

OUT = results_dir(__package__)

FAMILIES = {
    "greedy chain of thought": ["greedy chain of thought"],
    "self-consistency": ["self-consistency N=4", "self-consistency N=8", "self-consistency N=16"],
    "best-of-N by log-probability": [f"best-of-{n} by log-probability" for n in (4, 8, 16)],
    "pass@N (ceiling)": [f"pass@{n} (ceiling)" for n in (4, 8, 16)],
    "self-refinement": ["self-refinement, 1 round", "self-refinement, 2 rounds"],
    "budget forcing (thinking mode)": [f"budget forcing, {b} tokens" for b in (256, 512, 1024)],
}


def load(name: str) -> list[dict]:
    return json.loads((OUT / name).read_text())["result"]["methods"]


def best_at(points: list[dict], budget: float) -> dict | None:
    """The most accurate real method (not the pass@N ceiling) that spends at most `budget`."""
    ok = [p for p in points if p["mean_tokens"] <= budget and "ceiling" not in p["method"]]
    return max(ok, key=lambda p: p["accuracy"]) if ok else None


def main() -> None:
    by_name = {m["method"]: m for m in load("step3_loops.json") + load("step4_budget.json")}
    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(8.6, 5.4))
    lines = {}
    for family, names in FAMILIES.items():
        pts = [by_name[n] for n in names if n in by_name]
        if not pts:
            continue
        lines[family] = [
            {
                "method": p["method"],
                "mean_tokens": p["mean_tokens"],
                "accuracy": p["accuracy"],
                "ci95": p["ci95"],
            }
            for p in pts
        ]
        xs, ys = [p["mean_tokens"] for p in pts], [p["accuracy"] for p in pts]
        ax.plot(xs, ys, marker="o", linestyle="--" if "ceiling" in family else "-", label=family)
    ax.set_xscale("log")
    ax.set_xlabel("mean generated tokens per problem (log scale)")
    ax.set_ylabel("accuracy on the 200 problems")
    ax.set_title("Qwen3-0.6B: accuracy against tokens spent")
    ax.legend(fontsize=8)
    png = OUT / "step5_curve.png"
    plot.save(fig, png)

    sc = [by_name[n]["accuracy"] for n in FAMILIES["self-consistency"] if n in by_name]
    ceil = [by_name[n] for n in FAMILIES["pass@N (ceiling)"] if n in by_name]
    others = [m for m in by_name.values() if "ceiling" not in m["method"]]
    greedy = by_name["greedy chain of thought"]["accuracy"]
    print("self-consistency by N:", [round(x, 3) for x in sc], "greedy:", round(greedy, 3))
    for c in ceil:
        n = c["method"].split("@")[1].split()[0]
        same_n = [
            m["accuracy"]
            for m in others
            if m["method"].endswith(f"N={n}") or m["method"].startswith(f"best-of-{n} ")
        ]
        print(f"pass@{n} {c['accuracy']:.3f}; other methods at the same N: {same_n}")
    best = {}
    points = list(by_name.values())
    for budget in (300, 600, 1000, 2000, 5000, 20000):
        b = best_at(points, budget)
        best[str(budget)] = (
            None
            if b is None
            else {"method": b["method"], "accuracy": b["accuracy"], "mean_tokens": b["mean_tokens"]}
        )
        print(f"best method within {budget} tokens per problem: {best[str(budget)]}")
    result = {
        "lines": lines,
        "best_real_method_within_budget": best,
        "checks": {
            "self_consistency_by_n": sc,
            "greedy": greedy,
            "pass_at_n_above_every_other_method": all(
                c["accuracy"] >= max(m["accuracy"] for m in others) for c in ceil[-1:]
            ),
        },
    }
    print(f"wrote {write_result(OUT / 'step5_curve.json', result)}")


if __name__ == "__main__":
    main()
