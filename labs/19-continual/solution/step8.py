"""Step 8: does one curve of KL against forgetting fit every method, as RL's Razor predicts?

Run with ./run.sh step8 after steps 6 and 7 (and 9, if it has run). It needs no GPU: it reads
their result files. ./run.sh step8 --smoke reads the --smoke results instead. Writes
step8_forgetting_law.json and step8_forgetting_law.png.

Every checkpoint of step 6 and every stage of step 7 is one point. Its x is the KL from the
untouched model, measured the same way for every point (tier1.kl_prompts: the same 400
prompts, replies sampled from the tuned model, full vocabulary at every reply token). Its y is
forgetting on the suite: the rise in TriviaQA answer loss, and the fall in IFEval accuracy.

RL's Razor (arXiv 2509.04259) reports that forgetting follows the KL(base || tuned) measured
on the new task, with one quadratic curve fitting both RL and SFT. Here the test is the same
in spirit: fit y = a*KL + b*KL^2 (zero KL means zero forgetting) once to all points, and once
per method, and compare. If one curve explains all methods, the pooled fit should be nearly
as good as the separate ones. The fit uses both KL directions, so the result also shows
which one predicts better here.
"""

from __future__ import annotations

import argparse
import json

from flab import plot, write_result

from . import tier1

MEASURES = {
    "trivia_loss_increase": "rise in TriviaQA answer loss (nats per token)",
    "ifeval_drop": "fall in IFEval accuracy (points)",
}
MARKERS = {"step6": "o", "step7": "s", "step9": "^"}


def collect(out) -> list[dict]:
    """One point per checkpoint of steps 6 and 7, and per repair checkpoint of step 9."""

    def load(name):
        path = out / name
        return json.loads(path.read_text())["result"] if path.exists() else None

    points = []

    def add(source, method, label, p):
        q = {"source": source, "method": method, "label": label}
        q |= {"kl_forward": p["kl_forward"], "kl_reverse": p["kl_reverse"]}
        if "trivia_loss_increase" in p:
            q["trivia_loss_increase"] = p["trivia_loss_increase"]
        if "ifeval_pp" in p:
            q["ifeval_drop"] = -p["ifeval_pp"]
        points.append(q)

    s6 = load("step6_selfdistill.json")
    s7 = load("step7_sequence.json")
    s9 = load("step9_repair.json")
    for p in s6["points"] if s6 else []:
        add("step6", p["run"], f"{p['run']} step {p['step']}", p)
    for method, m in (s7["methods"] if s7 else {}).items():
        for st in m["stages"]:
            add("step7", method, f"{method} after {st['task']}", st)
    for p in s9["points"] if s9 else []:
        add("step9", "repair", f"repair step {p['step']}", p)
    return points


def fit_curve(x: list[float], y: list[float]) -> dict | None:
    """Least-squares fit of y = a*x + b*x^2 (through the origin). Returns {"a", "b", "r2"},
    where r2 is 1 - (residual sum of squares) / (sum of squares about the mean of y), or None
    with fewer than three points."""
    # BEGIN SOLUTION
    import numpy as np

    if len(x) < 3:
        return None
    xs, ys = np.asarray(x, float), np.asarray(y, float)
    design = np.stack([xs, xs**2], axis=1)
    (a, b), *_ = np.linalg.lstsq(design, ys, rcond=None)
    residual = ((ys - design @ np.array([a, b])) ** 2).sum()
    total = ((ys - ys.mean()) ** 2).sum()
    return {"a": float(a), "b": float(b), "r2": float(1 - residual / total) if total else None}
    # END SOLUTION


def fits(points: list[dict]) -> dict:
    """The pooled and per-method fits for every KL direction and forgetting measure."""
    out = {}
    for kl in ("kl_forward", "kl_reverse"):
        for measure in MEASURES:
            pts = [p for p in points if measure in p]
            per_method = {}
            for method in sorted({p["method"] for p in pts}):
                mp = [p for p in pts if p["method"] == method]
                per_method[method] = fit_curve([p[kl] for p in mp], [p[measure] for p in mp])
            out[f"{measure} vs {kl}"] = {
                "points": len(pts),
                "pooled": fit_curve([p[kl] for p in pts], [p[measure] for p in pts]),
                "per_method": per_method,
            }
    return out


def draw(points: list[dict], fitted: dict, path) -> None:
    import numpy as np

    plot.use_style()
    fig, axes = plot.plt.subplots(1, len(MEASURES), figsize=(6 * len(MEASURES), 4.4))
    methods = sorted({p["method"] for p in points})
    colors = dict(zip(methods, plot.COLORS[1:] + plot.COLORS[:1], strict=False))
    for ax, (measure, label) in zip(axes, MEASURES.items(), strict=True):
        for source, marker in MARKERS.items():
            for method in methods:
                pts = [
                    p for p in points
                    if p["source"] == source and p["method"] == method and measure in p
                ]  # fmt: skip
                if pts:
                    ax.scatter(
                        [p["kl_forward"] for p in pts],
                        [p[measure] for p in pts],
                        marker=marker,
                        color=colors[method],
                        label=f"{method} ({source})",
                    )
        fit = fitted[f"{measure} vs kl_forward"]["pooled"]
        xs = [p["kl_forward"] for p in points if measure in p]
        if fit and xs:
            grid = np.linspace(0, max(xs), 50)
            r2 = f"R² {fit['r2']:.2f}" if fit["r2"] is not None else ""
            ax.plot(grid, fit["a"] * grid + fit["b"] * grid**2, color=plot.INK, lw=1,
                    label=f"one quadratic for all, {r2}")  # fmt: skip
        ax.set_xlabel("KL(base || tuned), nats per token")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=6)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="read the --smoke results")
    args = parser.parse_args(argv)
    out = tier1.out_dir(args.smoke, __package__)
    points = collect(out)
    if not points:
        raise SystemExit(f"No results from steps 6 or 7 in {out}. Run them first.")
    fitted = fits(points)
    for name, f in fitted.items():
        pooled = f["pooled"]["r2"] if f["pooled"] else None
        per = {m: (v["r2"] if v else None) for m, v in f["per_method"].items()}
        print(f"{name}: {f['points']} points, one curve R² {pooled}, per method {per}")
    draw(points, fitted, out / "step8_forgetting_law.png")
    result = {
        "smoke": args.smoke,
        "curve": "forgetting = a * KL + b * KL^2, least squares",
        "points": points,
        "fits": fitted,
    }
    print(f"wrote {write_result(out / 'step8_forgetting_law.json', result)}")


if __name__ == "__main__":
    main()
