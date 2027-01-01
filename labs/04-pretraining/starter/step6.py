# Same as solution/step6.py: nothing to write in this file.
"""Step 6: fit a scaling law.

Run with ./run.sh step6 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). Writes step6_corpus.json, step6_runs/<run>.json (one per model), step6_scaling.json
and step6_scaling.png to results/.

1. Build the filtered corpus (corpus.py), enough for step 7's model too.
2. Check the learning rate: train sizes A and C at 0.5, 1 and 2 times the DeepSeek learning
   rate (scaling.py) and keep the multiplier with the lowest mean validation loss.
3. Train the five sizes A to E at 20 tokens per parameter with that multiplier (A and C are
   already done by the sweep).
4. Fit validation loss against C = 6 N D, as a straight line in log-log (the main fit) and with
   an irreducible term, and predict the loss of F, step 7's model of about twice E's size.

The validation loss is on the same 4 M tokens of held-out filtered pages for every model.
Each finished model's result file is also its "done" mark: a rerun skips it, and a model that
was stopped mid-run resumes from its checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from flab import plot, results_dir, write_result

from . import corpus, scaling, trainer

OUT = results_dir(__package__)
CKPT = corpus.WORK / "checkpoints"
EVAL_TOKENS = 100_000 if scaling.SMALL else 1_000_000  # of val.bin, for the curve
EDGE_NOTE = "the best multiplier is at the edge of the grid, so a better one may lie beyond it"


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--device", default=trainer.default_device())
    ap.add_argument("--no-compile", action="store_true", help="skip torch.compile (CUDA only)")
    ap.add_argument("--redo", action="store_true", help="train again even if a result exists")
    ap.add_argument("--workers", type=int, default=None, help="processes for the data step")
    ap.add_argument(
        "--datatrove",
        action="store_true",
        help="also run step 2's per-page filters on every shard (slow, see corpus.py)",
    )


def tokens_needed() -> int:
    """The longest run of steps 6 and 7, plus the one token a target needs."""
    sizes = [*scaling.ladder(), scaling.bigger()]
    return max(scaling.plan_run(s).tokens for s in sizes) + 1


def prepare(args) -> dict:
    m = corpus.prepare(tokens_needed(), args.workers, args.datatrove)
    write_result(OUT / "step6_corpus.json", m)
    return m


def run_or_load(plan: scaling.RunPlan, path: Path, args) -> dict:
    """Train `plan` unless its result file exists. The result file is written when it ends."""
    ckpt = CKPT / f"{plan.name}.pt"
    if args.redo:
        path.unlink(missing_ok=True)
        ckpt.unlink(missing_ok=True)
    if path.exists():
        return json.loads(path.read_text())["result"]
    result = trainer.train(
        plan,
        corpus.load("train.bin"),
        corpus.load("val.bin"),
        ckpt,
        args.device,
        EVAL_TOKENS,
        final_evals=corpus.eval_sets(),
        compile_model=False if args.no_compile else None,
    )
    write_result(path, result)
    return result


def lr_sweep(args) -> tuple[float, list[dict]]:
    """Train the sweep sizes at each multiplier; the multiplier with the lowest mean loss."""
    rows = []
    for size in [s for s in scaling.ladder() if s.name in scaling.sweep_sizes()]:
        for mult in scaling.LR_MULTIPLIERS:
            plan = scaling.plan_run(size, mult)
            r = run_or_load(plan, OUT / "step6_runs" / f"{plan.name}.json", args)
            rows.append(
                {
                    "size": size.name,
                    "multiplier": mult,
                    "peak_lr": plan.peak_lr,
                    "val_loss": r["final"]["val_loss"],
                }
            )
    mean = {
        m: sum(r["val_loss"] for r in rows if r["multiplier"] == m) / len(scaling.sweep_sizes())
        for m in scaling.LR_MULTIPLIERS
    }
    best = min(mean, key=mean.get)
    print(f"learning-rate sweep: mean loss by multiplier {mean}, best {best}", flush=True)
    return best, rows


def fit_and_predict(points: list[dict], target: scaling.RunPlan) -> dict:
    c = [p["compute_6nd"] for p in points]
    loss = [p["val_loss"] for p in points]
    line = scaling.fit_power_law(c, loss)
    floor = scaling.fit_with_floor(c, loss)
    for p in points:
        p["off_the_line_percent"] = round(
            100 * (p["val_loss"] / scaling.predict(line, p["compute_6nd"]) - 1), 3
        )
    return {
        "fit_power_law": line | {"form": "loss = a * C^-b"},
        "fit_with_floor": floor | {"form": "loss = e + a * C^-b"},
        "prediction": {
            "run": target.name,
            "parameters": target.params,
            "tokens": target.tokens,
            "compute_6nd": target.compute,
            "loss_power_law": scaling.predict(line, target.compute),
            "loss_with_floor": scaling.predict(floor, target.compute),
            "main": "loss_power_law",
        },
    }


def draw(points: list[dict], fits: dict, path: Path, measured: dict | None = None) -> None:
    """Validation loss against compute on log-log axes: the five models, both fits and the
    prediction for the bigger model (and its measured loss, after step 7)."""
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter

    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(6.4, 4.2))
    c = np.array([p["compute_6nd"] for p in points])
    pred = fits["prediction"]
    grid = np.geomspace(c.min() / 1.5, pred["compute_6nd"] * 1.5, 100)
    ax.plot(
        grid,
        scaling.predict(fits["fit_power_law"], grid),
        color=plot.COLORS[0],
        label=f"loss = a C^-b, b = {fits['fit_power_law']['b']:.3f}",
    )
    ax.plot(
        grid,
        scaling.predict(fits["fit_with_floor"], grid),
        color=plot.COLORS[1],
        linestyle="--",
        label=f"with a floor, e = {fits['fit_with_floor']['e']:.2f}",
    )
    ax.scatter(c, [p["val_loss"] for p in points], color="black", zorder=3, label="models A to E")
    ax.scatter(
        [pred["compute_6nd"]],
        [pred["loss_power_law"]],
        marker="x",
        s=60,
        color=plot.COLORS[0],
        zorder=3,
        label=f"prediction for {pred['run']}",
    )
    if measured:
        ax.scatter(
            [pred["compute_6nd"]],
            [measured["val_loss"]],
            marker="o",
            s=50,
            facecolors="none",
            edgecolors=plot.COLORS[2],
            zorder=3,
            label=f"{pred['run']} measured",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Losses span a narrow range: label the log axis with plain numbers, not powers of ten.
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("training compute C = 6 N D (FLOPs)")
    ax.set_ylabel("validation loss (nats per token)")
    ax.legend(fontsize=8)
    plot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(ap)
    ap.add_argument("--no-sweep", action="store_true", help="use multiplier 1, skip the sweep")
    args = ap.parse_args()
    t0 = time.perf_counter()
    prepare(args)

    mult, sweep = (1.0, []) if args.no_sweep else lr_sweep(args)
    points = []
    for size in scaling.ladder():
        plan = scaling.plan_run(size, mult)
        r = run_or_load(plan, OUT / "step6_runs" / f"{plan.name}.json", args)
        points.append(
            {
                "run": plan.name,
                "parameters": r["model"]["parameters"],
                "tokens": r["training"]["tokens"],
                "compute_6nd": r["training"]["compute_6nd"],
                "val_loss": r["final"]["val_loss"],
                "fineweb_edu_loss": r["final"].get("fineweb_edu_loss"),
                "tokens_per_second": r["training"]["tokens_per_second_this_session"],
            }
        )
    target = scaling.plan_run(scaling.bigger(), mult)
    fits = fit_and_predict(points, target)
    for p in points:
        print(
            f"{p['run']}: N {p['parameters']:,}  C {p['compute_6nd']:.3g}  "
            f"loss {p['val_loss']:.4f}  off the line {p['off_the_line_percent']:+.2f}%"
        )
    print(f"prediction for {target.name}: {fits['prediction']}")
    result = {
        "lr_multiplier": mult,
        "lr_sweep": sweep,
        "lr_note": EDGE_NOTE
        if mult in (min(scaling.LR_MULTIPLIERS), max(scaling.LR_MULTIPLIERS)) and sweep
        else None,
        "points": points,
        **fits,
        "seconds_this_session": round(time.perf_counter() - t0, 1),
    }
    print(write_result(OUT / "step6_scaling.json", result))
    draw(points, fits, OUT / "step6_scaling.png")


if __name__ == "__main__":
    main()
