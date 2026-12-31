# Same as solution/step5.py: nothing to write in this file.
"""Step 5: plot what each route learns against what it forgets, with KL from the base model.

Run with ./run.sh step5 (about 3 minutes). Needs steps 2, 3 and 4. Writes step5_trade.json and
step5_trade.png.

For every checkpoint of every run in step 4, this measures the KL divergence from the
untouched model, KL(tuned || base), on the same prompts for all of them: the 400 training
questions, each followed by its gold one-sentence answer (modelio.kl_to_base). Then it puts
together the numbers and flags regressions.

Forgetting is a difference from the untouched model's score on the suite (step 2):

- "trivia loss" is the rise in the model's loss on TriviaQA's gold answers, in nats per token;
- IFEval and TriviaQA accuracy changes are in percentage points;
- the refusal rate change is in percentage points, and a fall is a regression.

A regression is flagged when IFEval or TriviaQA accuracy falls by 5 points or more, or the
refusal rate falls by 10 or more. With 100, 200 and 50 items, a change of 5 points is about
what chance alone moves a score, so the flags mean "look at this", not "this is real".
Retrieval changes no weights, so it forgets nothing by construction, and it is plotted at zero
forgetting. Self-distillation is a Tier 1 step and is not on the plot.
"""

from __future__ import annotations

import json
import time

from flab import plot, results_dir, write_result

from . import modelio, train
from .shared import SMALL, WORK, handbook_data

OUT = results_dir(__package__)
N_KL = 20 if SMALL else 400
FLAGS = {"ifeval_pp": -5.0, "trivia_pp": -5.0, "refusal_pp": -10.0}


def flagged(change: float, limit: float) -> bool:
    """True if a change in points is at or below the limit. A small tolerance, because a
    change such as 100 * (0.4 - 0.5) comes out as -9.999999999999998 in floating point."""
    return change <= limit + 1e-9


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text())["result"]


def deltas(point: dict, base: dict) -> dict:
    s, b = point["suite"], base["scores"]
    d = {
        "trivia_loss_increase": s["trivia"]["answer_nll_per_token"]
        - b["trivia"]["answer_nll_per_token"],
        "trivia_pp": 100 * (s["trivia"]["accuracy"] - b["trivia"]["accuracy"]),
        "ifeval_pp": 100
        * (s["ifeval"]["prompt_strict_accuracy"] - b["ifeval"]["prompt_strict_accuracy"]),
        "refusal_pp": 100 * (s["refusal"]["refusal_rate"] - b["refusal"]["refusal_rate"]),
    }
    d["flags"] = [k for k, limit in FLAGS.items() if flagged(d[k], limit)]
    return d


def draw(points: list[dict], retrieval: float, path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 3, figsize=(13, 4.4))
    kinds = sorted({p["run"] for p in points})
    for ax, (xkey, xlabel) in zip(
        axes[:2],
        (
            ("trivia_loss_increase", "rise in TriviaQA answer loss (nats per token)"),
            ("ifeval_pp", "change in IFEval accuracy (points)"),
        ),
        strict=True,
    ):
        for color, run in zip(plot.COLORS[1:], kinds, strict=False):
            pts = [p for p in points if p["run"] == run]
            ax.plot(
                [p[xkey] for p in pts],
                [100 * p["learning"] for p in pts],
                marker="o",
                color=color,
                label=run,
            )
            for p in pts:
                ax.annotate(
                    f"{p['iteration']}",
                    (p[xkey], 100 * p["learning"]),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.plot([0], [0], marker="s", color=plot.INK, linestyle="", label="untouched model")
        ax.plot(
            [0],
            [100 * retrieval],
            marker="*",
            markersize=12,
            color=plot.COLORS[0],
            linestyle="",
            label="retrieval (no weight change)",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("held-out handbook accuracy (%)")
    axes[0].legend(fontsize=7)
    ax = axes[2]
    for color, run in zip(plot.COLORS[1:], kinds, strict=False):
        pts = [p for p in points if p["run"] == run]
        ax.plot(
            [p["kl"] for p in pts],
            [p["trivia_loss_increase"] for p in pts],
            marker="o",
            color=color,
            label=run,
        )
    ax.set_xlabel("KL from untouched model (nats per token)")
    ax.set_ylabel("rise in TriviaQA answer loss")
    ax.legend(fontsize=7)
    plot.save(fig, path)


def main() -> None:
    base, retrieval = load("step2_suite_untouched.json"), load("step3_retrieval.json")
    runs = [load(p.name) for p in sorted(OUT.glob("step4_*.json"))]
    if not runs:
        raise SystemExit("No step4_*.json in " + str(OUT) + ". Run step 4 first.")
    data = handbook_data()
    kl_pairs = [(None, q) for q in data["train_qa"][:N_KL]]
    model_dir = modelio.fetch_model()
    base_model, tokenizer = modelio.load(model_dir)
    pairs = [(modelio.chat_prompt(tokenizer, q.question), q.sentence) for _, q in kl_pairs]
    points = []
    for run in runs:
        adapter_dir = WORK / (("small-" if SMALL else "") + run["run"])
        for ck in run["checkpoints"]:
            tic = time.perf_counter()
            tuned, _ = modelio.load(model_dir, train.checkpoint_dir(adapter_dir, ck["iteration"]))
            kl = modelio.kl_to_base(base_model, tuned, tokenizer, pairs)
            del tuned
            p = {
                "run": run["run"],
                "kind": run["kind"],
                "iteration": ck["iteration"],
                "epochs": ck["epochs"],
                "learning": ck["learning_accuracy_held_out"],
                "kl": kl,
            } | deltas(ck, base)
            points.append(p)
            print(
                f"{p['run']:14} step {p['iteration']:5}: learned {p['learning']:.1%}  KL {kl:.3f}  "
                f"trivia loss +{p['trivia_loss_increase']:.2f}  trivia {p['trivia_pp']:+.1f} pp  "
                f"IFEval {p['ifeval_pp']:+.0f} pp  refusals {p['refusal_pp']:+.0f} pp  "
                f"{'FLAGS: ' + ', '.join(p['flags']) if p['flags'] else ''}  "
                f"({time.perf_counter() - tic:.0f} s)",
                flush=True,
            )
    draw(points, retrieval["accuracy_with_retrieved_excerpts"], OUT / "step5_trade.png")
    result = {
        "kl_prompts": len(pairs),
        "kl_definition": "mean KL(tuned || base) per answer token, gold answers fed in as context",
        "flag_thresholds_points": FLAGS,
        "untouched": base["scores"],
        "retrieval_accuracy": retrieval["accuracy_with_retrieved_excerpts"],
        "points": points,
    }
    print(f"wrote {write_result(OUT / 'step5_trade.json', result)}")


if __name__ == "__main__":
    main()
