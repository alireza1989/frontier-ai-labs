# Same as solution/step8.py: nothing to write in this file.
"""Step 8: three curves per GRPO run (mean reward, mean reply length, share of replies with a
self-check) and the raw replies saved along the way.

Run with ./run.sh step8 after step 7 (and again after steps 9 and 11 to add their runs). It
reads what the training runs recorded, so it needs no GPU:

- models/<run>/rollouts.jsonl: one line per rollout, written by the reward function as it scored
  the rollout (train.Recorder). Length is in tokens and counts the whole reply, up to and
  including "</answer>" or the end-of-text token. A self-check is a reply that tasks.has_self_check
  matches ("wait", "let me verify", "double-check", ...).
- models/<run>/samples/step-NNNNN.jsonl: every raw reply of the first rollout and of each rollout
  that crosses a multiple of 50 steps (tier1.toml sample_every).

Writes step8_curves.json (the curves of every finished run), step8_curves.png (one row per run,
three panels: no curve shares an axis with another) and step8_samples.json: for each saved step,
the first `--per-step` replies in full, so the behaviour shift can be read in real outputs.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import tier1_config as C
from .metrics import curve_summary

RUNS = ("countdown", "gsm8k", "gsm8k_fixed", "distill_rl")
PANELS = (
    ("reward_mean", "Mean reward"),
    ("length_mean", "Mean reply length (tokens)"),
    ("self_check_rate", "Replies with a self-check (share)"),
)


def plot(curves: dict[str, list[dict]], path) -> None:
    from flab import plot as fplot

    fplot.use_style()
    names = list(curves)
    fig, axes = fplot.plt.subplots(len(names), 3, figsize=(12, 3 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        steps = [r["step"] for r in curves[name]]
        for col, (key, label) in enumerate(PANELS):
            ax = axes[row][col]
            ax.plot(steps, [r[key] for r in curves[name]], marker="o", markersize=3)
            ax.set_title(f"{name}: {label}", fontsize=10)
            ax.set_xlabel("optimizer step at the start of the rollout")
    fig.tight_layout()
    print(f"wrote {fplot.save(fig, path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--per-step", type=int, default=16, help="replies kept per saved step")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    from .train import finished, rollouts, samples

    curves, summaries, kept = {}, {}, {}
    for name in RUNS:
        if finished(root, name) is None:
            continue
        curves[name] = rollouts(root, name)
        summaries[name] = curve_summary(curves[name])
        kept[name] = {str(step): rows[: a.per_step] for step, rows in samples(root, name).items()}
        c = summaries[name]
        print(
            f"{name}: reward {c['reward_mean']['first']:.3f} -> {c['reward_mean']['last']:.3f}, "
            f"length {c['length_mean']['first']:.0f} -> {c['length_mean']['last']:.0f} tokens, "
            f"self-checks {c['self_check_rate']['first']:.2f} -> {c['self_check_rate']['last']:.2f}"
        )
    if not curves:
        raise SystemExit("no finished GRPO run yet; run ./run.sh step7 first")
    plot(curves, out / "step8_curves.png")
    print(
        f"wrote {write_result(out / 'step8_curves.json', {'curves': curves, 'summary': summaries})}"
    )
    note = (
        "The first rollout (step 0) is the model before training; replies are in full, the first "
        f"{a.per_step} of each saved rollout (all {cfg['runs']['gsm8k']['generations']} replies "
        "to each prompt appear together)."
    )
    print(f"wrote {write_result(out / 'step8_samples.json', {'note': note, 'samples': kept})}")


if __name__ == "__main__":
    main()
