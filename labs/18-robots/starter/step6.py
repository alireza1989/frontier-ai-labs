# Same as solution/step6.py: nothing to write in this file.
"""Step 6: compare SmolVLA with ACT and Diffusion Policy: success, inference time and memory.

Run with ./run.sh step6 on the same GPU machine, after step 5. `./run.sh step6 --small` runs
a tiny version after `./run.sh step5 --small`.

Tier 0's checkpoints stay on the laptop (weights are not committed), so this step trains ACT
(chunk 50) and Diffusion Policy again with Tier 0's settings, on the same 50 demonstrations as
SmolVLA, for the same 6,000 steps, on this GPU. Then all three policies run on the same 100
starting positions, and their inference is timed on the same GPU in this one process.

Check: inference time per action chunk is measured on the same GPU for every policy. The
result file records the GPU of each measurement and whether they are all the same.

Writes step6_compare.json, step6_compare.png and the training logs in step6_logs/.
"""

from __future__ import annotations

import argparse
import json

from flab import plot, results_dir, write_result

from . import stats, train, vla
from .shared import SMALL, show

OUT = results_dir(__package__)
SMALL_POLICIES = (("act", "act_chunk50"), ("diffusion", "diffusion"))
LABELS = {"smolvla": "SmolVLA", "act_chunk50": "ACT, chunk 50", "diffusion": "Diffusion Policy"}


def paired(vla_summary: dict, other: dict) -> dict:
    """SmolVLA against another policy on the same starting positions."""
    a = [e["success"] for e in vla_summary["per_episode"]]
    b = [e["success"] for e in other["per_episode"]]
    diff = [
        x["max_reward"] - y["max_reward"]
        for x, y in zip(vla_summary["per_episode"], other["per_episode"], strict=True)
    ]
    lo, hi = stats.mean_interval(diff)
    return {
        "success": stats.paired_success_test(a, b),
        "coverage_difference": sum(diff) / len(diff),
        "coverage_difference_95": [lo, hi],
    }


def draw(rows: dict[str, dict], path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 4, figsize=(16, 3.8))
    fig.subplots_adjust(wspace=0.45)
    names = list(rows)
    xs = range(len(names))
    colors = [plot.COLORS[i] for i in range(len(names))]
    for ax, key, ci, label, scale in (
        (axes[0], "success_rate", "success_wilson_95", "success rate, % (95% Wilson)", 100),
        (axes[1], "mean_max_reward", "mean_max_reward_95", "mean best coverage (95%)", 1),
    ):
        y = [scale * rows[n][key] for n in names]
        lo = [y[i] - scale * rows[n][ci][0] for i, n in enumerate(names)]
        hi = [scale * rows[n][ci][1] - y[i] for i, n in enumerate(names)]
        ax.bar(xs, y, color=colors, yerr=[lo, hi], capsize=3, ecolor=plot.INK_SECONDARY)
        ax.set_ylabel(label, fontsize=8)
    # Linear scales, with each value printed on its bar: the policies differ by up to 35 times.
    ms = axes[2].bar(xs, [rows[n]["ms_per_chunk"] for n in names], color=colors)
    axes[2].bar_label(ms, fmt="%.1f", fontsize=8)
    axes[2].set_ylabel("ms per chunk, median of the timed calls", fontsize=8)
    peak = [rows[n]["peak_allocated_mib"] or 0 for n in names]
    mib = axes[3].bar(xs, peak, color=colors)
    axes[3].bar_label(mib, fmt="%.0f", fontsize=8)
    axes[3].set_ylabel("GPU memory at inference, MiB (most allocated)", fontsize=8)
    for ax in axes:
        ax.set_xticks(list(xs), [LABELS[n] for n in names], fontsize=8, rotation=15)
    plot.save(fig, path)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    vla_out = vla.WORK / "smolvla"
    if vla.training_state(vla_out, vla.STEPS) != "done":
        raise SystemExit(f"No finished SmolVLA run in {vla_out}. Run step 5 first.")

    checkpoints = {"smolvla": (train.checkpoint(vla_out), vla.TASK, vla_out)}
    training = {}
    for kind, name in SMALL_POLICIES:
        out = vla.WORK / name
        log = OUT / "step6_logs" / f"{name}.log"
        print(f"training {name} for {vla.STEPS} steps (log: {log})", flush=True)
        training[name] = vla.train_resumable(vla.small_command(kind, out), out, vla.STEPS, log)
        checkpoints[name] = (train.checkpoint(out), None, out)
    smolvla_train = vla.WORK / "smolvla_train.json"
    if smolvla_train.exists():
        training["smolvla"] = json.loads(smolvla_train.read_text())

    rows, summaries = {}, {}
    for name, (ckpt, task, out) in checkpoints.items():
        summary = vla.evaluate_cached(
            ckpt, vla.EVAL_EPISODES, task, vla.eval_cache(out, vla.EVAL_EPISODES)
        )
        summaries[name] = summary
        show(LABELS[name], summary)
        speed = vla.measure_inference(ckpt, task)
        print(
            f"   {speed['ms_per_chunk']:.1f} ms per chunk of {speed['actions_per_chunk']} on "
            f"{speed['gpu'] or speed['device']}, {speed['parameters'] / 1e6:.0f}M parameters",
            flush=True,
        )
        rows[name] = {k: v for k, v in summary.items() if k != "per_episode"}
        rows[name] |= speed | {"training": training.get(name)}

    same = vla.same_gpu(rows)
    print(f"every policy timed on the same GPU: {same}")
    comparisons = {
        name: paired(summaries["smolvla"], summaries[name]) for _, name in SMALL_POLICIES
    }
    for name, c in comparisons.items():
        s = c["success"]
        print(
            f"SmolVLA vs {name}: successes only SmolVLA {s['only_a']}, only {name} {s['only_b']} "
            f"(exact McNemar p = {s['p_value']:.3g}); coverage difference "
            f"{c['coverage_difference']:+.3f}"
        )
    draw(rows, OUT / "step6_compare.png")
    result = {
        "demonstrations": vla.EPISODES,
        "training_steps": vla.STEPS,
        "episodes": vla.EVAL_EPISODES,
        "same_gpu_for_every_policy": same,
        "policies": rows,
        "smolvla_vs": comparisons,
        "per_episode": {n: s["per_episode"] for n, s in summaries.items()},
        "small": SMALL,
    }
    print(f"wrote {write_result(OUT / 'step6_compare.json', result)}")


if __name__ == "__main__":
    main()
