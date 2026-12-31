# Same as solution/step9.py: nothing to write in this file.
"""Step 9: rerun step 7's GSM8K run with Dr. GRPO's loss normalization and DAPO's clip-higher, and
compare length growth and stability.

Run with ./run.sh step9 on the GPU machine after step 7. The rerun (tier1.toml [runs.gsm8k_fixed])
changes only three settings, which tier1_config.check enforces:

- loss_type "grpo" -> "dr_grpo": each reply's token losses are summed and divided by a constant
  (max_completion_length) instead of the reply's own length. Averaging per reply gives each token
  of a short reply more weight, which favours short right answers and long wrong ones; that is the
  length bias Dr. GRPO removes. See TRL 1.20.0's `_compute_loss` in grpo_trainer.py.
- scale_rewards "group" -> "none": advantages are reward minus the group mean, no longer divided by
  the group's standard deviation (Dr. GRPO's second change).
- epsilon_high 0.2 -> 0.28: the probability ratio may rise to 1.28 before clipping, so tokens the
  model rarely picks can gain more per step (DAPO's clip-higher). It only matters because each
  rollout feeds 4 optimizer steps; with one, the ratio is always 1.

With dr_grpo the loss is divided by 1,024 for every reply, not by its length, and without the
division by the standard deviation the advantages are smaller too, so the gradients are smaller.
AdamW rescales each update by the gradient's running size, so this changes the gradient norm much
more than the size of the steps the weights take (in the run the gradient norm was about 14 times
smaller on average while the reward rose as fast).

Compares, from both runs' rollout records and training logs: reward and length at the start and
end, the length's slope over the run (tokens per 100 steps, least squares), how jumpy the reward
curve is (mean absolute change between rollouts), the share of tokens clipped (TRL's
clip_ratio/* logs) and the largest gradient norm. Writes step9_gsm8k_fixed.json, step9_fixes.json
and step9_fixes.png.
"""

from __future__ import annotations

from flab import write_result

from . import tier1_config as C
from .metrics import curve_summary, roughness
from .step7 import parser, run_stage


def slope(xs: list[float], ys: list[float]) -> float | None:
    """Least-squares slope of ys against xs."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    return None if var == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var


def log_stats(log_history: list[dict]) -> dict:
    """Clipping and gradient norms from a TRL training log."""

    def mean_of(key):
        vals = [e[key] for e in log_history if key in e]
        return sum(vals) / len(vals) if vals else None

    norms = [e["grad_norm"] for e in log_history if "grad_norm" in e]
    return {
        "clip_ratio_region_mean": mean_of("clip_ratio/region_mean"),
        "clip_ratio_high_mean": mean_of("clip_ratio/high_mean"),
        "clip_ratio_low_mean": mean_of("clip_ratio/low_mean"),
        "grad_norm_max": max(norms) if norms else None,
        "grad_norm_mean": sum(norms) / len(norms) if norms else None,
    }


def compare(runs: dict[str, dict]) -> dict:
    out = {}
    for name, r in runs.items():
        lines = r["rollouts"]
        steps = [x["step"] for x in lines]
        s = slope(steps, [x["length_mean"] for x in lines])
        out[name] = {
            "curves": curve_summary(lines),
            "length_slope_per_100_steps": None if s is None else 100 * s,
            "reward_roughness": roughness([x["reward_mean"] for x in lines]),
            "truncated_rate_last": lines[-1]["truncated_rate"] if lines else None,
            "gpu_hours": r["record"]["gpu_hours"],
            **log_stats(r["record"]["log_history"]),
        }
    return out


def plot(runs: dict[str, dict], path) -> None:
    from flab import plot as fplot

    fplot.use_style()
    fig, axes = fplot.plt.subplots(1, 3, figsize=(12, 3.2))
    labels = {"gsm8k": "GRPO (step 7)", "gsm8k_fixed": "Dr. GRPO loss + clip-higher (step 9)"}
    for name, r in runs.items():
        steps = [x["step"] for x in r["rollouts"]]
        for ax, key in zip(axes, ("reward_mean", "length_mean", "self_check_rate"), strict=True):
            ax.plot(
                steps, [x[key] for x in r["rollouts"]], marker="o", markersize=3, label=labels[name]
            )
    for ax, title in zip(
        axes, ("Mean reward", "Mean reply length (tokens)", "Self-check share"), strict=True
    ):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("optimizer step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    print(f"wrote {fplot.save(fig, path)}")


def main() -> None:
    a = parser(__doc__, ("gsm8k_fixed",)).parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    from .step7 import stage_result
    from .train import finished

    if finished(root, "gsm8k") is None:
        raise SystemExit("step 9 compares with step 7's GSM8K run; run ./run.sh step7 first")
    print("== step 9: gsm8k_fixed", flush=True)
    fixed = run_stage("gsm8k_fixed", a, cfg, root, out, step="step9")
    if fixed is None or a.in_process:
        return
    runs = {
        "gsm8k": stage_result("gsm8k", finished(root, "gsm8k"), cfg, root),
        "gsm8k_fixed": fixed,
    }
    table = compare(runs)
    for name, row in table.items():
        c = row["curves"]
        print(
            f"{name}: reward {c['reward_mean']['first']:.3f} -> {c['reward_mean']['last']:.3f}, "
            f"length {c['length_mean']['first']:.0f} -> {c['length_mean']['last']:.0f} tokens"
        )
    plot(runs, out / "step9_fixes.png")
    changed = {k: [cfg["runs"]["gsm8k"][k], cfg["runs"]["gsm8k_fixed"][k]] for k in C.FIXES}
    result = {"changed_settings": changed, "comparison": table, "config": cfg}
    print(f"wrote {write_result(out / 'step9_fixes.json', result)}")


if __name__ == "__main__":
    main()
