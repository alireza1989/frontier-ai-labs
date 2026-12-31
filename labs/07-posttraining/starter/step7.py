# Same as solution/step7.py: nothing to write in this file.
"""Step 7: LoRA against full fine-tuning for the GRPO stage: reward curves and final scores.

Ran on 31 December 2026 on one NVIDIA H100 80 GB (Google Cloud spot); README.md has the results.

Run with ./run.sh step7 on the GPU machine after step 4 (it starts from the DPO model and compares
with step 4's GRPO run). ./run.sh step7 --smoke runs it on step 4's tiny smoke models.

The LoRA run is step 4's GRPO run with LoRA adapters (rank and alpha from tier1.toml, on every
linear layer) instead of updating every weight. Everything else is the same: prompts, steps,
batch, samples per prompt, sampling, seed. config.check refuses a config where anything else
differs, or where LoRA's learning rate is not higher than full fine-tuning's (the course's check:
at the same learning rate LoRA looks worse for the wrong reason).

Compares the mean reward per optimizer step from both training logs (TRL logs it every
`logging_steps`), the GPU-hours and peak memory of both runs, and the scoreboard of both final
models (scored by step 5's code, so the numbers match step 5's table).

Writes step7_lora_vs_full.json and step7_reward_curves.png.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from flab import write_result

from . import config as C
from .scoreboard import benchmarks_for, headline, model_ref, run_eval


def reward_curve(log_history: list[dict]) -> list[dict]:
    """(step, mean reward) from a GRPO trainer's log, one point per logging step."""
    return [{"step": e["step"], "reward": e["reward"]} for e in log_history if "reward" in e]


def tail_mean(points: list[dict], n: int = 5) -> float | None:
    """The mean reward of the last n logged points, a less noisy end value than the last one."""
    tail = [p["reward"] for p in points[-n:]]
    return sum(tail) / len(tail) if tail else None


def plot_rewards(curves: dict[str, list[dict]], path: Path) -> None:
    from flab import plot

    plot.use_style()
    fig, ax = plot.plt.subplots()
    for name, points in curves.items():
        ax.plot([p["step"] for p in points], [p["reward"] for p in points], label=name)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("mean GSM8K reward of the sampled completions")
    ax.set_title("GRPO reward: LoRA against full fine-tuning")
    ax.legend()
    print(f"wrote {plot.save(fig, path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true", help="tiny random models (tier1.toml [smoke])")
    p.add_argument("--train-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--stop-after", type=int, help="stop training after N steps (to test resuming)")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)

    from .train import finished, train_stage

    for stage in ("dpo", "grpo"):
        if finished(root, stage) is None:
            sys.exit(f"step 7 needs step 4's {stage} model; run ./run.sh step4 first")

    if a.train_only or not C.on_gpu(cfg):
        meta = train_stage("grpo_lora", cfg, root, stop_after=a.stop_after)
        if "stopped_at" in meta:
            print(f"grpo_lora: stopped after step {meta['stopped_at']}; rerun to resume")
            return
        if a.train_only:
            return
    else:
        cmd = [sys.executable, "-m", f"{__package__}.step7", "--train-only"]
        subprocess.run(cmd + (["--smoke"] if a.smoke else []), check=True)

    runs = {"full": "grpo", "lora": "grpo_lora"}
    benchmarks = benchmarks_for(cfg)
    summary = {}
    curves = {}
    for name, stage in runs.items():
        meta = finished(root, stage)
        scored = run_eval(stage, model_ref(stage, cfg, root), cfg, root, __package__, benchmarks)
        curves[name] = reward_curve(meta["log_history"])
        summary[name] = {
            "stage": stage,
            "lr": cfg[stage]["lr"],
            "lora": {"rank": cfg[stage]["rank"], "alpha": cfg[stage]["alpha"]}
            if stage == "grpo_lora"
            else None,
            "gpu_hours": meta["gpu_hours"],
            "peak_torch_allocated_gib": meta["peak_torch_allocated_gib"],
            "final_reward_mean_last5": tail_mean(curves[name]),
            "scores": {b: headline(b, scored[b]["summary"]) for b in benchmarks},
        }
    for name, s in summary.items():
        scores = ", ".join(f"{b} {100 * v:.1f}" for b, v in s["scores"].items())
        end = s["final_reward_mean_last5"]
        end_text = "-" if end is None else f"{end:.3f}"
        print(
            f"{name}: lr {s['lr']:g}, {s['gpu_hours']:.2f} GPU-h, end reward {end_text}, {scores}"
        )
    plot_rewards(curves, out / "step7_reward_curves.png")
    result = {"runs": summary, "reward_curves": curves, "config": cfg}
    print(f"wrote {write_result(out / 'step7_lora_vs_full.json', result)}")


if __name__ == "__main__":
    main()
