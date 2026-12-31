# Same as solution/step6.py: nothing to write in this file.
"""Step 6: on-policy distillation of Qwen3-8B into the SFT model, and its GPU-hours against GRPO's.

Ran on 31 December 2026 on one NVIDIA H100 80 GB (Google Cloud spot); README.md has the results.

Run with ./run.sh step6 on the GPU machine after step 4 (it needs the SFT, DPO and GRPO models).
./run.sh step6 --smoke runs it on step 4's tiny smoke models.

1. Check that the teacher and the student share a tokenizer (train.same_tokenizer). TRL's
   DistillationTrainer only compares vocabulary sizes.
2. Train. TRL's DistillationTrainer (TRL 1.20.0) samples one completion per GSM8K train prompt
   from the student, with vLLM in colocate mode and GRPO's length and temperature, and trains the
   student to match the teacher's next-token distribution on those tokens. tier1.toml sets
   beta = 1.0, which TRL documents as the reverse KL. Full fine-tuning, GRPO's learning rate.
3. Curves. GSM8K accuracy of every snapshot of the distillation run and of step 4's GRPO run,
   against the GPU-hours spent to reach it. Each curve starts at 0 hours with the model the run
   started from (SFT for distillation, DPO for GRPO).
4. The compute ratio. The target is the GSM8K score of GRPO's last snapshot; each method's cost
   is the GPU-hours at its first snapshot that reaches the target (scoreboard.hours_to_reach).
   If distillation never reaches it, the step says so and gives no ratio.

Writes step6_distill.json and step6_curves.png.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from flab import write_result

from . import config as C
from .scoreboard import headline, hours_to_reach, run_eval


def curve(run: str, cfg: dict, root: Path, package: str) -> list[dict]:
    """GSM8K accuracy against GPU-hours for one run, from its start model and snapshots."""
    from .scoreboard import model_ref
    from .train import finished, snapshots

    start = C.START[run]
    first = run_eval(start, model_ref(start, cfg, root), cfg, root, package, ("gsm8k",))
    points = [{"step": 0, "gpu_hours": 0.0, "model": start, "gsm8k": _acc(first)}]
    snaps = snapshots(root, run)
    for snap in snaps:
        label = f"curves/{run}/{Path(snap['path']).name}"
        scored = run_eval(label, (snap["path"], None), cfg, root, package, ("gsm8k",))
        points.append(
            {
                "step": snap["step"],
                "gpu_hours": snap["train_seconds"] / 3600,
                "model": label,
                "gsm8k": _acc(scored),
            }
        )
    done = finished(root, run)
    if not snaps or snaps[-1]["step"] != done["global_step"]:  # add the final model
        scored = run_eval(run, model_ref(run, cfg, root), cfg, root, package, ("gsm8k",))
        points.append(
            {
                "step": done["global_step"],
                "gpu_hours": done["gpu_hours"],
                "model": run,
                "gsm8k": _acc(scored),
            }
        )
    return points


def _acc(scored: dict) -> float:
    return headline("gsm8k", scored["gsm8k"]["summary"])


def plot_curves(curves: dict[str, list[dict]], target: float, path: Path) -> None:
    from flab import plot

    plot.use_style()
    fig, ax = plot.plt.subplots()
    names = {"grpo": "GRPO (from DPO)", "distill": "On-policy distillation (from SFT)"}
    for run, points in curves.items():
        ax.plot(
            [p["gpu_hours"] for p in points],
            [100 * p["gsm8k"] for p in points],
            marker="o",
            label=names[run],
        )
    ax.axhline(100 * target, color=plot.INK_SECONDARY, linestyle="--", linewidth=1)
    ax.set_xlabel("GPU-hours of this stage (one GPU)")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_title("GSM8K against training compute")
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

    from .train import (
        finished,
        load_tokenizer,
        same_tokenizer,
        start_model,
        teacher_model,
        train_stage,
    )

    for stage in ("sft", "dpo", "grpo"):
        if finished(root, stage) is None:
            sys.exit(f"step 6 needs step 4's {stage} model; run ./run.sh step4 first")

    if a.train_only or not C.on_gpu(cfg):
        meta = train_stage("distill", cfg, root, stop_after=a.stop_after)
        if "stopped_at" in meta:
            print(f"distill: stopped after step {meta['stopped_at']}; rerun to resume")
            return
        if a.train_only:
            return
    else:
        cmd = [sys.executable, "-m", f"{__package__}.step6", "--train-only"]
        subprocess.run(cmd + (["--smoke"] if a.smoke else []), check=True)
    meta = finished(root, "distill")

    teacher_ref = teacher_model(cfg, root)
    shared = same_tokenizer(
        load_tokenizer(start_model("distill", cfg, root)), load_tokenizer(teacher_ref)
    )
    curves = {run: curve(run, cfg, root, __package__) for run in ("grpo", "distill")}
    target = curves["grpo"][-1]["gsm8k"]
    hours = {
        run: hours_to_reach([(p["gpu_hours"], p["gsm8k"]) for p in pts], target)
        for run, pts in curves.items()
    }
    ratio = None
    if (
        hours["distill"] is not None and hours["grpo"]
    ):  # GRPO's is 0 only if DPO already scored that
        ratio = hours["distill"] / hours["grpo"]
    dpo_hours = finished(root, "dpo")["gpu_hours"]
    for run, pts in curves.items():
        print(
            f"{run}: "
            + ", ".join(f"{p['gpu_hours']:.2f} h -> {100 * p['gsm8k']:.1f}%" for p in pts)
        )
    goal = f"{100 * target:.1f}%"
    if hours["distill"] is None:
        print(f"distillation did not reach GRPO's {goal} in its {meta['global_step']} steps")
    else:
        h = hours
        print(f"GPU-hours to {goal}: GRPO {h['grpo']:.2f}, distillation {h['distill']:.2f}")

    plot_curves(curves, target, out / "step6_curves.png")
    result = {
        "teacher": {"model": teacher_ref[0], "revision": teacher_ref[1]},
        "shared_tokenizer": shared,
        "target_gsm8k": target,
        "target_from": curves["grpo"][-1]["model"],
        "gpu_hours_to_target": hours,
        "ratio_distill_over_grpo": ratio,
        "grpo_hours_note": "GRPO's hours exclude the DPO stage before it",
        "dpo_gpu_hours": dpo_hours,
        "curves": curves,
        "record": meta,
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step6_distill.json', result)}")


if __name__ == "__main__":
    main()
