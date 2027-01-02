# Same as solution/step10.py: nothing to write in this file.
"""Step 10: run d1's diffu-GRPO on LLaDA-8B-Instruct for Countdown, and compare the learning curve
with lab 08's autoregressive GRPO run.

Run with ./run.sh step10 on a Linux machine with NVIDIA GPUs (it ran on 4 A100s with 40 GB each).
It runs in its own environment, tier2-d1/, with the versions d1 pins (torch 2.6.0, transformers
4.49.0, TRL at one commit, PEFT 0.15.1, bitsandbytes 0.45.3, DeepSpeed 0.16.4).

    ./run.sh step10 train --max-steps=N   d1's training, on every GPU (resumes from a checkpoint)
    ./run.sh step10 eval                  d1's Countdown evaluation of LLaDA and the last checkpoint
    ./run.sh step10 report                the summary and the plot, from the logs (no GPU)

Training is d1's own code and config (d1.py says where it comes from); the only settings changed
from d1's Countdown run are the number of GPUs (so the batch), the number of steps, how often a
checkpoint is saved, and that it reports to no service. The evaluation is d1's eval.py and its
Countdown parser, on d1's 256 test problems, with d1's decoding (256 tokens, 128 steps, blocks of
32, greedy).

The reward log (`d1_train.py`) goes to outputs/step10/logs/ and stays there (it holds every
completion, tens of MB). `report` writes results/step10_diffu_grpo.json, step10_curves.png and
step10_samples.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import d1

OUT = results_dir(__package__)
WORK = Path("outputs") / "step10"
LOGS = WORK / "logs"
RUN = WORK / "run"
EVAL = WORK / "eval"
SAVE_STEPS = 64  # a multiple of num_iterations (8), as d1's script asks
COUNTDOWN_REVISION = "408f70d177020686d34a56bba5952feb45aaaee4"  # the revision lab 08 used
LAB08 = Path("..") / "08-thinking" / "results" / "step7_countdown.json"


def llada_path() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(d1.LLADA_REPO, revision=d1.LLADA_REVISION)


def gpu_count() -> int:
    import torch

    return torch.cuda.device_count()


def accelerate_config(root: Path, gpus: int) -> Path:
    """d1's accelerate.yaml (DeepSpeed ZeRO-2, bf16), with num_processes set to this machine's
    GPU count."""
    text = (root / "diffu-grpo" / "accelerate.yaml").read_text()
    assert "num_processes: 8" in text
    path = WORK / "accelerate.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("num_processes: 8", f"num_processes: {gpus}"))
    return path.resolve()


def train(max_steps: int) -> None:
    root = d1.fetch().resolve()  # the command runs in d1's folder, so every path is absolute
    gpus = gpu_count()
    model = llada_path()
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--config_file",
        str(accelerate_config(root, gpus)),
        "--main_process_port",
        "12346",
        str(Path(__file__).with_name("d1_train.py")),
        "--config",
        str(root / "diffu-grpo" / "slurm_scripts" / "train.yaml"),
        "--model_path",
        model,
        "--num_iterations",
        str(d1.NUM_ITERATIONS),
        "--dataset",
        "countdown",
        "--run_name",
        "countdown_base_bs12",
        "--output_dir",
        str(RUN.resolve()),
        "--report_to",
        "none",
        "--max_steps",
        str(max_steps),
        "--save_steps",
        str(SAVE_STEPS),
        "--save_total_limit",
        "2",
    ]
    env = {
        **os.environ,
        "D1_GRPO_DIR": str((root / "diffu-grpo").resolve()),
        "D1_LOG_DIR": str(LOGS.resolve()),
        "D1_COUNTDOWN_REVISION": COUNTDOWN_REVISION,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # less fragmentation in 40 GB
    }
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=root / "diffu-grpo")


def last_checkpoint() -> Path:
    found = sorted(RUN.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not found:
        raise SystemExit(f"no checkpoint in {RUN}: run ./run.sh step10 train first")
    return found[-1]


def evaluate(name: str, checkpoint: Path | None) -> None:
    """d1's eval.py on its 256 Countdown problems, one process per GPU, then d1's parser."""
    path = OUT / "step10" / f"eval_{name}.json"
    if path.exists() and os.environ.get("FLAB_FORCE") != "1":
        print(f"{path} exists, skipping")
        return
    root = d1.fetch().resolve()
    gpus = gpu_count()
    out_dir = (EVAL / name).resolve()
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(gpus),
        "--master_port",
        "29411",
        "eval.py",
        "--dataset",
        "countdown",
        "--batch_size",
        "8",
        "--gen_length",
        "256",
        "--output_dir",
        str(out_dir),
        "--model_path",
        llada_path(),
    ]
    if checkpoint is not None:
        cmd += ["--checkpoint_path", str(checkpoint.resolve())]
    subprocess.run(cmd, check=True, cwd=root / "eval")

    sys.path.insert(0, str((root / "eval").resolve()))
    from parse_and_get_acc import parse_countdown_answers  # d1's parser

    files = sorted(out_dir.glob("countdown_*_generations.json"))
    correct = processed = tokens = 0
    items, wall = [], []
    for f in files:
        data = json.loads(f.read_text())
        c, p, detail, t = parse_countdown_answers(json_data=data)
        correct, processed, tokens = correct + c, processed + p, tokens + t
        items += detail
        wall.append(data["metrics"]["wall_time"])
    write_result(
        path,
        {
            "model": d1.LLADA_REPO,
            "revision": d1.LLADA_REVISION,
            "checkpoint": checkpoint.name if checkpoint else None,
            "checkpoint_step": int(checkpoint.name.split("-")[1]) if checkpoint else 0,
            "problems": processed,
            "correct": correct,
            "accuracy": correct / processed,
            "gen_length": 256,
            "diffusion_steps": 128,
            "block_length": 32,
            "mean_seconds_per_batch_of_8": sum(wall) / len(wall),
            "gpus": gpus,
            "d1_commit": d1.D1_COMMIT,
            "items": items,
        },
    )
    print(f"{name}: {correct} of {processed} correct")


def lab08_rollouts() -> list[dict]:
    """Lab 08's Countdown GRPO run: one row per rollout of 256 replies, with the GPU-hours so far
    summed from the trainer's step times."""
    result = json.loads(LAB08.read_text())["result"]
    step_time = {
        h["step"]: h["step_time"] for h in result["record"]["log_history"] if "step_time" in h
    }
    rows, so_far = [], 0
    for r in result["rollouts"]:
        so_far += r["n"]
        rows.append(
            {
                "step": r["step"],
                "completions_so_far": so_far,
                "gpu_hours": sum(t for s, t in step_time.items() if s <= r["step"] + 1) / 3600,
                "reward_mean": r["reward_mean"],
                "correct_rate": r["correct_rate"],
                "length_mean": r["length_mean"],
            }
        )
    return rows


def report() -> None:
    calls = d1.read_reward_log(LOGS)
    if not calls:
        raise SystemExit(f"no reward log in {LOGS}: run ./run.sh step10 train first")
    gpus = len({c["rank"] for c in calls})
    rows = d1.rollouts(calls)
    for r in rows:
        r["gpu_hours"] = r["hours"] * gpus
    trainer = [
        json.loads(x) for x in (LOGS / "trainer_log.jsonl").read_text().splitlines() if x.strip()
    ]
    steps = [t for t in trainer if "reward" in t]  # one row per rollout round (every 8 steps)
    final_step = max(t["step"] for t in trainer if "loss" in t)
    lab08 = lab08_rollouts()
    window = 25  # rollouts of d1 in one point of the smoothed curve
    evals = {
        name: json.loads((OUT / "step10" / f"eval_{name}.json").read_text())["result"]
        for name in ("base", "final")
        if (OUT / "step10" / f"eval_{name}.json").exists()
    }
    summary = {
        "what": "d1's diffu-GRPO on LLaDA-8B-Instruct for Countdown (3 numbers), d1's config on "
        f"{gpus} GPUs, against lab 08's GRPO run on Qwen3-1.7B-Base (Countdown with 3 or 4 "
        "numbers).",
        "scale": {
            "gpus": gpus,
            "paper_gpus": d1.PAPER_GPUS,
            "optimizer_steps": final_step,
            "paper_steps": d1.PAPER_STEPS,
            "completions_per_step": d1.completions_per_step(gpus),
            "paper_completions_per_step": d1.completions_per_step(d1.PAPER_GPUS),
            "completions_sampled": rows[-1]["completions_so_far"],
            "paper_completions_sampled": d1.PAPER_STEPS
            // d1.NUM_ITERATIONS
            * d1.completions_per_step(d1.PAPER_GPUS),
            "training_hours": rows[-1]["hours"],
            "training_gpu_hours": rows[-1]["gpu_hours"],
        },
        "d1": {
            "rollouts": len(rows),
            "reward_mean": d1.first_last(rows, "reward_mean", window),
            "correct_rate": d1.first_last(rows, "correct_rate", window),
            "answer_block_rate": d1.first_last(rows, "answer_block_rate", window),
            "completion_length": d1.first_last(steps, "completion_length", window // 2),
            "kl_last": d1.first_last([t for t in trainer if "kl" in t], "kl", 8 * window)["last"],
            "zero_std_ratio": d1.first_last(steps, "zero_std_ratio", window // 2),
            "window_rollouts": window,
        },
        "lab08": {
            "rollouts": len(lab08),
            "reward_mean": d1.first_last(lab08, "reward_mean", 3),
            "correct_rate": d1.first_last(lab08, "correct_rate", 3),
            "completions_sampled": lab08[-1]["completions_so_far"],
            "training_gpu_hours": lab08[-1]["gpu_hours"],
            "window_rollouts": 3,
        },
        "eval_paired": paired(evals),
        "eval": {
            k: {
                x: v[x]
                for x in ("checkpoint", "checkpoint_step", "problems", "correct", "accuracy")
            }
            for k, v in evals.items()
        },
        "rollouts": rows,
        "lab08_rollouts": lab08,
        "trainer_steps": [
            {
                k: t.get(k)
                for k in (
                    "step",
                    "reward",
                    "completion_length",
                    "kl",
                    "zero_std_ratio",
                    "clip_ratio",
                )
            }
            for t in steps
        ],
    }
    write_result(OUT / "step10_diffu_grpo.json", summary)
    write_samples(calls, gpus)
    plot(rows, lab08, window, OUT / "step10_curves.png")
    print(json.dumps({k: summary[k] for k in ("scale", "eval")}, indent=1))


def paired(evals: dict) -> dict | None:
    """How the base model and the last checkpoint did on the same 256 problems."""
    if set(evals) != {"base", "final"}:
        return None
    base = {i["question"]: i["is_correct"] for i in evals["base"]["items"]}
    final = {i["question"]: i["is_correct"] for i in evals["final"]["items"]}
    assert base.keys() == final.keys()
    return {
        "both_right": sum(base[q] and final[q] for q in base),
        "only_base_right": sum(base[q] and not final[q] for q in base),
        "only_final_right": sum(final[q] and not base[q] for q in base),
        "both_wrong": sum(not base[q] and not final[q] for q in base),
    }


def write_samples(calls: list[dict], gpus: int) -> None:
    """The first and last rollouts' completions (every GPU's micro-batch), in full.

    `trainer_step` is d1's micro-step counter as logged. It restarted at 0 when the run resumed
    from its probe's checkpoint (d1 does not save it), so it reads 32 too low after the resume;
    `micro_step` undoes that (d1.true_micro_steps) and `global_step` is the optimizer step it
    belongs to (two micro-steps a step)."""
    fixed = {}
    for rank in {c["rank"] for c in calls}:
        mine = [c for c in calls if c["rank"] == rank]
        for c, step in zip(
            mine, d1.true_micro_steps([c["trainer_step"] for c in mine]), strict=True
        ):
            fixed[id(c)] = step
    picks = calls[:gpus] + calls[-gpus:]
    rows = [
        {
            "trainer_step": c["trainer_step"],
            "micro_step": fixed[id(c)],
            "global_step": fixed[id(c)] // d1.GRAD_ACCUM,
            **{k: c[k] for k in ("rank", "numbers", "targets", "rewards", "completions")},
        }
        for c in picks
    ]
    note = (
        "trainer_step is d1's micro-step counter as logged; it restarted at 0 when the run resumed "
        "from the 16-step probe's checkpoint, so it is 32 too low for every call after the resume. "
        "micro_step corrects it and global_step is the optimizer step (two micro-steps a step)."
    )
    write_result(OUT / "step10_samples.json", {"note": note, "calls": rows})


def plot(rows: list[dict], lab08: list[dict], window: int, path: Path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x in zip(axes, ("completions_so_far", "gpu_hours"), strict=True):
        dx = d1.window_means(rows, x, window)
        ax.plot(
            dx, d1.window_means(rows, "correct_rate", window), label="LLaDA-8B, diffu-GRPO (d1)"
        )
        ax.plot(
            [r[x] for r in lab08],
            [r["correct_rate"] for r in lab08],
            label="Qwen3-1.7B-Base, GRPO (lab 08)",
        )
        ax.set_xlabel(
            "completions sampled" if x == "completions_so_far" else "GPU-hours (A100 40 GB)"
        )
        ax.set_ylabel("share of completions correct")
        ax.set_ylim(0, 1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("GPU-hours, A100 40 GB (log scale)")
    axes[0].legend()
    fig.suptitle(f"Countdown: share correct per rollout (d1: mean of {window} rollouts a point)")
    fplot.save(fig, path)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("stage", nargs="?", default="all", choices=["all", "train", "eval", "report"])
    p.add_argument("--max-steps", type=int, default=1024, help="optimizer steps to train for")
    a = p.parse_args()
    if a.stage in ("all", "train"):
        train(a.max_steps)
    if a.stage in ("all", "eval"):
        evaluate("base", None)
        evaluate("final", last_checkpoint())
    if a.stage in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
