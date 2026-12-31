# Same as solution/step5.py: nothing to write in this file.
"""Step 5: fine-tune an open VLA. SmolVLA on 50 PushT demonstrations, then 100 test episodes.

Run with ./run.sh step5 on a Linux machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). `./run.sh step5 --small` runs a few training steps and 3 short episodes to check that
everything works, and writes nothing to results/.

The model is lerobot/smolvla_base, fine-tuned with LeRobot's own `lerobot-train` on the first
50 episodes of lerobot/pusht for 6,000 steps of 32 frames (vla.py has the command and why).
Training saves a checkpoint every 1,000 steps; if it stops, running the step again resumes
from the last one, and an evaluation that has finished is not run again. The evaluation is
this lab's own loop (rollout.py, cross-checked against lerobot-eval in step 2) on starting
positions 1000 to 1099, with PushT's task sentence as the instruction.

Writes step5_smolvla.json and the training log in step5_logs/.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import policies, train, vla
from .shared import SMALL, show

OUT = results_dir(__package__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="train without bfloat16 autocast (the VLM still loads in bfloat16)",
    )
    args = parser.parse_args()
    device = policies.device_name()
    if device != "cuda" and not SMALL:
        raise SystemExit(
            f"Step 5 needs an NVIDIA GPU (found {device}). `./run.sh step5 --small` runs a tiny "
            "version anywhere."
        )
    revisions = vla.hub_revisions()
    print("Hub revisions:", revisions, flush=True)

    out = vla.WORK / "smolvla"
    cmd = vla.smolvla_command(out, device=device, bf16=not args.fp32)
    print(f"training SmolVLA for {vla.STEPS} steps (log: {OUT / 'step5_logs' / 'smolvla.log'})")
    training = vla.train_resumable(cmd, out, vla.STEPS, OUT / "step5_logs" / "smolvla.log")
    print(f"trained in {training['seconds']:.0f} s over {training['attempts']} attempt(s)")

    summary = vla.evaluate_cached(
        train.checkpoint(out),
        vla.EVAL_EPISODES,
        vla.TASK,
        vla.eval_cache(out, vla.EVAL_EPISODES),
    )
    show("SmolVLA", summary)
    result = {
        "policy": "smolvla",
        "base_model": {"repo": vla.SMOLVLA_REPO, "revision": vla.SMOLVLA_REVISION},
        "vlm": {"repo": vla.VLM_REPO, "revision": vla.VLM_REVISION},
        "dataset": {"repo": train.DATASET, "revision": vla.DATASET_REVISION},
        "hub_revisions_found": revisions,
        "demonstrations": vla.EPISODES,
        "task": vla.TASK,
        "training_steps": vla.STEPS,
        "batch_size": vla.BATCH,
        # The setting the run trained with, from its checkpoint (a resumed run keeps its own).
        # It covers training only: evaluation runs without autocast.
        "mixed_precision": vla.mixed_precision(out),
        "training_command": ["lerobot-train", *cmd[1:]],
        "training": training,
        "small": SMALL,
        **summary,
    }
    print(f"wrote {write_result(OUT / 'step5_smolvla.json', result)}")


if __name__ == "__main__":
    main()
