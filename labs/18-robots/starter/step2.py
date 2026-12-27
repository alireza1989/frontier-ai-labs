# Same as solution/step2.py: nothing to write in this file.
"""Step 2: train ACT and Diffusion Policy on PushT and compare them over 50 episodes each.

Run with ./run.sh step2 (about 23 minutes on an M1 Pro: 12 minutes to train ACT, 8 to train
Diffusion Policy, then the evaluations). Writes step2_<policy>.json for each policy and logs
in step2_logs/. `--cross-check` also runs `lerobot-eval` on the ACT checkpoint and compares it
with this lab's loop (step2_crosscheck.json).

Both policies train for the same number of steps on the same data (train.py). Every
evaluation uses the same 50 starting positions (seeds 1000 to 1049).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from flab import results_dir, write_result

from . import policies, rollout, train
from .shared import (
    FIRST_SEED,
    MAX_STEPS,
    SMALL,
    STEPS,
    WORK,
    evaluate_checkpoint,
    seeds,
    show,
    summarise,
)

OUT = results_dir(__package__)


def ensure_trained(kind: str, name: str, **kw) -> tuple[Path, float | None]:
    out = WORK / name
    if train.checkpoint(out).exists():
        return train.checkpoint(out), None
    seconds = train.run_training(
        train.train_command(kind, out, STEPS, **kw), OUT / "step2_logs" / f"{name}.log"
    )
    return train.checkpoint(out), seconds


def cross_check(ckpt: Path) -> dict:
    """Run lerobot-eval and this lab's loop on the same episodes and compare."""
    n = 3 if SMALL else 10
    out = WORK / "lerobot_eval"
    cmd = [
        str(Path(__import__("sys").executable).with_name("lerobot-eval")),
        f"--policy.path={ckpt}", f"--policy.device={policies.device_name()}", "--env.type=pusht",
        f"--eval.n_episodes={n}", "--eval.batch_size=1", "--eval.use_async_envs=false",
        f"--seed={FIRST_SEED}", f"--output_dir={out}",
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    theirs = json.loads((out / "eval_info.json").read_text())["overall"]

    policy, pre, post = policies.load_policy(ckpt)
    env = rollout.make_env(MAX_STEPS)
    mine = summarise(
        rollout.evaluate(
            env, policies.make_predict(policy, pre, post), seeds(n), max_steps=MAX_STEPS
        )
    )
    return {
        "episodes": n,
        "lerobot_eval": {
            k: theirs[k] for k in ("pc_success", "avg_max_reward", "avg_sum_reward") if k in theirs
        },
        "this_lab": {
            "pc_success": 100 * mine["success_rate"],
            "avg_max_reward": mine["mean_max_reward"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cross-check", action="store_true")
    args = parser.parse_args()
    ckpts = {}
    for kind, name in (("act", "act_chunk50"), ("diffusion", "diffusion")):
        ckpt, seconds = ensure_trained(kind, name)
        ckpts[name] = ckpt
        print(
            f"{name}: "
            + (f"trained in {seconds:.0f} s" if seconds else "using the existing checkpoint")
        )
        summary = evaluate_checkpoint(ckpt) | {
            "policy": kind,
            "training_steps": STEPS,
            "training_seconds": seconds,
        }
        show(name, summary)
        print(f"   wrote {write_result(OUT / f'step2_{name}.json', summary)}")
    if args.cross_check:
        result = cross_check(ckpts["act_chunk50"])
        print(result)
        print(f"wrote {write_result(OUT / 'step2_crosscheck.json', result)}")


if __name__ == "__main__":
    main()
