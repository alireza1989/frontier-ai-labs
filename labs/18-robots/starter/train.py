# Same as solution/train.py: nothing to write in this file.
"""Train ACT and Diffusion Policy on PushT by running `lerobot-train`, the course's own command."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from .policies import device_name

DATASET = "lerobot/pusht"
STEPS = 2000
BATCH = 32
# DDIM sampling with 10 steps instead of 100 and a U-Net a third of the width: see NOTES.md.
DIFFUSION_FLAGS = [
    "--policy.horizon=16",
    "--policy.n_action_steps=8",
    "--policy.drop_n_last_frames=7",
    "--policy.noise_scheduler_type=DDIM",
    "--policy.num_inference_steps=10",
    "--policy.down_dims=[128,256,512]",
]


def train_command(
    kind: str, out: Path, steps: int = STEPS, chunk: int = 50, device: str | None = None
) -> list[str]:
    """The `lerobot-train` command line for `kind` ("act" or "diffusion").

    For ACT, `chunk` is `--policy.chunk_size`, and `--policy.n_action_steps` is set equal to it:
    the policy runs the whole chunk before it looks again, and it may not run more than it
    predicts.
    """
    cmd = [
        str(Path(sys.executable).with_name("lerobot-train")),
        f"--policy.type={kind}",
        f"--policy.device={device or device_name()}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={DATASET}",
        "--dataset.video_backend=pyav",
        "--env.type=pusht",
        f"--steps={steps}",
        f"--batch_size={BATCH}",
        "--num_workers=4",
        "--env_eval_freq=0",
        f"--save_freq={steps}",
        "--log_freq=100",
        "--seed=0",
        "--trackio.enable=false",
        f"--output_dir={out}",
        f"--job_name={out.name}",
    ]  # fmt: skip
    if kind == "act":
        # ACT's default learning rate of 1e-5 is for a run of many more steps than this.
        cmd += [
            f"--policy.chunk_size={chunk}",
            f"--policy.n_action_steps={chunk}",
            "--policy.optimizer_lr=1e-4",
        ]
    else:
        cmd += DIFFUSION_FLAGS
    return cmd


def checkpoint(out: Path) -> Path:
    """The `pretrained_model` folder of the last checkpoint written under `out`."""
    return out / "checkpoints" / "last" / "pretrained_model"


def run_training(cmd: list[str], log: Path) -> float:
    """Run the command, writing its output to `log`. Returns the seconds it took."""
    log.parent.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    with log.open("w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f"training failed, see {log}")
    return time.perf_counter() - tic
