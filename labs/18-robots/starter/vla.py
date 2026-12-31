# Same as solution/vla.py: nothing to write in this file.
"""What Tier 1's steps 5 and 6 share: pinned model and data, training that resumes, and measuring.

Step 5 fine-tunes SmolVLA (lerobot/smolvla_base) on the first 50 PushT demonstrations. Step 6
trains ACT and Diffusion Policy, with Tier 0's settings, on the same 50 demonstrations for the
same number of steps, and compares all three on one GPU. PushT is the task because it is the
task of Tier 0, so the comparison is on the same environment and the same starting positions,
and because it renders with pygame and needs no OpenGL on a machine without a screen.

Everything that touches torch or LeRobot is imported inside functions, so the CPU tests can
import this module and check the commands and the bookkeeping without a GPU.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from . import policies, rollout, train
from .shared import FIRST_SEED, MAX_STEPS, SMALL, seeds, summarise

# Hub revisions, read with the Hugging Face API on 31 December 2026. None of the three is gated.
SMOLVLA_REPO = "lerobot/smolvla_base"
SMOLVLA_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
# The vision-language model SmolVLA is built on. LeRobot loads its config, processor and weights
# by name; "name@revision" pins them (lerobot/utils/hub.py, split_hub_reference).
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
DATASET_REVISION = "7628202a2180972f291ba1bc6723834921e72c19"  # lerobot/pusht
# PushT's only task, from the dataset's meta/tasks.parquet. SmolVLA is trained with it, and
# evaluation gives it the same sentence.
TASK = "Push the T-shaped block onto the T-shaped target."

N_DEMOS = 50
EPISODES = list(range(N_DEMOS))  # the first 50 of PushT's 206 demonstrations
STEPS = 4 if SMALL else 6000  # the same for SmolVLA, ACT and Diffusion Policy
BATCH = 2 if SMALL else 32  # SmolVLA's batch; ACT and Diffusion Policy use train.BATCH (32)
SAVE_FREQ = 2 if SMALL else 1000  # a spot machine can be taken back; resume from here
EVAL_EPISODES = 3 if SMALL else 100  # seeds 1000 to 1099; the first 50 are Tier 0's
# Checkpoints and bookkeeping, ignored by git. The starter gets its own folder, so trying it never
# reuses or replaces the solution's models.
WORK = Path("outputs") / (
    "work-tier1"
    + ("" if __package__ == "solution" else f"-{__package__}")
    + ("-small" if SMALL else "")
)


def lerobot_cli(name: str) -> str:
    """The path of a LeRobot command (lerobot-train) in the environment running this code."""
    return str(Path(sys.executable).with_name(name))


def data_flags() -> list[str]:
    """The pinned dataset revision and the 50 demonstrations, as lerobot-train flags."""
    return [
        f"--dataset.revision={DATASET_REVISION}",
        "--dataset.episodes=[" + ",".join(str(e) for e in EPISODES) + "]",
    ]


def smolvla_command(
    out: Path, steps: int = STEPS, batch: int = BATCH, device: str | None = None, bf16: bool = True
) -> list[str]:
    """The lerobot-train command that fine-tunes smolvla_base on the 50 PushT demonstrations.

    smolvla_base was pretrained with cameras named camera1 to camera3; PushT's one camera is
    `observation.image`, so the rename map calls it camera1 (LeRobot's SmolVLA docs say training
    stops with a feature mismatch without it). The two missing cameras are left out, not filled
    with blank images (`empty_cameras` stays 0). With `bf16`, a CUDA run computes in bfloat16
    where accelerate's autocast allows (`--accelerator.mixed_precision=bf16`).
    """
    device = device or policies.device_name()
    cmd = [
        lerobot_cli("lerobot-train"),
        f"--policy.path={SMOLVLA_REPO}",
        f"--policy.pretrained_revision={SMOLVLA_REVISION}",
        f"--policy.vlm_model_name={VLM_REPO}@{VLM_REVISION}",
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={train.DATASET}",
        *data_flags(),
        "--dataset.video_backend=pyav",
        '--rename_map={"observation.image": "observation.images.camera1"}',
        f"--steps={steps}",
        f"--batch_size={batch}",
        "--num_workers=4",
        "--env_eval_freq=0",
        f"--save_freq={SAVE_FREQ}",
        f"--log_freq={1 if SMALL else 100}",
        "--seed=0",
        "--trackio.enable=false",
        f"--output_dir={out}",
        f"--job_name={out.name}",
    ]
    if bf16 and device == "cuda":
        cmd.append("--accelerator.mixed_precision=bf16")
    return cmd


def small_command(kind: str, out: Path, steps: int = STEPS, device: str | None = None) -> list[str]:
    """Tier 0's lerobot-train command for "act" (chunk 50) or "diffusion", on SmolVLA's data.

    Everything in train.train_command stays (learning rate, chunk, the smaller Diffusion
    Policy, batch 32) except three things: the 50 demonstrations, the pinned dataset revision,
    and a checkpoint every SAVE_FREQ steps instead of only at the end.
    """
    cmd = train.train_command(kind, out, steps, chunk=50, device=device)
    cmd = [c for c in cmd if not c.startswith("--save_freq=")]
    return cmd + data_flags() + [f"--save_freq={SAVE_FREQ}"]


def last_checkpoint(out: Path) -> Path:
    return out / "checkpoints" / "last"


def resume_command(out: Path) -> list[str]:
    """Continue the run in `out` from its last checkpoint, with the settings it was started with."""
    config = last_checkpoint(out) / "pretrained_model" / "train_config.json"
    return [lerobot_cli("lerobot-train"), f"--config_path={config}", "--resume=true"]


def training_state(out: Path, steps: int) -> str:
    """Where the run in `out` stands: "fresh", "restart", "resume" or "done".

    "restart" means the folder exists but holds no checkpoint (a run stopped before its first
    save); lerobot-train refuses to start in an existing folder, so it has to be removed.
    """
    if not out.exists():
        return "fresh"
    step_file = last_checkpoint(out) / "training_state" / "training_step.json"
    if not step_file.exists():
        return "restart"
    step = int(json.loads(step_file.read_text())["step"])
    return "done" if step >= steps else "resume"


class GpuMemoryPoller:
    """The most GPU memory in use while the `with` block runs, in MiB, read from nvidia-smi.

    It is the whole GPU's figure, so it includes the CUDA context and any other process; on a
    rented machine that runs only this lab, that is this run. `peak_mib` is None if there is no
    nvidia-smi.
    """

    def __init__(self, every_s: float = 2.0):
        self.every_s = every_s
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read(self) -> None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout
            used = max(int(line) for line in out.split())
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        self.peak_mib = used if self.peak_mib is None else max(self.peak_mib, used)

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self._read()

    def __enter__(self) -> GpuMemoryPoller:
        if shutil.which("nvidia-smi"):
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def scrub_home(path: Path) -> None:
    """Replace the home folder with ~ in a log, so a committed log names no user."""
    home = str(Path.home())
    text = path.read_text(errors="replace")
    if home in text:
        path.write_text(text.replace(home, "~"))


def eval_cache(out: Path, n_episodes: int) -> Path:
    """Where the evaluation of the policy trained in `out` is kept, next to `out`."""
    return out.parent / f"{out.name}_eval_{n_episodes}.json"


def train_resumable(fresh: list[str], out: Path, steps: int, log: Path) -> dict:
    """Run training until `out` has a checkpoint at `steps`, resuming from the last one if any.

    `fresh` is the command for a new run. The log is appended to, so a resumed run keeps the
    output of the attempts before it. Returns the bookkeeping kept in `<out>_train.json` next
    to `out`: seconds and attempts summed over every attempt, and the largest GPU memory seen.

    A run that starts from nothing (no `out` folder, for example after you deleted it to train
    again with other settings) is a new model: its bookkeeping starts at zero and any saved
    evaluation of the old model next to `out` is deleted, so neither is mixed into the new run.
    """
    meta_path = out.parent / f"{out.name}_train.json"
    meta = {"seconds": 0.0, "attempts": 0, "peak_gpu_mib": None, "steps": steps}
    state = training_state(out, steps)
    if meta_path.exists() and state != "fresh":
        meta = json.loads(meta_path.read_text())
    if state == "done":
        return meta
    if state == "restart":
        shutil.rmtree(out)
    if state in ("fresh", "restart"):
        for stale in out.parent.glob(f"{out.name}_eval_*.json"):
            stale.unlink()
    cmd = resume_command(out) if state == "resume" else fresh
    out.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f, GpuMemoryPoller() as memory:
        f.write(f"\n== {state} run started {datetime.now(UTC).isoformat(timespec='seconds')}\n")
        f.write(" ".join(cmd) + "\n")
        f.flush()
        tic = time.perf_counter()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
        seconds = time.perf_counter() - tic
    meta["seconds"] += seconds
    meta["attempts"] += 1
    if memory.peak_mib is not None:
        meta["peak_gpu_mib"] = max(meta["peak_gpu_mib"] or 0, memory.peak_mib)
    meta_path.write_text(json.dumps(meta, indent=2))
    scrub_home(log)
    if proc.returncode:
        raise RuntimeError(f"training failed (exit code {proc.returncode}), see {log}")
    if training_state(out, steps) != "done":
        raise RuntimeError(f"training ended without a checkpoint at step {steps}, see {log}")
    return meta


def mixed_precision(out: Path) -> str | None:
    """The `--accelerator.mixed_precision` the run in `out` trained with ("no", "bf16", ...).

    Read from its last checkpoint's train_config.json, so a resumed run reports the setting it
    started with, not the flags of the command that resumed it.
    """
    config = last_checkpoint(out) / "pretrained_model" / "train_config.json"
    if not config.exists():
        return None
    return json.loads(config.read_text()).get("accelerator", {}).get("mixed_precision")


def hub_revisions() -> dict:
    """Check that the pinned model and dataset revisions can be read, and record them.

    Uses the Hugging Face token in $HF_TOKEN or the token file if there is one (none is needed:
    nothing here is gated) and never prints it. The tokenizer in smolvla_base's saved
    preprocessor names the VLM without a revision, so it loads from the VLM's main branch;
    that branch's commit is recorded too.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    found = {}
    for repo, rev in ((SMOLVLA_REPO, SMOLVLA_REVISION), (VLM_REPO, VLM_REVISION)):
        info = api.model_info(repo, revision=rev)
        found[repo] = {"revision": info.sha, "gated": info.gated}
    info = api.dataset_info(train.DATASET, revision=DATASET_REVISION)
    found[train.DATASET] = {"revision": info.sha, "gated": info.gated}
    found["tokenizer_main_branch"] = {"repo": VLM_REPO, "revision": api.model_info(VLM_REPO).sha}
    return found


def evaluate(checkpoint: Path, n_episodes: int, task: str | None = None) -> dict:
    """Success, coverage and smoothness over the first `n_episodes` shared starting positions."""
    from flab import seed_everything

    policy, pre, post = policies.load_policy(checkpoint)
    predict = policies.make_predict(policy, pre, post, task=task)
    seed_everything(0)  # SmolVLA and Diffusion Policy start each chunk from random noise
    env = rollout.make_env(MAX_STEPS)
    try:
        episodes = rollout.evaluate(env, predict, seeds(n_episodes), max_steps=MAX_STEPS)
    finally:
        env.close()
    return summarise(episodes)


def evaluate_cached(checkpoint: Path, n_episodes: int, task: str | None, cache: Path) -> dict:
    """`evaluate`, unless `cache` already holds its summary (a rerun skips finished work)."""
    if cache.exists():
        return json.loads(cache.read_text())
    summary = evaluate(checkpoint, n_episodes, task)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(summary))
    return summary


def parameter_counts(policy) -> dict:
    """Parameters in all, those fine-tuning updated, and bytes per storage type."""
    total, trainable, by_dtype = 0, 0, {}
    for p in policy.parameters():
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
        key = str(p.dtype).removeprefix("torch.")
        by_dtype[key] = by_dtype.get(key, 0) + p.numel() * p.element_size()
    return {"parameters": total, "trainable_parameters": trainable, "parameter_bytes": by_dtype}


def measure_inference(checkpoint: Path, task: str | None = None, repeats: int = 50) -> dict:
    """Time one inference, observation in, chunk of actions out on the CPU, and its memory.

    The observation is the first frame of starting position FIRST_SEED. Each timed call does
    what the robot waits for in the rollout: preprocessing, the policy's forward pass (for
    SmolVLA, 10 flow-matching steps; for Diffusion Policy, 10 DDIM steps), unnormalising and
    the copy back to the CPU. flab.time_fn warms up first and waits for the GPU before each
    clock reading. The memory figure is the most torch allocated on the GPU during the timed
    calls, weights included; it leaves out the CUDA context and cached blocks.
    """
    import gc

    import torch

    from flab import time_fn

    gc.collect()
    device = policies.device_name()
    if device == "cuda":
        torch.cuda.empty_cache()
    policy, pre, post = policies.load_policy(checkpoint, device)
    predict = policies.make_predict(policy, pre, post, task=task)
    env = rollout.make_env(MAX_STEPS)
    try:
        obs, _ = env.reset(seed=FIRST_SEED)
    finally:
        env.close()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    timing = time_fn(lambda: predict([obs]), warmup=5, repeats=repeats, device=device)
    chunk = predict([obs])
    result = {
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "ms_per_chunk": 1000 * timing.median_s,
        "timing_s": timing.summary(),
        "actions_per_chunk": len(chunk),
        "ms_per_action": 1000 * timing.median_s / len(chunk),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        ),
        **parameter_counts(policy),
    }
    return result


def same_gpu(rows: dict[str, dict]) -> bool:
    """True if every policy's inference was timed on the same kind of GPU (the brief's check)."""
    gpus = {row["gpu"] for row in rows.values()}
    return len(gpus) == 1 and None not in gpus
