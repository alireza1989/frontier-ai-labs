"""d1's diffu-GRPO (step 10): where its code comes from, and how its reward log is summarised.

d1 (https://github.com/dllm-reasoning/d1, Apache-2.0) is research code, not a package: you clone
it and run its scripts from their folders. `fetch()` downloads the repository at a pinned commit
into outputs/d1/ (nothing from it is committed here). The training itself is d1's
`diffu-grpo/diffu_grpo_train.py` with d1's own config (`slurm_scripts/train.yaml`) and its
Countdown settings (`slurm_scripts/countdown_base.sbatch`); `d1_train.py` starts it with six
additions that change no training step (its docstring lists them), among them a log of every call
of the Countdown reward and resuming from the last checkpoint.

The helpers below read those logs. They need only the standard library, so the CPU tests can
import them.
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
from pathlib import Path

D1_REPO = "dllm-reasoning/d1"
D1_COMMIT = "faf85d6dcea40477c722c467023c73b08a46cb82"  # main on 29 August 2026
D1_DIR = Path("outputs") / "d1"

LLADA_REPO = "GSAI-ML/LLaDA-8B-Instruct"
LLADA_REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"  # the revision steps 5 to 7 used

# d1's Countdown run (slurm_scripts/countdown_base.sbatch) sets num_iterations 8; everything else
# comes from slurm_scripts/train.yaml. Per GPU: 6 completions of one prompt a micro-batch, two
# micro-batches an optimizer step. d1 ran on 8 GPUs for 5,000 steps (paper, appendix D.1).
NUM_ITERATIONS = 8
PER_DEVICE_BATCH = 6
GRAD_ACCUM = 2
PAPER_GPUS = 8
PAPER_STEPS = 5000

# The reward d1 gives a Countdown reply (reward_func.compute_score): 1 for a right equation, 0.1
# for an answer block with a wrong or invalid equation, 0 with no answer block.
CORRECT, FORMAT_ONLY = 1.0, 0.1


def fetch() -> Path:
    """d1's repository at the pinned commit, downloaded once. Returns its folder."""
    root = D1_DIR / D1_COMMIT[:12]
    if (root / "diffu-grpo" / "diffu_grpo_trainer.py").exists():
        return root
    url = f"https://codeload.github.com/{D1_REPO}/tar.gz/{D1_COMMIT}"
    print(f"downloading d1 at {D1_COMMIT[:12]} from GitHub")
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    prefix = f"d1-{D1_COMMIT}/"
    keep = ("diffu-grpo/", "eval/", "dataset/", "LICENSE")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = []
        for m in tar.getmembers():
            name = m.name[len(prefix) :]
            if m.name.startswith(prefix) and name.startswith(keep):
                m.name = name
                members.append(m)
        root.mkdir(parents=True, exist_ok=True)
        tar.extractall(root, members=members, filter="data")
    return root


def true_micro_steps(logged: list[int]) -> list[int]:
    """d1's micro-step counter (`self._step`, logged as `trainer_step`) for one rank's reward calls,
    with the restarts undone. The trainer does not save `self._step` in its checkpoints, so a
    resumed run counts from 0 again. Each rollout round is NUM_ITERATIONS optimizer steps of
    GRAD_ACCUM micro-steps, and a checkpoint saved after round r resumes at round r + 1, so after
    a drop the first call belongs to the round after the last one logged. This assumes no round
    was lost between the checkpoint and the stop, which held for step 10's only resume (at the end
    of its 16-step probe)."""
    # BEGIN SOLUTION
    per_round = NUM_ITERATIONS * GRAD_ACCUM
    out, offset = [], 0
    for i, step in enumerate(logged):
        if i and step + offset < out[-1]:
            offset = (out[-1] // per_round + 1) * per_round - step
        out.append(step + offset)
    return out
    # END SOLUTION


def completions_per_step(gpus: int) -> int:
    """Completions in one optimizer step: 6 per micro-batch, 2 micro-batches, on every GPU."""
    return gpus * PER_DEVICE_BATCH * GRAD_ACCUM


def read_reward_log(folder: Path) -> list[dict]:
    """Every logged reward call from every rank (`rewards_rank*.jsonl`), oldest first."""
    calls = []
    for path in sorted(folder.glob("rewards_rank*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                calls.append(json.loads(line))
    return sorted(calls, key=lambda c: c["time"])


def rollouts(calls: list[dict]) -> list[dict]:
    """Group reward calls into rollouts. Every GPU scores one micro-batch (6 completions of one
    prompt) per call, and all GPUs move in step (the rewards are gathered across them after each
    call), so the i-th call of every rank makes rollout i. Its completions are trained on for
    NUM_ITERATIONS optimizer steps.

    `hours` is the latest `train_seconds` in the group: the seconds since the training process
    started, plus those of earlier processes when a run was resumed (`d1_train.py` logs it), so the
    gap while a spot machine was stopped does not count."""
    # BEGIN SOLUTION
    by_rank: dict[int, list[dict]] = {}
    for c in calls:
        by_rank.setdefault(c["rank"], []).append(c)
    if not by_rank:
        return []
    count = min(len(v) for v in by_rank.values())
    out, so_far = [], 0
    for i in range(count):
        group = [by_rank[r][i] for r in sorted(by_rank)]
        rewards = [x for c in group for x in c["rewards"]]
        n = len(rewards)
        so_far += n
        out.append(
            {
                "rollout": i,
                "completions_so_far": so_far,
                "hours": max(c["train_seconds"] for c in group) / 3600,
                "n": n,
                "reward_mean": sum(rewards) / n,
                "correct_rate": sum(x >= CORRECT for x in rewards) / n,
                "answer_block_rate": sum(x >= FORMAT_ONLY for x in rewards) / n,
            }
        )
    return out
    # END SOLUTION


def window_means(rows: list[dict], key: str, size: int) -> list[float]:
    """The mean of `key` over each run of `size` rows (the last run may be shorter)."""
    return [
        sum(r[key] for r in rows[i : i + size]) / len(rows[i : i + size])
        for i in range(0, len(rows), size)
    ]


def first_last(rows: list[dict], key: str, size: int) -> dict:
    """Mean of `key` over the first and the last `size` rows, and the change."""
    if not rows:
        return {"first": None, "last": None, "change": None}
    first = sum(r[key] for r in rows[:size]) / len(rows[:size])
    last = sum(r[key] for r in rows[-size:]) / len(rows[-size:])
    return {"first": first, "last": last, "change": last - first}
