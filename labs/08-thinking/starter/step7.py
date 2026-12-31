# Same as solution/step7.py: nothing to write in this file.
"""Step 7: R1-Zero in miniature. GRPO on Qwen3-1.7B-Base with only a correctness and a format
reward, first on TinyZero's Countdown task, then on GSM8K.

Run with ./run.sh step7 on a Linux machine with an NVIDIA GPU (the Tier 1 environment in tier1/).
./run.sh step7 --smoke runs the same code on tiny random models on a laptop CPU, in a minute.

1. The reward check. The brief says to test the reward on hand-made answers if the reward curve
   is flat; this step does it before training: every hand-made reply in HAND_MADE must get the
   reward written next to it, or the step stops.
2. countdown: GRPO from the base model on Countdown (tier1.toml [runs.countdown]).
3. gsm8k: the same recipe on GSM8K's train split, again from the base model ([runs.gsm8k]). This
   run is the "RL model" of steps 10 to 12; its snapshot at step 100 is step 11's comparison.

Both use LoRA, TRL's GRPOTrainer with vLLM in colocate mode, and the original GRPO objective
(loss averaged per completion, rewards scaled by the group's standard deviation). Each stage runs
in its own process on a GPU, resumes from its last checkpoint if interrupted, and is skipped once
finished. Writes step7_reward_check.json, step7_countdown.json and step7_gsm8k.json.

The reward check passes on hand-made replies, but in the GPU run only 2 of the 44,800 replies of
the four GRPO runs passed the format check, which needs a "</think>" (tasks.py and think_token.py
say why).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from flab import write_result

from . import tier1_config as C
from .metrics import curve_summary
from .tasks import correct, format_ok

CD = json.dumps({"nums": [3, 5, 7], "target": 22})
# (task, reply after the prompt's "<think>", gold, expected correctness, expected format)
HAND_MADE = [
    ("countdown", " 3 * 5 = 15, 15 + 7 = 22 </think> <answer> 3 * 5 + 7 </answer>", CD, 1, 1),
    ("countdown", " try </think> <answer> (5 * 3) + 7 = 22 </answer>", CD, 1, 1),
    ("countdown", " close </think> <answer> 3 * 7 + 5 </answer>", CD, 0, 1),  # 26
    ("countdown", " reuse </think> <answer> 5 * 5 - 3 </answer>", CD, 0, 1),  # 5 twice, no 7
    ("countdown", " skip </think> <answer> 15 + 7 </answer>", CD, 0, 1),  # 15 is not given
    ("countdown", " no tags, just 3 * 5 + 7", CD, 0, 0),
    ("countdown", " </think> <answer> 3 * 5 + 7 </answer>", CD, 1, 0),  # no reasoning
    ("countdown", " ok </think> <answer> __import__('os') </answer>", CD, 0, 1),
    ("gsm8k", " 48 / 2 = 24 </think> <answer> 24 </answer>", "24", 1, 1),
    ("gsm8k", " so </think> <answer> \\boxed{24} </answer>", "24", 1, 1),
    ("gsm8k", " so </think> <answer> 24.0 dollars </answer>", "24", 1, 1),
    ("gsm8k", " so </think> <answer> 25 </answer>", "24", 0, 1),
    ("gsm8k", " so </think> <answer> 24 </answer> User: next question", "24", 1, 0),
    ("gsm8k", " so the answer is 24", "24", 0, 0),
    ("gsm8k", " a </think> b </think> <answer> 24 </answer>", "24", 1, 0),
]


def reward_check() -> dict:
    """Score every hand-made reply; the step stops if any score differs from the expected one."""
    rows, bad = [], []
    for task, reply, gold, want_c, want_f in HAND_MADE:
        got_c, got_f = int(correct(task, reply, gold)), int(format_ok(reply))
        row = {"task": task, "reply": reply, "gold": gold, "correct": got_c, "format": got_f}
        rows.append(row)
        if (got_c, got_f) != (want_c, want_f):
            bad.append({**row, "expected": [want_c, want_f]})
    return {"cases": rows, "passed": not bad, "wrong": bad}


def stage_result(name: str, meta: dict, cfg: dict, root) -> dict:
    from .train import rollouts

    lines = rollouts(root, name)
    return {
        "stage": name,
        "settings": cfg["runs"][name],
        "record": meta,
        "rollouts": lines,
        "curves": curve_summary(lines),
    }


def run_stage(name: str, a, cfg: dict, root, out, step: str = "step7") -> dict | None:
    """Train one GRPO stage (in a child process on a GPU), then write its result file."""
    from .train import finished, train_stage

    if C.on_gpu(cfg) and not a.in_process:
        cmd = [sys.executable, "-m", f"{__package__}.{step}", "--stage", name, "--in-process"]
        cmd += ["--smoke"] if a.smoke else []
        cmd += ["--stop-after", str(a.stop_after)] if a.stop_after else []
        subprocess.run(cmd, check=True)
        meta = finished(root, name)
        if meta is None:  # stopped early (--stop-after) in the child
            return None
    else:
        meta = train_stage(name, cfg, root, stop_after=a.stop_after)
        if "stopped_at" in meta:
            print(
                f"{name}: stopped after step {meta['stopped_at']} (--stop-after); rerun to resume"
            )
            return None
        if a.in_process:
            return meta
    result = stage_result(name, meta, cfg, root)
    c = result["curves"]
    print(
        f"{name}: {meta['global_step']} steps, {meta['gpu_hours']:.2f} GPU-hours; mean reward "
        f"{c['reward_mean']['first']:.3f} in the first rollouts, {c['reward_mean']['last']:.3f} "
        "in the last",
        flush=True,
    )
    print(f"wrote {write_result(out / f'{step}_{name}.json', {**result, 'config': cfg})}")
    return result


def parser(doc: str, stages: tuple[str, ...]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument("--stage", choices=stages, help="run one stage only")
    p.add_argument("--smoke", action="store_true", help="tiny random models (tier1.toml [smoke])")
    p.add_argument("--stop-after", type=int, help="stop after N steps (to test resuming)")
    p.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    return p


def main() -> None:
    a = parser(__doc__, ("countdown", "gsm8k")).parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    if not a.in_process:
        check = reward_check()
        print(f"wrote {write_result(out / 'step7_reward_check.json', check)}")
        if not check["passed"]:
            sys.exit(f"the reward function disagrees with hand-made answers: {check['wrong']}")
    for name in (a.stage,) if a.stage else ("countdown", "gsm8k"):
        print(f"== step 7: {name}", flush=True)
        run_stage(name, a, cfg, root, out)


if __name__ == "__main__":
    main()
