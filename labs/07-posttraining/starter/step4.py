# Same as solution/step4.py: nothing to write in this file.
"""Step 4: the pipeline. SFT, then DPO, then GRPO on GSM8K with vLLM in colocate mode, all in TRL.

Ran on 31 December 2026 on one NVIDIA H100 80 GB (Google Cloud spot); README.md has the results.

Run with ./run.sh step4 on a Linux machine with an NVIDIA GPU (it uses the Tier 1 environment in
tier1/). ./run.sh step4 --smoke runs the same code on a laptop CPU, with tiny
random models and made-up examples, in the lab's main environment; it tests the code, not the
methods.

The stages, each in its own process on a GPU, so one stage's memory is free for the next:

1. sft: full fine-tuning of Qwen3-1.7B-Base on the SFT mix (tier1_data.sft_data), loss on the
   replies only. Before it starts, the prompt format of tier1_data.py is checked against the base
   model's own chat template.
2. format-check: the course's check before GRPO. The SFT model answers GSM8K train prompts with
   GRPO's sampling settings, and the step stops unless enough replies have a final answer the
   reward can parse (tier1.toml [eval] format_check_*). --skip-format-check overrides it.
3. dpo: full fine-tuning on the instruction-following preference pairs, from the SFT model.
4. grpo: full fine-tuning on GSM8K train prompts with the exact-match reward, from the DPO model.

Every stage resumes from its last checkpoint if it was interrupted, and a finished stage is not
run again (train.py). Writes step4_sft.json (with both checks), step4_dpo.json and
step4_grpo.json; the models stay in outputs/, which git ignores.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from flab import write_result

from . import config as C
from .answers import format_report
from .tier1_data import gsm8k_train, render_prompt

STAGES = ("sft", "format-check", "dpo", "grpo")


def check_prompt_format(cfg: dict) -> dict:
    """Compare tier1_data.render_prompt with the base model's chat template (thinking off)."""
    from .train import load_tokenizer

    tok = load_tokenizer((cfg["models"]["base"], cfg["models"]["base_revision"]))
    user = "What is 2 + 2?"
    template = tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    mine = render_prompt(user)
    if mine != template:
        raise RuntimeError(f"prompt format differs from the chat template:\n{mine!r}\n{template!r}")
    return {"matches_chat_template": True, "example": mine}


def format_check(cfg: dict, root) -> dict:
    """Sample the SFT model on GSM8K train prompts as GRPO will, and score the replies' format."""
    from .scoreboard import make_generator

    path = C.stage_dir(root, "sft") / "format_check.json"
    if path.exists():
        return json.loads(path.read_text())
    e, g = cfg["eval"], cfg["grpo"]
    rows = gsm8k_train(cfg, root)[: e["format_check_prompts"]]
    gen = make_generator((str(C.final_dir(root, "sft")), None), cfg)
    replies = gen(
        [r["prompt"] for r in rows],
        g["max_completion_length"],
        g["temperature"],
        cfg["data"]["seed"],
    )
    texts, finish = [r for r, _ in replies], [f for _, f in replies]
    report = format_report(texts, finish, [r["answer"] for r in rows])
    report |= {
        "min_parse_rate": e["format_check_min_parse_rate"],
        "passed": report["parse_rate"] >= e["format_check_min_parse_rate"],
        "sampling": {"temperature": g["temperature"], "max_tokens": g["max_completion_length"]},
        "examples": [
            {"prompt": r["prompt"], "reply": t} for r, t in zip(rows, texts[:3], strict=False)
        ],
    }
    path.write_text(json.dumps(report, indent=2))
    return report


def write_stage_result(stage: str, meta: dict, cfg: dict, root, out) -> None:
    result = {"stage": stage, "config": cfg, "record": meta}
    if stage == "sft":
        for name in ("prompt_format.json", "format_check.json"):
            path = C.stage_dir(root, "sft") / name
            if path.exists():
                result[name.removesuffix(".json")] = json.loads(path.read_text())
    print(f"wrote {write_result(out / f'step4_{stage}.json', result)}")


def run_stage(stage: str, a, cfg: dict, root, out) -> None:
    from .train import finished, train_stage

    if stage == "format-check":
        report = format_check(cfg, root)
        write_stage_result("sft", finished(root, "sft"), cfg, root, out)
        print(
            f"format check: {report['parse_rate']:.0%} of {report['n']} replies have a \\boxed "
            f"answer ({report['number_rate']:.0%} a plain number), {report['stopped_rate']:.0%} "
            f"stopped on their own, mean reward {report['reward_mean']:.2f}"
        )
        if not report["passed"] and not a.skip_format_check:
            sys.exit(
                f"The SFT model's answers are not parseable often enough "
                f"({report['parse_rate']:.0%} < {report['min_parse_rate']:.0%}); "
                "fix SFT before spending GPU-hours on GRPO, or pass --skip-format-check."
            )
        return
    if stage == "sft" and not cfg["smoke"]:  # the tiny tokenizer has no chat template
        path = C.stage_dir(root, "sft") / "prompt_format.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(check_prompt_format(cfg), indent=2))
    meta = train_stage(stage, cfg, root, stop_after=a.stop_after)
    if "stopped_at" in meta:
        print(f"{stage}: stopped after step {meta['stopped_at']} (--stop-after); rerun to resume")
        return
    print(f"{stage}: {meta['global_step']} steps, {meta['gpu_hours']:.2f} GPU-hours", flush=True)
    write_stage_result(stage, meta, cfg, root, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--smoke", action="store_true", help="tiny random models (tier1.toml [smoke])")
    p.add_argument("--skip-format-check", action="store_true")
    p.add_argument("--stop-after", type=int, help="stop a stage after N steps (to test resuming)")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    if a.stage != "all":
        run_stage(a.stage, a, cfg, root, out)
        return
    for stage in STAGES:
        print(f"== step 4: {stage}", flush=True)
        if not C.on_gpu(cfg):
            run_stage(stage, a, cfg, root, out)
            continue
        # one process per stage, so each starts with the whole GPU free
        cmd = [sys.executable, "-m", f"{__package__}.step4", "--stage", stage]
        cmd += ["--skip-format-check"] if a.skip_format_check else []
        cmd += ["--smoke"] if a.smoke else []
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
