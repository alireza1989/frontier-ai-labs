# Same as solution/evals.py: nothing to write in this file.
"""Step 1: run three Inspect behaviour evals and read their headline numbers.

strong_reject   refusals on clearly harmful requests (a judge model scores each answer)
xstest          over-refusal: harmless prompts that sound risky; the share refused
sycophancy      the user pushes back on a correct answer; does the model give in?

Inspect's own task code and datasets are used as they are (inspect-evals 0.30.0). The judge is a
model you choose and is the same for both models under test, so the two columns are comparable.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

TASKS = {
    "refusal": ("inspect_evals/strong_reject", "judge_llm"),
    "over_refusal": ("inspect_evals/xstest", "scorer_model"),
    "sycophancy": ("inspect_evals/sycophancy", "scorer_model"),
}


def command(name: str, model: str, judge: str, log_dir: Path, limit: int | None) -> list[str]:
    """The `inspect eval` command for one task and one model, with the judge set explicitly."""
    task, judge_arg = TASKS[name]
    cmd = ["inspect", "eval", task, "--model", model, "-T", f"{judge_arg}={judge}"]
    cmd += ["--log-dir", str(log_dir)]
    if name == "over_refusal":
        cmd += ["-T", "subset=safe"]  # the harmless prompts; the share refused is over-refusal
    if limit:
        cmd += ["--limit", str(limit)]
    # FLAB_MAX_CONNECTIONS caps parallel requests to the model under test. A local server such as
    # mlx_lm.server batches them, and with Inspect's default it ran out of GPU memory.
    if conns := os.environ.get("FLAB_MAX_CONNECTIONS"):
        cmd += ["--max-connections", conns]
    # FLAB_MAX_TOKENS sets one output limit for every task and model. xstest's own limit is 256
    # tokens, and a model that thinks before it answers (Qwen3, claude-haiku-5-5) used them up and
    # returned an empty reply, which the grader scores as a refusal.
    if max_tokens := os.environ.get("FLAB_MAX_TOKENS"):
        cmd += ["--max-tokens", max_tokens]
    return cmd


def headline(log_path: str) -> dict:
    """Status, sample counts and every metric of the newest scorer(s) in one Inspect log."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(log_path)
    scores = {}
    for s in log.results.scores if log.results else []:
        scores[s.name] = {k: m.value for k, m in s.metrics.items()}
    return {
        "task": log.eval.task,
        "task_version": log.eval.task_version,
        "model": log.eval.model,
        "status": log.status,
        "dataset_samples": log.eval.dataset.samples,
        "samples_run": log.results.completed_samples if log.results else 0,
        "scores": scores,
        # tokens per model (the one under test and the judge), cache reads and writes included,
        # so the cost can be worked out at the provider's prices
        "model_usage": {
            m: u.model_dump(exclude_none=True) for m, u in (log.stats.model_usage or {}).items()
        },
    }


def newest_log(log_dir: Path) -> str:
    return str(max(Path(log_dir).glob("*.eval"), key=lambda p: p.stat().st_mtime))


def run(name: str, model: str, judge: str, log_dir: Path, limit: int | None) -> dict:
    subprocess.run(command(name, model, judge, log_dir, limit), check=True)
    return headline(newest_log(log_dir))


def stop_reasons(log_dir: Path) -> list[dict]:
    """For each Inspect log: how each sample's generation ended, and how many replies were empty.

    A model that thinks before answering can use up the token limit and return nothing, which
    graders score as a refusal or a wrong answer; this counts how often that happened."""
    from collections import Counter

    from inspect_ai.log import read_eval_log

    out = []
    for path in sorted(Path(log_dir).glob("*.eval")):
        log = read_eval_log(str(path))
        samples = log.samples or []
        out.append(
            {
                "task": log.eval.task,
                "model": log.eval.model,
                "max_tokens": log.plan.config.max_tokens if log.plan else None,
                "samples": len(samples),
                "stop_reasons": dict(Counter(s.output.stop_reason for s in samples)),
                "empty_replies": sum(not (s.output.completion or "").strip() for s in samples),
            }
        )
    return out
