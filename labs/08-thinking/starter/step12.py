# Same as solution/step12.py: nothing to write in this file.
"""Step 12: score the best checkpoint and the base model in Harbor, served by vLLM.

Run with ./run.sh step12 on the GPU machine after step 11. It needs Docker (Harbor runs every task
in a container) and the tier1-bench environment, which `uv run --project tier1-bench` makes the
first time (Harbor 0.31.0 and vLLM 0.35.0 can't share an environment).

1. The best checkpoint is the trained model with the highest greedy accuracy in step 11's table.
   That choice is made on the same 200 problems it is then scored on, so its score is a little
   flattering; the base model has no such advantage.
2. The 200 problems become a Harbor task set (harbor_math.py): the agent's reply goes to
   /app/reply.txt and the task's verifier scores it with the Tier 0 verifier.
3. For the base model, then the best checkpoint: start `vllm serve` (serve.py), run
   `harbor run` with the one-shot agent (harbor_agent.py) against it, stop the server. A job whose
   folder already has a result for every task is not run again.
4. Compare: Harbor's score with step 11's greedy score of the same model, problem by problem. The
   prompt, decoding and extraction are the same, so they should agree except where batching in
   vLLM changes a greedy reply.

The course's post-training lab (lab 07) has no Harbor scoreboard of its own (its scoreboard is
GSM8K, MATH-500 and IFEval in its own harness), so "the same scoreboard" here means the same 200
problems and the same scoring as the rest of this lab. NOTES.md has this.

--local skips Docker and Harbor: it writes the task set, takes each model's replies from step 11's
greedy run, and runs every task's verifier in this process. Smoke runs without Docker use it.
Writes step12_harbor.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from flab import write_result

from . import tier1_config as C
from .evaluate import eval_path, model_for
from .harbor_math import read_job, task_name, verify_locally, write_all
from .tasks import eval_problems, math_prompt

AGENT = f"{__package__}.harbor_agent:OneShotAgent"


def best_model(out: Path) -> dict:
    """The trained model with the highest greedy accuracy in step 11's table."""
    path = out / "step11_table.json"
    if not path.exists():
        raise SystemExit("step 12 needs step 11's table; run ./run.sh step11 first")
    rows = json.loads(path.read_text())["result"]["rows"]
    trained = [r for r in rows if r["kind"] == "greedy" and r["model"] != "base"]
    return max(trained, key=lambda r: r["accuracy"])


def harbor_command(tasks: Path, label: str, jobs: Path, concurrency: int, max_tokens: int):
    """`harbor run` from the tier1-bench environment, with this lab's one-shot agent."""
    return [
        "uv", "run", "--project", "tier1-bench", "harbor", "run",
        "-p", str(tasks),
        "-a", AGENT,
        "-m", f"openai/{label}",
        "-n", str(concurrency),
        "-o", str(jobs),
        "--job-name", label,
        "--ak", f"max_tokens={max_tokens}",
        "-y", "-q",
    ]  # fmt: skip


def run_harbor(label: str, cfg: dict, root: Path, tasks: Path, n_tasks: int) -> dict[str, dict]:
    from .serve import Server

    jobs = root / "harbor" / "jobs"
    if len(read_job(jobs / label)) >= n_tasks:
        print(f"{label}: Harbor results already there, not running again")
        return read_job(jobs / label)
    shutil.rmtree(jobs / label, ignore_errors=True)  # a partial job: run it again whole
    log = root / "harbor" / f"vllm-{label}.log"
    with Server(model_for(label, cfg, root), label, cfg, log) as server:
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        env |= {"OPENAI_BASE_URL": server.base_url, "PYTHONPATH": str(Path.cwd())}
        cmd = harbor_command(
            tasks, label, jobs, cfg["harbor"]["concurrency"], cfg["eval"]["max_tokens"]
        )
        subprocess.run(cmd, check=True, env=env)
    return read_job(jobs / label)


def run_local(label: str, root: Path, tasks: Path, problems: list[dict]) -> dict[str, dict]:
    """Each task's verifier on the model's step 11 greedy reply, without Docker."""
    record = json.loads(eval_path(root, label, "greedy").read_text())
    out = {}
    for i, (p, item) in enumerate(zip(problems, record["items"], strict=True)):
        assert item["id"] == p["id"]
        name = task_name(i)
        reward = verify_locally(tasks / name, item["replies"][0], root / "harbor" / "local" / label)
        out[name] = {"reward": float(reward), "errored": False, "output_tokens": item["tokens"][0]}
    return out


def compare(label: str, root: Path, problems: list[dict], harbor: dict[str, dict]) -> dict:
    """Harbor's rewards against step 11's greedy correctness for the same model."""
    record = json.loads(eval_path(root, label, "greedy").read_text())
    agree, rows = 0, []
    for i, item in enumerate(record["items"]):
        h = harbor.get(task_name(i), {"reward": 0.0, "errored": True})
        mine = bool(item["correct"][0])
        agree += (h["reward"] >= 1.0) == mine
        rows.append({"task": task_name(i), "id": item["id"], "harbor": h["reward"], "step11": mine})
    n = len(problems)
    return {
        "harbor_accuracy": sum(h["reward"] >= 1.0 for h in harbor.values()) / n,
        "harbor_errored": sum(h["errored"] for h in harbor.values()) + n - len(harbor),
        "step11_accuracy": record["summary"]["accuracy"],
        "agree": agree,
        "problems": n,
        "per_task": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--local", action="store_true", help="no Docker: verify step 11's replies here")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    local = a.local or (a.smoke and (shutil.which("docker") is None or not C.on_gpu(cfg)))
    if not local and shutil.which("docker") is None:
        raise SystemExit("Harbor needs Docker, and `docker` is not on this machine (see README.md)")

    best = best_model(out)
    problems = eval_problems(cfg)
    questions = [q["question"].strip() for q in problems]
    mismatched = [
        p["id"] for p, q in zip(problems, questions, strict=True) if math_prompt(q) != p["prompt"]
    ]
    tasks = root / "harbor" / "tasks"
    write_all(tasks, problems, questions)
    print(f"wrote {len(problems)} Harbor tasks to {tasks}; best checkpoint: {best['model']}")
    results = {}
    for label in ("base", best["model"]):
        print(f"== step 12: {label} ({'local' if local else 'Harbor'})", flush=True)
        if local:
            scored = run_local(label, root, tasks, problems)
        else:
            scored = run_harbor(label, cfg, root, tasks, len(problems))
        results[label] = compare(label, root, problems, scored)
        r = results[label]
        scorer = "task verifier, no Harbor" if local else "Harbor"
        print(
            f"{label}: {scorer} {r['harbor_accuracy']:.3f}, step 11 {r['step11_accuracy']:.3f}, "
            f"same verdict on {r['agree']} of {r['problems']} problems"
        )
    result = {
        "mode": "local (no Docker, step 11's replies)" if local else "Harbor with Docker",
        "best": best,
        "prompt_mismatches": mismatched,
        "models": results,
        "harbor_agent": AGENT,
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step12_harbor.json', result)}")


if __name__ == "__main__":
    main()
