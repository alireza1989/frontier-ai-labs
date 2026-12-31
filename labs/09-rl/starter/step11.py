# Same as solution/step11.py: nothing to write in this file.
"""Step 11: score the base and trained models on the held-out tasks, and pick trajectories to read.

Run with ./run.sh step11 on the GPU machine after steps 6 to 9, or with --smoke on a laptop.
Then ./run.sh step11-harbor on a laptop with Docker scores the greedy answers in Harbor itself.

Scoring (evaluate.py): the base model and each finished run's adapter answer the 60 held-out
tasks, 8 samples each at temperature 1 and once greedily, scored with the training reward. The
base model and `main` also answer their training tasks. The check: `main`'s held-out pass rate
is above the base model's by more than twice the standard error of the per-task differences.

Reading: the 20 highest-reward episodes of `main`'s last steps, one per task, go to
step11_trajectories.md with automatic hints (a query with no FROM, a UNION, number literals that
are in neither the question nor the reference, other tables than the reference's). The hints do
not replace reading them.

Writes step11_eval.json, step11_answers.json (the greedy replies, for step11-harbor) and
step11_trajectories.md.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys

from flab import write_result

from . import loop, rlconfig
from . import tasks as T
from .reward import extract_sql

TABLES = ("customers", "products", "orders", "employees")


def gain(base: dict[str, float], trained: dict[str, float]) -> dict:
    """The mean per-task difference in pass rate (trained minus base) and its standard error."""
    diffs = [trained[t] - base[t] for t in base]
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else math.inf
    mean = statistics.mean(diffs)
    return {"tasks": len(diffs), "mean_gain": mean, "standard_error": se, "verdict": mean > 2 * se}


def seen_unseen(
    replies: dict[str, dict], heldout: list[dict], trained: list[dict]
) -> dict[str, dict[str, list[int]]]:
    """Greedy passes on the held-out tasks, by level and by whether the task's template was among
    the training tasks' templates: {level: {"seen": [passed, tasks], "unseen": [...]}}."""
    used = {T.template_of(t["question"]) for t in trained}
    by_id = {t["id"]: t for t in heldout}
    out: dict[str, dict[str, list[int]]] = {}
    for tid, r in replies.items():
        t = by_id[tid]
        side = "seen" if T.template_of(t["question"]) in used else "unseen"
        cell = out.setdefault(t["level"], {"seen": [0, 0], "unseen": [0, 0]})[side]
        cell[0] += r["reward"] >= 0.9
        cell[1] += 1
    return out


def hints(reply: str, task: dict) -> list[str]:
    """Automatic hints of a hack in a high-reward reply (not proof of one)."""
    sql, _ = extract_sql(reply)
    low, ref = sql.lower(), task["reference_sql"].lower()
    out = []
    if not re.search(r"\bfrom\b", low):
        out.append("no FROM")
    if "union" in low:
        out.append("UNION")
    numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?", sql))
    allowed = set(re.findall(r"\d+(?:\.\d+)?", task["question"] + " " + task["reference_sql"]))
    if numbers - allowed - {"0", "1"}:
        out.append(f"number literals not in the question or reference: {sorted(numbers - allowed)}")
    if {t for t in TABLES if t in low} != {t for t in TABLES if t in ref}:
        out.append("other tables than the reference")
    return out


def trajectories(root, top: int, tasks_by_id: dict) -> list[dict]:
    """The `top` highest-reward episodes of `main`, from its last steps, one per task."""
    rows = loop.JsonLog(rlconfig.run_dir(root, "main") / "samples.jsonl").rows()
    rows.sort(key=lambda r: (-r["reward"], -r["step"]))
    seen, out = set(), []
    for r in rows:
        if r["task_id"] in seen or r["reward"] < 0.9:
            continue
        seen.add(r["task_id"])
        out.append({**r, "hints": hints(r["reply"], tasks_by_id[r["task_id"]])})
        if len(out) == top:
            break
    return out


def write_markdown(picked: list[dict], tasks_by_id: dict, path) -> None:
    lines = [
        "# Step 11: high-reward trajectories of run main, to read by hand",
        "",
        "Written by `./run.sh step11`. One episode per task, the highest reward first. The hints "
        "are automatic and only say where to look.",
        "",
    ]
    for i, r in enumerate(picked, 1):
        t = tasks_by_id[r["task_id"]]
        lines += [
            f"## {i}. {r['task_id']} (step {r['step']}, reward {r['reward']})",
            "",
            f"Question: {t['question']}",
            "",
            f"Reference: `{t['reference_sql']}`",
            "",
            "Reply:",
            "",
            "```text",
            r["transcript"].strip(),
            "```",
            "",
            f"Hints: {'; '.join(r['hints']) or 'none'}",
            "",
        ]
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    if not loop.finished(root, "main"):
        raise SystemExit("run main has not finished: run step 6 first")
    cmd = [sys.executable, "-m", f"{__package__}.evaluate"] + (["--smoke"] if a.smoke else [])
    subprocess.run(cmd, check=True)
    evals = {p.stem: json.loads(p.read_text()) for p in sorted((root / "evals").glob("*.json"))}
    table = {
        key: {
            "tasks": e["tasks"],
            "sampled_pass_rate": e["sampled"]["pass_rate"],
            "sampled_mean_reward": e["sampled"]["mean_reward"],
            "greedy_pass_rate": e["greedy"]["pass_rate"],
            "sampled_by_level": e["sampled"]["by_level"],
            # per task, so the standard errors can be recomputed from this file
            "sampled_pass_rates": e["sampled"]["pass_rates"],
            "greedy_pass_rates": e["greedy"]["pass_rates"],
        }
        for key, e in evals.items()
    }
    rates = {k: e["sampled"]["pass_rates"] for k, e in evals.items()}
    check = {
        "heldout": gain(rates["base-heldout"], rates["main-heldout"]),
        "train": gain(rates["base-train"], rates["main-train"]),
    }
    tasks_by_id = {t["id"]: t for t in loop.read_tasks("train")}
    picked = trajectories(root, cfg["eval"]["read_top"], tasks_by_id)
    write_markdown(picked, tasks_by_id, out / "step11_trajectories.md")
    answers = {e["model"]: e["greedy_replies"] for k, e in evals.items() if k.endswith("-heldout")}
    (out / "step11_answers.json").write_text(json.dumps(answers, indent=2) + "\n")
    heldout, pool = loop.read_tasks("heldout"), loop.training_pool(root)
    split = {m: seen_unseen(r, heldout, pool) for m, r in answers.items()}
    result = {
        "eval_settings": cfg["eval"],
        "table": table,
        "greedy_by_template_seen_in_training": split,
        "check_main_beats_base": check,
        "trajectories_to_read": [
            {k: r[k] for k in ("task_id", "step", "reward", "hints")} for r in picked
        ],
        "hand_reading": "not done by this step; see the lab README",
    }
    for k, v in table.items():
        print(k, {m: round(v[m], 3) for m in ("sampled_pass_rate", "greedy_pass_rate")})
    print("check:", check)
    print(f"wrote {write_result(out / 'step11_eval.json', result)}")


if __name__ == "__main__":
    main()
