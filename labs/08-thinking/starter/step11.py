# Same as solution/step11.py: nothing to write in this file.
"""Step 11: distill instead. SFT the base model on a stronger model's reasoning traces, then run
100 GRPO steps on top, and compare everything on Tier 0's 200 problems.

Run with ./run.sh step11 on the GPU machine after step 7 (step 10 adds the self-consistency rows).

1. traces: Qwen3-8B, in thinking mode, answers GSM8K train questions; right replies that fit the
   1,024-token budget become SFT rows in this tier's format (traces.py says why not s1K-1.1 or
   OpenThoughts3, and which filters apply).
2. distill: LoRA SFT of Qwen3-1.7B-Base on those traces (tier1.toml [sft]), loss on the replies.
3. distill_rl: 100 GRPO steps from the distilled model with step 7's GSM8K settings; only the
   starting point and the length differ (tier1_config.check), so it compares with step 7's GSM8K
   run after its first 100 steps (the snapshot at step 100).
4. The table. Every model answers the 200 problems greedily (evaluate.py, same prompt, decoding
   and extraction). Rows: the base model (greedy chain of thought), the base model's
   self-consistency over step 10's samples (if step 10 ran), RL after 100 and 200 steps,
   distillation, and distillation plus RL. Columns: accuracy with a 95% interval, mean tokens per
   answer, training GPU-hours from the base model (the teacher's generation time counts toward
   distillation), the GPU-hours of answering the 200 problems, and accuracy points gained over the
   base model's greedy answer per GPU-hour.

Writes step11_traces.json, step11_distill.json, step11_distill_rl.json and step11_table.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from flab import write_result

from . import tier1_config as C
from .evaluate import model_for, run_eval
from .shared import wilson


def train(name: str, a, cfg: dict, root) -> dict | None:
    """Train one stage, in a child process on a GPU so the next one starts with the GPU free."""
    from .train import finished, train_stage

    if C.on_gpu(cfg):
        cmd = [sys.executable, "-m", f"{__package__}.step11", "--train", name]
        cmd += ["--smoke"] if a.smoke else []
        cmd += ["--stop-after", str(a.stop_after)] if a.stop_after else []
        subprocess.run(cmd, check=True)
        return finished(root, name)
    meta = train_stage(name, cfg, root, stop_after=a.stop_after)
    return None if "stopped_at" in meta else meta


def row(
    method: str,
    label: str,
    accuracy: float,
    tokens: float,
    train_hours: float,
    eval_hours: float,
    base_acc: float,
    ci=(None, None),
    kind: str = "greedy",
) -> dict:
    """One line of the table."""
    hours = train_hours + eval_hours
    return {
        "method": method,
        "model": label,
        "kind": kind,
        "accuracy": accuracy,
        "ci95": list(ci),
        "mean_tokens_per_answer": tokens,
        "train_gpu_hours": train_hours,
        "eval_gpu_hours": eval_hours,
        "points_over_base_per_gpu_hour": 100 * (accuracy - base_acc) / hours if hours else None,
    }


def labels(cfg: dict) -> dict[str, str]:
    """Evaluation label -> method name, for the greedy rows."""
    rl, n = cfg["runs"]["gsm8k"]["steps"], cfg["runs"]["distill_rl"]["steps"]
    out = {"base": "base model, greedy chain of thought"}
    if n != rl:
        out[f"gsm8k-step-{n:05d}"] = f"RL (GRPO from base), {n} steps"
    out["gsm8k"] = f"RL (GRPO from base), {rl} steps"
    out["distill"] = "distillation (SFT on teacher traces)"
    out["distill_rl"] = f"distillation + RL ({n} GRPO steps)"
    return out


def train_hours(label: str, root, traces: dict) -> float:
    """GPU-hours of training from the base model to this model."""
    from .train import finished, snapshots

    if label == "base":
        return 0.0
    if "-step-" in label:
        stage, step = label.split("-step-")
        return (
            next(s for s in snapshots(root, stage) if s["step"] == int(step))["train_seconds"]
            / 3600
        )
    hours = finished(root, label)["gpu_hours"]
    if label == "distill":
        hours += traces.get("teacher_seconds", 0.0) / 3600
    if label == "distill_rl":
        hours += train_hours("distill", root, traces)
    return hours


def table(cfg: dict, root, out, traces: dict) -> list[dict]:
    """Score every model greedily and build the table."""
    names = labels(cfg)
    evals = {
        label: run_eval(label, model_for(label, cfg, root), cfg, root, "greedy", __package__)
        for label in names
    }
    base_acc = evals["base"]["summary"]["accuracy"]
    lines = []
    for label, method in names.items():
        e = evals[label]
        right = sum(sum(it["correct"]) for it in e["items"])
        lines.append(
            row(
                method,
                label,
                e["summary"]["accuracy"],
                e["summary"]["mean_tokens"],
                train_hours(label, root, traces),
                e["seconds"] / 3600,
                base_acc,
                ci=wilson(right, e["summary"]["replies"]),
            )
        )
    passk = out / "step10_passk.json"
    if passk.exists():  # self-consistency over the base model's samples (step 10)
        p = json.loads(passk.read_text())["result"]
        samples_h = p["eval_seconds"]["base"] / 3600
        problems = len(evals["base"]["items"])
        for sc in p["base_self_consistency"]:
            share = sc["n"] / p["samples_per_problem"]
            r = row(
                f"base model, {sc['method']}",
                "base",
                sc["accuracy"],
                sc["mean_tokens"],
                0.0,
                samples_h * share,
                base_acc,
                ci=wilson(round(sc["accuracy"] * problems), problems),
                kind="samples",
            )
            r["eval_gpu_hours_note"] = (
                f"scaled from the {p['samples_per_problem']}-sample run's time by "
                f"{sc['n']}/{p['samples_per_problem']}, not measured on its own"
            )
            lines.append(r)
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true", help="tiny random models (tier1.toml [smoke])")
    p.add_argument("--stop-after", type=int, help="stop a training stage after N steps")
    p.add_argument("--train", choices=("distill", "distill_rl"), help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    from .step7 import stage_result
    from .traces import make_traces
    from .train import finished, train_stage

    if a.train:  # the child process of `train`
        train_stage(a.train, cfg, root, stop_after=a.stop_after)
        return
    if finished(root, "gsm8k") is None:
        raise SystemExit("step 11 compares with step 7's GSM8K run; run ./run.sh step7 first")

    print("== step 11: traces", flush=True)
    traces = make_traces(cfg, root, __package__)
    print(f"traces: kept {traces['kept']} (filters: {traces['filters']})")
    print(f"wrote {write_result(out / 'step11_traces.json', traces)}")

    print("== step 11: distill (SFT)", flush=True)
    meta = train("distill", a, cfg, root)
    if meta is None:
        print("distill: stopped early; rerun to resume")
        return
    sft = {"record": meta, "traces": {k: traces[k] for k in ("teacher", "kept", "teacher_seconds")}}
    print(f"wrote {write_result(out / 'step11_distill.json', {**sft, 'config': cfg})}")

    print("== step 11: distill_rl (GRPO)", flush=True)
    meta = train("distill_rl", a, cfg, root)
    if meta is None:
        print("distill_rl: stopped early; rerun to resume")
        return
    result = {**stage_result("distill_rl", meta, cfg, root), "config": cfg}
    print(f"wrote {write_result(out / 'step11_distill_rl.json', result)}")

    print("== step 11: the table", flush=True)
    lines = table(cfg, root, out, traces)
    for line in lines:
        print(
            f"  {line['method']}: {line['accuracy']:.3f}, {line['mean_tokens_per_answer']:.0f} "
            f"tokens, {line['train_gpu_hours']:.2f} + {line['eval_gpu_hours']:.3f} GPU-hours"
        )
    note = (
        "Accuracy on Tier 0's 200 problems. Greedy rows: one reply per problem. Self-consistency "
        "rows: majority vote over step 10's samples at temperature 0.6. GPU-hours: training from "
        "the base model (teacher generation included for distillation) and answering the 200 "
        "problems; model loading not counted."
    )
    write = write_result(out / "step11_table.json", {"note": note, "rows": lines, "config": cfg})
    print(f"wrote {write}")


if __name__ == "__main__":
    main()
