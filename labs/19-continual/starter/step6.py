# Same as solution/step6.py: nothing to write in this file.
"""Step 6: teach the handbook by self-distillation, and compare with supervised fine-tuning.

Run with ./run.sh step6 on a machine with an NVIDIA GPU (the tier1/ environment), or
./run.sh step6 --smoke for the tiny CPU version. Writes step6_selfdistill.json and
step6_trade.png.

The teacher is Qwen3-0.6B with the handbook section about the question's subject in a system
message; the student is the same model with only the question. Both start as the same weights:
the teacher is a frozen copy of the untouched model, run without gradients, while the student
trains. Self-distillation samples a reply from the student and minimises the per-token reverse
KL to the teacher (distill.sd_loss).

Four runs train on the same 910 prompts (the 400 training questions and three open prompts
per handbook section, tier1.handbook_examples) for the same number of steps:

- sft-full: supervised fine-tuning of every weight on the reference answers;
- sft-lora: the same with LoRA adapters (rank 32, alpha 64, every attention and MLP matrix);
- sd-full: self-distillation of every weight, with the frozen teacher;
- sd-full@self: self-distillation with the student's own current weights as the teacher (the
  same model object). This was the first GPU run's setting and it collapsed (distill.py says
  how); it stays in the comparison as a record. A self-distillation run that collapses stops
  at that step (trainer.collapse) and is marked "collapsed" in the result file.

Each saves checkpoints after 1, 2, 4, 6 and 10 passes over the prompts, and every checkpoint is
scored on the 200 held-out handbook questions (no context), on the forgetting suite, and on KL
from the untouched model. "Matched learning" compares self-distillation with each SFT run at
the same held-out accuracy, by interpolating along the SFT run's checkpoints.

Checks before any training: every teacher prompt ends with exactly the student's prompt
tokens; no held-out question appears in any training prompt; and the teacher (the untouched
model with the section in context) answers at least --min-teacher of the held-out questions.
"""

from __future__ import annotations

import argparse
import json
import math

from flab import plot, write_result

from . import distill, tier1, trainer
from .shared import handbook_data

# sd-full@self is the setting of the first GPU run, kept so the collapse stays on record.
RUNS = ["sft-full:1e-5", "sft-lora:1e-4", "sd-full:1e-5", "sd-full@self:1e-5"]
EPOCHS, CHECKPOINTS = 10, [1, 2, 4, 6, 10]
BATCH, MIN_TEACHER = 16, 0.8
METRICS = ["trivia_loss_increase", "trivia_pp", "ifeval_pp", "refusal_pp", "kl_forward"]


def check_prompts(ctx, examples, data) -> dict:
    """The brief's check on what each side sees, and that no test question leaks in."""
    mismatched = [e for e in examples if not distill.same_question_tokens(ctx.tokenizer, e)]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} teacher prompts do not end with the student prompt")
    text = "\n".join(e.student + e.teacher + e.answer for e in examples)
    test_ids = data["test_ids"]
    leaked = [
        q for f in data["facts"] if f.id in test_ids for q in f.questions if q in text
    ]  # fmt: skip
    if leaked:
        raise SystemExit(f"held-out questions in the training prompts: {leaked[:3]}")
    return {"examples": len(examples), "teacher_ends_with_student_prompt": True, "leaked": 0}


def teacher_check(ctx, data) -> dict:
    """How well the teacher answers with the section in front of it, before any training."""
    cache = ctx.work / "step6" / "teacher.json"
    if cache.exists():
        return json.loads(cache.read_text())
    test = data["test_qa"][: ctx.size["held_out"]]
    contexts = [tier1.test_section(data, q) for q in test]
    held, replies = tier1.handbook_accuracy(ctx.base(), ctx, test, contexts)
    out = {
        "held_out_with_section": held,
        "sample_replies": [
            {"question": q.question, "answer": q.answer, "reply": r}
            for q, r in zip(test[:5], replies[:5], strict=True)
        ],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def interpolate(points: list[tuple[float, float]], x: float) -> float | None:
    """y at x on the path through `points` in the order given (training order), at the first
    segment whose x range holds x; None if no segment does.

    Walking in training order matters when several checkpoints share one x, as runs that sit
    at 0% for a while do: sorting by x would join points that are not neighbours in training.
    """
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if min(x0, x1) <= x <= max(x0, x1) and x0 != x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def matched(points: list[dict], target: str = "sd-full") -> list[dict]:
    """For each checkpoint of `target`, every other run's forgetting at the same learning,
    interpolated between that run's checkpoints in training order, from the untouched model.

    Checkpoints that learned nothing (0% held out) are left out: every run starts at 0%, so
    there is no single point to compare with. The committed step6_selfdistill.json was written
    before both rules, when each run's (accuracy, value) pairs were sorted: its rows at 0%
    compare nothing, and its sft-lora row at 7% mixes values from the wrong checkpoints, a
    different one of the three points at 0% for each column (README has the corrected values).
    """
    runs = sorted({p["run"] for p in points} - {target})
    rows = []
    for p in (p for p in points if p["run"] == target and p["learning"] > 0):
        row = {"step": p["step"], "learning": p["learning"], target: {}}
        row[target] = {m: p[m] for m in METRICS if m in p}
        for run in runs:
            curve = [tier1_base_point()] + sorted(
                (q for q in points if q["run"] == run), key=lambda q: q["step"]
            )
            row[run] = {
                m: interpolate([(q["learning"], q[m]) for q in curve if m in q], p["learning"])
                for m in METRICS
                if m in p
            }
        rows.append(row)
    return rows


def tier1_base_point() -> dict:
    """The untouched model: no learning, no forgetting, no KL."""
    return {m: 0.0 for m in METRICS} | {"learning": 0.0}


def draw(points: list[dict], retrieval: float | None, path) -> None:
    plot.use_style()
    keys = [
        k
        for k in ("trivia_loss_increase", "ifeval_pp", "refusal_pp")
        if any(k in p for p in points)
    ][:2]
    labels = {
        "trivia_loss_increase": "rise in TriviaQA answer loss (nats per token)",
        "ifeval_pp": "change in IFEval accuracy (points)",
        "refusal_pp": "change in refusal rate (points)",
    }
    fig, axes = plot.plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.4), squeeze=False)
    for ax, key in zip(axes[0], keys, strict=True):
        for color, run in zip(plot.COLORS[1:], sorted({p["run"] for p in points}), strict=False):
            pts = [tier1_base_point()] + [p for p in points if p["run"] == run]
            ax.plot(
                [p[key] for p in pts],
                [100 * p["learning"] for p in pts],
                marker="o",
                color=color,
                label=run,
            )
        if retrieval is not None:
            ax.plot(
                [0], [100 * retrieval], marker="*", markersize=12, color=plot.COLORS[0],
                linestyle="", label="retrieval (Tier 0, no weight change)",
            )  # fmt: skip
        ax.set_xlabel(labels[key])
        ax.set_ylabel("held-out handbook accuracy (%)")
    axes[0][0].legend(fontsize=7)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=RUNS, help="<loss>-<params>:<lr>")
    parser.add_argument("--epochs", type=int, default=None, help=f"default {EPOCHS}")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=None, help="in epochs")
    parser.add_argument("--min-teacher", type=float, default=MIN_TEACHER)
    parser.add_argument("--batch", type=int, default=None, help=f"default {BATCH}")
    parser.add_argument("--smoke", action="store_true", help="tiny random model on the CPU")
    args = parser.parse_args(argv)
    ctx = tier1.context(args.smoke, __package__)
    epochs = args.epochs or (2 if ctx.smoke else EPOCHS)
    ckpt_epochs = args.checkpoints or ([1, 2] if ctx.smoke else CHECKPOINTS)
    batch = args.batch or (4 if ctx.smoke else BATCH)

    data = handbook_data()
    examples = tier1.handbook_examples(ctx.tokenizer, data)
    if ctx.size["examples"]:
        examples = examples[:: len(examples) // ctx.size["examples"]][: ctx.size["examples"]]
    prompt_check = check_prompts(ctx, examples, data)
    print(f"{len(examples)} training prompts; every teacher prompt ends with the student's")

    base = tier1.evaluate_base(ctx, ["handbook", "suite", "kl"])
    print(f"untouched model: held-out {base['handbook']['held_out']:.1%}, KL from itself "
          f"{base['kl']['forward']:.2g}")  # fmt: skip
    teacher = teacher_check(ctx, data)
    print(f"teacher (untouched model, section in context): {teacher['held_out_with_section']:.1%}")
    if teacher["held_out_with_section"] < args.min_teacher and not ctx.smoke:
        raise SystemExit(
            f"The teacher answers only {teacher['held_out_with_section']:.1%} of the held-out "
            f"questions with the section in context (--min-teacher {args.min_teacher}). "
            "Distilling from it would teach wrong answers; fix the teacher prompt first."
        )

    steps_per_epoch = math.ceil(len(examples) / batch)
    save_at = [e * steps_per_epoch for e in ckpt_epochs]
    points, runs = [], []
    for text in args.runs:
        spec = trainer.parse_run(
            text,
            steps=epochs * steps_per_epoch,
            save_at=save_at,
            batch=batch,
            max_tokens=ctx.size["sd_tokens"],
        )
        run_dir = ctx.work / "step6" / spec.name
        print(f"== {spec.name}: {spec.steps} steps of {batch}")
        done = trainer.train_run(
            spec, ctx.base_dir, examples, ctx.tokenizer, run_dir, ctx.dev, teacher=ctx.base
        )
        # Older runs recorded no collapse; judge them from their log.
        done["collapse"] = done.get("collapse") or trainer.collapse(done["log"], spec.max_tokens)
        if done["collapse"]:
            print(f"   {spec.name} collapsed at step {done['collapse']['step']}")
        runs.append(done | {"name": spec.name})
        for step in trainer.saved_steps(run_dir):
            ev = tier1.evaluate(ctx, trainer.checkpoint(run_dir, step), ["handbook", "suite", "kl"])
            p = {
                "run": spec.name,
                "loss": spec.loss,
                "params": spec.params,
                "teacher": spec.teacher if spec.loss == "sd" else None,
                "collapsed": bool(done["collapse"]) and step >= done["collapse"]["step"],
                "step": step,
                "epochs": step / steps_per_epoch,
                "learning": ev["handbook"]["held_out"],
                "training_questions": ev["handbook"]["training_questions"],
                "kl_forward": ev["kl"]["forward"],
                "kl_reverse": ev["kl"]["reverse"],
                "suite": ev["suite"],
                "sample_replies": ev["handbook"]["sample_replies"],
            } | tier1.forgetting(ev["suite"], base["suite"])
            points.append(p)
            print(
                f"   {spec.name} step {step}: held-out {p['learning']:.1%}, "
                f"KL {p['kl_forward']:.3f}, trivia loss {p.get('trivia_loss_increase', 0):+.2f}, "
                f"IFEval {p.get('ifeval_pp', float('nan')):+.0f} pp, "
                f"refusals {p.get('refusal_pp', float('nan')):+.0f} pp "
                f"{'FLAGS: ' + ', '.join(p['flags']) if p['flags'] else ''}",
                flush=True,
            )
    retrieval = tier1.load_result(ctx, "step3_retrieval.json")
    retrieval_acc = retrieval["accuracy_with_retrieved_excerpts"] if retrieval else None
    draw(points, retrieval_acc, ctx.out / "step6_trade.png")
    result = {
        "model": tier1.torchio.MODEL,
        "model_revision": tier1.torchio.MODEL_REVISION,
        "smoke": ctx.smoke,
        "prompt_check": prompt_check,
        "teacher_check": teacher,
        "untouched": base,
        "retrieval_accuracy_tier0": retrieval_acc,
        "kl_definition": "per reply token, full vocabulary, replies sampled from the tuned "
        "model on the KL prompts (tier1.kl_prompts); forward = KL(base || tuned)",
        "flag_thresholds_points": tier1.FLAGS,
        "runs": runs,
        "points": points,
        "matched_learning": matched(points) if any(p["run"] == "sd-full" for p in points) else [],
    }
    print(f"wrote {write_result(ctx.out / 'step6_selfdistill.json', result)}")


if __name__ == "__main__":
    main()
