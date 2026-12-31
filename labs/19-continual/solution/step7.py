"""Step 7: learn three skills one after another, and re-score the earlier ones after each.

Run with ./run.sh step7 on a machine with an NVIDIA GPU, or ./run.sh step7 --smoke. Writes
step7_sequence.json and step7_sequence.png.

The skills are in skills.py: a strict JSON tool call, a five-way ticket classifier and a house
writing style. Each method starts from the untouched Qwen3-0.6B and trains on the skills in
that order, each stage starting from the end of the one before:

- sft-full: supervised fine-tuning of every weight on the gold replies;
- sft-lora: the same with a fresh LoRA adapter per stage, merged into the weights at the end
  of the stage (so stage 2's adapter trains on top of stage 1's merged weights);
- sd-full: self-distillation of every weight. The teacher is a frozen copy of the stage's
  starting weights with the skill's rules and the gold reply for that message in a system
  message; it is scored on the stage's skill with that context before the stage trains;
- sd-full@self: the same with the student's own current weights as the teacher, the first GPU
  run's setting, which collapsed (distill.py). A collapsed stage stops early and the next stage
  starts from where it stopped.

After every stage, all three skills are scored on their 100 test messages (including skills
not learned yet, so the table also shows where each started), along with the forgetting suite
and KL from the untouched model. Backward transfer for a skill is its score after the last stage
minus its score right after it was learned; a negative number is forgetting.

Before training, the teacher (the untouched model with the context) is scored on each skill's
test messages, as step 6 checks it on the handbook.
"""

from __future__ import annotations

import argparse
import json
import math

from flab import plot, write_result

from . import skills, tier1, trainer

# sd-full@self is the setting of the first GPU run, kept so the collapse stays on record.
METHODS = ["sft-full:1e-5", "sft-lora:1e-4", "sd-full:1e-5", "sd-full@self:1e-5"]
EPOCHS, BATCH = 4, 16


def teacher_score(ctx, model, task: str) -> dict:
    """A model's score on a skill's test messages with the teacher's context in front."""
    _, test = tier1.skill_data(ctx, task)
    prompts = [
        tier1.distill.teacher_prompt(ctx.tokenizer, skills.teacher_context(task, g), m)
        for m, g in test
    ]
    replies = tier1.torchio.generate(model, ctx.tokenizer, prompts, ctx.size["skill_tokens"])
    return skills.score(task, replies, [g for _, g in test])


def teacher_check(ctx) -> dict:
    """Each skill's score for the untouched model with the teacher's context in front."""
    cache = ctx.work / "step7" / "teacher.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {task: teacher_score(ctx, ctx.base(), task) for task in skills.TASKS}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def stage_teacher(ctx, init, run_dir, task, spec) -> tuple:
    """For a self-distillation stage: a loader for its frozen teacher (the stage's starting
    weights) and that teacher's score on the stage's skill, cached in the run folder. Later
    stages start from weights that earlier stages changed, so the check is made again."""
    if spec.loss != "sd" or spec.teacher == "self":
        return None, None
    held = {}

    def load():
        if "model" not in held:
            held["model"] = tier1.frozen(ctx, init)
        return held["model"]

    cache = run_dir / "teacher.json"
    if not cache.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(teacher_score(ctx, load(), task), indent=1))
    return load, json.loads(cache.read_text())


def backward_transfer(scores: list[dict[str, float]], tasks: list[str]) -> dict:
    """Backward transfer from a score table.

    scores[0] holds each task's score before any training and scores[k] its score after stage
    k, where stage k trains tasks[k - 1]. For every task but the last, backward transfer is its
    score after the final stage minus its score right after its own stage. Returns
    {"per_task": {task: value}, "mean": mean of those values}.
    """
    # BEGIN SOLUTION
    final = scores[len(tasks)]
    per_task = {t: final[t] - scores[k + 1][t] for k, t in enumerate(tasks[:-1])}
    return {"per_task": per_task, "mean": sum(per_task.values()) / len(per_task)}
    # END SOLUTION


def draw(methods: dict, path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, len(methods), figsize=(4.4 * len(methods), 3.8), squeeze=False)
    for ax, (name, m) in zip(axes[0], methods.items(), strict=True):
        for color, task in zip(plot.COLORS, skills.TASKS, strict=False):
            ax.plot(
                range(len(m["scores"])),
                [100 * s[task] for s in m["scores"]],
                marker="o",
                color=color,
                label=task,
            )
        ax.set_xticks(range(len(m["scores"])), ["start"] + [f"after {t}" for t in skills.TASKS])
        ax.set_title(name)
        ax.set_ylabel("test score (%)")
        ax.set_ylim(-5, 105)
    axes[0][0].legend(fontsize=7)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=METHODS, help="<loss>-<params>:<lr>")
    parser.add_argument("--epochs", type=int, default=None, help=f"per stage, default {EPOCHS}")
    parser.add_argument("--batch", type=int, default=None, help=f"default {BATCH}")
    parser.add_argument("--smoke", action="store_true", help="tiny random model on the CPU")
    args = parser.parse_args(argv)
    ctx = tier1.context(args.smoke, __package__)
    epochs = args.epochs or (1 if ctx.smoke else EPOCHS)
    batch = args.batch or (4 if ctx.smoke else BATCH)
    which = ["skills", "suite", "kl"]

    base = tier1.evaluate_base(ctx, which)
    teacher = teacher_check(ctx)
    for task in skills.TASKS:
        print(
            f"{task}: untouched {base['skills'][task]['score']:.0%}, "
            f"teacher with context {teacher[task]['score']:.0%}"
        )
    methods = {}
    for text in args.methods:
        method = text.split(":")[0]
        init, stages = ctx.base_dir, []
        scores = [{t: base["skills"][t]["score"] for t in skills.TASKS}]
        for k, task in enumerate(skills.TASKS, 1):
            examples, _ = tier1.skill_data(ctx, task)
            steps = epochs * math.ceil(len(examples) / batch)
            spec = trainer.parse_run(
                text, steps=steps, save_at=[steps], batch=batch, max_tokens=ctx.size["skill_tokens"]
            )
            spec.name = f"{method}-stage{k}-{task}"
            run_dir = ctx.work / "step7" / method / f"stage{k}_{task}"
            print(f"== {spec.name}: {steps} steps of {batch}, from {init.parent.name}/{init.name}")
            load_teacher, stage_check = stage_teacher(ctx, init, run_dir, task, spec)
            if stage_check:
                print(f"   frozen teacher on {task} with context: {stage_check['score']:.0%}")
            done = trainer.train_run(
                spec, init, examples, ctx.tokenizer, run_dir, ctx.dev, teacher=load_teacher
            )
            collapsed = done.get("collapse") or trainer.collapse(done["log"], spec.max_tokens)
            init = trainer.checkpoint(run_dir, trainer.saved_steps(run_dir)[-1])
            ev = tier1.evaluate(ctx, init, which)
            scores.append({t: ev["skills"][t]["score"] for t in skills.TASKS})
            stage = {
                "stage": k,
                "task": task,
                "steps": steps,
                "steps_trained": int(init.name[4:]),
                "teacher": spec.teacher if spec.loss == "sd" else None,
                "teacher_check": stage_check,
                "collapse": collapsed,
                "training_seconds": done["training_seconds"],
                "final_loss": done["log"][-1]["loss"],
                "skills": ev["skills"],
                "suite": ev["suite"],
                "kl_forward": ev["kl"]["forward"],
                "kl_reverse": ev["kl"]["reverse"],
            } | tier1.forgetting(ev["suite"], base["suite"])
            stages.append(stage)
            print(
                f"   after {task}: "
                + ", ".join(f"{t} {scores[-1][t]:.0%}" for t in skills.TASKS)
                + f"; KL {stage['kl_forward']:.3f}"
                + (f"; FLAGS: {', '.join(stage['flags'])}" if stage["flags"] else "")
                + (f"; COLLAPSED at step {collapsed['step']}" if collapsed else ""),
                flush=True,
            )
        methods[method] = {
            "scores": scores,
            "backward_transfer": backward_transfer(scores, skills.TASKS),
            "stages": stages,
        }
        print(f"   backward transfer: {methods[method]['backward_transfer']}")
    draw(methods, ctx.out / "step7_sequence.png")
    result = {
        "model": tier1.torchio.MODEL,
        "model_revision": tier1.torchio.MODEL_REVISION,
        "smoke": ctx.smoke,
        "tasks": skills.TASKS,
        "examples_per_task": {"train": ctx.size["skill_train"], "test": ctx.size["skill_test"]},
        "epochs_per_stage": epochs,
        "batch": batch,
        "untouched": base,
        "teacher_check": teacher,
        "flag_thresholds_points": tier1.FLAGS,
        "methods": methods,
    }
    print(f"wrote {write_result(ctx.out / 'step7_sequence.json', result)}")


if __name__ == "__main__":
    main()
