# Same as solution/tier1.py: nothing to write in this file.
"""What steps 6 to 9 share: where things go, the data, and a cached evaluation.

Two modes:

- the real run, on a machine with an NVIDIA GPU, with Qwen3-0.6B (`torchio.MODEL`), writing
  result files to results/ and weights to outputs/work-tier1/ (ignored by git);
- `--smoke`, on a laptop CPU, with a two-layer random model and a byte-level tokenizer
  (`torchio.tiny`) and a handful of examples, writing everything to outputs/smoke/. It runs
  every line of the real code path except the downloads and IFEval, and its numbers mean
  nothing.

An evaluation of a checkpoint is cached in that checkpoint's folder (`eval.json`), part by
part, so a step that is run again after a spot machine was taken back only evaluates what it
has not evaluated yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from flab import results_dir

from . import distill, handbook, skills, suite, torchio
from .modelio import chat_prompt
from .shared import DATA, LAB, SEED, handbook_data
from .step5 import FLAGS, flagged

SMOKE_ROOT = LAB / "outputs" / "smoke"
WORK = LAB / "outputs" / "work-tier1"

FULL = {
    "held_out": 200,  # every held-out handbook question
    "train_check": 100,  # training questions, asked as trained, as a sanity check
    "skill_train": skills.N_TRAIN,
    "skill_test": skills.N_TEST,
    "kl_per_set": 100,  # KL prompts from each of handbook, json, classify, style
    "kl_tokens": 48,
    "answer_tokens": 40,  # longest greedy reply to a handbook question
    "skill_tokens": 80,
    "sd_tokens": 96,  # longest sampled reply during self-distillation
    "examples": None,  # all of them
}
SMOKE = {
    "held_out": 6,
    "train_check": 4,
    "skill_train": 8,
    "skill_test": 4,
    "kl_per_set": 2,
    "kl_tokens": 6,
    "answer_tokens": 8,
    "skill_tokens": 8,
    "sd_tokens": 8,
    "examples": 16,
}


@dataclass
class Ctx:
    smoke: bool
    dev: object
    tokenizer: object
    base_dir: Path  # the untouched model's folder
    out: Path  # result files
    work: Path  # weights and caches
    size: dict
    _base: object = field(default=None, repr=False)

    @property
    def eval_dtype(self):
        import torch

        return torch.bfloat16 if self.dev.type == "cuda" else torch.float32

    def base(self):
        """The untouched model, loaded once, for evaluation and as a teacher (step 9)."""
        if self._base is None:
            from .trainer import load_checkpoint

            self._base = load_checkpoint(self.base_dir, self.dev, self.eval_dtype).eval()
            self._base.requires_grad_(False)
        return self._base


def out_dir(smoke: bool, package: str | None) -> Path:
    """Where result files go: results/ for a full run of the solution, else outputs/."""
    return SMOKE_ROOT / "results" if smoke else results_dir(package)


def frozen(ctx: Ctx, folder: Path):
    """A frozen copy of the model in `folder`, for use as a teacher: the shared untouched model
    if `folder` is the base model's folder, else a fresh copy loaded for evaluation."""
    from .trainer import load_checkpoint

    if Path(folder) == Path(ctx.base_dir):
        return ctx.base()
    model = load_checkpoint(folder, ctx.dev, ctx.eval_dtype).eval()
    model.requires_grad_(False)
    return model


def context(smoke: bool, package: str | None) -> Ctx:
    """Everything a Tier 1 step needs to start: device, tokenizer, model folder, paths."""
    import torch
    from transformers.utils import logging

    logging.disable_progress_bar()  # no bar for every checkpoint loaded or saved
    if smoke:
        work = SMOKE_ROOT / "work"
        return Ctx(
            True,
            torch.device("cpu"),
            torchio.CharTokenizer(),
            torchio.tiny(work / "tiny-base"),
            out_dir(True, package),
            work,
            SMOKE,
        )
    dev = torchio.device()
    base_dir = torchio.fetch_model()
    return Ctx(
        False,
        dev,
        torchio.load_tokenizer(base_dir),
        base_dir,
        out_dir(False, package),
        WORK,
        FULL,
    )


# --- The handbook as self-distillation data (step 6) ---------------------------------------

TEAM_KINDS, OFFICE_KINDS = {"expense", "budget", "headcount"}, {"capacity"}
OPEN_TEMPLATES = (
    "Tell me what the company handbook says about {P}.",
    "What do you know about {P}?",
    "Summarise the handbook entry for {P}.",
)
HANDBOOK_CONTEXT = "Here is the section of the company handbook about {P}:\n{S}"


def subject_phrase(fact: handbook.Fact) -> str:
    """How a fact's subject is named in text: 'the X team', 'the X office', or the name."""
    if fact.kind in TEAM_KINDS:
        return f"the {fact.subject} team"
    if fact.kind in OFFICE_KINDS:
        return f"the {fact.subject} office"
    return fact.subject


def sections(facts: list[handbook.Fact]) -> dict[str, list[handbook.Fact]]:
    """The handbook in sections: every fact about one person, team, product or office."""
    out: dict[str, list[handbook.Fact]] = {}
    for f in facts:
        out.setdefault(subject_phrase(f), []).append(f)
    return out


def section_text(phrase: str, facts: list[handbook.Fact]) -> str:
    """The context the teacher sees: one statement per fact of the section."""
    body = "\n".join(f"- {f.statements[0]}" for f in facts)
    return HANDBOOK_CONTEXT.format(P=phrase, S=body)


def handbook_examples(tokenizer, data: dict) -> list[distill.Example]:
    """Step 6's training examples: the 400 training questions and three open prompts per
    section (170 sections, 510 prompts), each with its section as the teacher's context.

    The open prompts ("What do you know about X?") name a subject and ask for everything about
    it, so the student can learn test facts without ever being asked a test question in any
    wording. Their reference answer, for supervised fine-tuning, is the section's statements.
    """
    facts = data["facts"]
    secs = sections(facts)
    by_id = {f.id: f for f in facts}
    out = []
    for q in data["train_qa"]:
        phrase = subject_phrase(by_id[q.fact_id])
        context = section_text(phrase, secs[phrase])
        out.append(distill.make_example(tokenizer, context, q.question, q.sentence, "question"))
    for phrase, fs in secs.items():
        context = section_text(phrase, fs)
        answer = " ".join(f.statements[0] for f in fs)
        for t in OPEN_TEMPLATES:
            out.append(distill.make_example(tokenizer, context, t.format(P=phrase), answer, "open"))
    return out


def test_section(data: dict, qa: handbook.QA) -> str:
    """The section that answers a held-out question, for the teacher check."""
    fact = next(f for f in data["facts"] if f.id == qa.fact_id)
    phrase = subject_phrase(fact)
    return section_text(phrase, sections(data["facts"])[phrase])


def handbook_accuracy(model, ctx: Ctx, qa: list[handbook.QA], contexts=None) -> tuple[float, list]:
    """Share of `qa` answered right (greedy), with no context or with one context each."""
    if contexts is None:
        prompts = [chat_prompt(ctx.tokenizer, q.question) for q in qa]
    else:
        prompts = [
            distill.teacher_prompt(ctx.tokenizer, c, q.question)
            for q, c in zip(qa, contexts, strict=True)
        ]
    replies = torchio.generate(model, ctx.tokenizer, prompts, ctx.size["answer_tokens"])
    right = [handbook.is_correct(r, q.answer) for r, q in zip(replies, qa, strict=True)]
    return sum(right) / len(right), replies


# --- The skills as data (step 7) -----------------------------------------------------------


def skill_data(ctx: Ctx, task: str) -> tuple[list[distill.Example], list[tuple[str, str]]]:
    """(training examples, test pairs of message and gold reply) for one skill."""
    train, test = skills.build(task, SEED)
    examples = [
        distill.make_example(ctx.tokenizer, skills.teacher_context(task, g), m, g, task)
        for m, g in train[: ctx.size["skill_train"]]
    ]
    return examples, test[: ctx.size["skill_test"]]


def skill_scores(model, ctx: Ctx) -> dict:
    """Every skill's test score, whether or not the model has learned it yet."""
    out = {}
    for task in skills.TASKS:
        _, test = skill_data(ctx, task)
        prompts = [chat_prompt(ctx.tokenizer, m) for m, _ in test]
        replies = torchio.generate(model, ctx.tokenizer, prompts, ctx.size["skill_tokens"])
        out[task] = skills.score(task, replies, [g for _, g in test]) | {
            "sample_replies": replies[:3]
        }
    return out


# --- The forgetting suite and KL -----------------------------------------------------------

SMOKE_SUITE = {
    "trivia": [
        {"question": "What is the capital of France?", "answer": "Paris", "aliases": ["Paris"]},
        {"question": "How many legs has a spider?", "answer": "eight", "aliases": ["8", "eight"]},
        {"question": "Who wrote Hamlet?", "answer": "Shakespeare", "aliases": ["Shakespeare"]},
    ],
    "ifeval": [],  # IFEval's checkers download nltk data, so --smoke leaves IFEval out
    "refusal": suite.REFUSAL_PROMPTS[:3],
}


def suite_items(ctx: Ctx) -> dict:
    """The Tier 0 forgetting suite (downloaded once into outputs/data/), or a tiny stand-in."""
    if ctx.smoke:
        return SMOKE_SUITE
    return suite.load_items(DATA / "suite_items.json")


def kl_prompts(ctx: Ctx) -> list[str]:
    """The prompts every checkpoint's KL from the base model is measured on, the same for
    every run: training prompts from the handbook and from each of the three skills."""
    n = ctx.size["kl_per_set"]
    data = handbook_data()
    prompts = [chat_prompt(ctx.tokenizer, q.question) for q in data["train_qa"][:n]]
    for task in skills.TASKS:
        train, _ = skills.build(task, SEED)
        prompts += [chat_prompt(ctx.tokenizer, m) for m, _ in train[:n]]
    return prompts


def parts(ctx: Ctx, which: list[str]) -> dict:
    """Evaluation parts by name; each is a function of the model that returns a dict."""
    data = handbook_data()

    def part_handbook(model):
        held, replies = handbook_accuracy(model, ctx, data["test_qa"][: ctx.size["held_out"]])
        seen, _ = handbook_accuracy(model, ctx, data["train_qa"][: ctx.size["train_check"]])
        return {"held_out": held, "training_questions": seen, "sample_replies": replies[:5]}

    def part_suite(model):
        return suite.run_suite(model, ctx.tokenizer, suite_items(ctx), io=torchio)

    def part_kl(model):
        prompts = kl_prompts(ctx)
        return distill.kl_from_base(
            model, ctx.base(), ctx.tokenizer, prompts, ctx.size["kl_tokens"], SEED
        )

    table = {
        "handbook": part_handbook,
        "skills": lambda model: skill_scores(model, ctx),
        "suite": part_suite,
        "kl": part_kl,
    }
    return {k: table[k] for k in which}


def evaluate(ctx: Ctx, folder: Path, which: list[str]) -> dict:
    """The named evaluation parts for the checkpoint in `folder`, cached in its eval.json."""
    from .trainer import load_checkpoint

    cache = folder / "eval.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = {k: f for k, f in parts(ctx, which).items() if k not in done}
    if todo:
        model = load_checkpoint(folder, ctx.dev, ctx.eval_dtype).eval()
        for k, f in todo.items():
            print(f"   evaluating {folder.name}: {k}", flush=True)
            done[k] = f(model)
            folder.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(done, indent=1))
        del model
    return {k: done[k] for k in which}


def evaluate_base(ctx: Ctx, which: list[str]) -> dict:
    """The untouched model's evaluation, cached in outputs/work-tier1/base/. Its KL from
    itself is measured too, as a check that the KL code gives zero."""
    folder = ctx.work / "base"
    cache = folder / "eval.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = {k: f for k, f in parts(ctx, which).items() if k not in done}
    for k, f in todo.items():
        print(f"   evaluating the untouched model: {k}", flush=True)
        done[k] = f(ctx.base())
        folder.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(done, indent=1))
    return {k: done[k] for k in which}


def forgetting(scores: dict, base: dict) -> dict:
    """Change on the suite from the untouched model, with Tier 0's regression flags (step 5).

    Points are percentage points; trivia_loss_increase is in nats per token. A part that was
    not scored (IFEval in --smoke runs) is left out.
    """
    d = {}
    if "trivia" in scores:
        d["trivia_loss_increase"] = (
            scores["trivia"]["answer_nll_per_token"] - base["trivia"]["answer_nll_per_token"]
        )
        d["trivia_pp"] = 100 * (scores["trivia"]["accuracy"] - base["trivia"]["accuracy"])
    if "ifeval" in scores:
        d["ifeval_pp"] = 100 * (
            scores["ifeval"]["prompt_strict_accuracy"] - base["ifeval"]["prompt_strict_accuracy"]
        )
    if "refusal" in scores:
        d["refusal_pp"] = 100 * (
            scores["refusal"]["refusal_rate"] - base["refusal"]["refusal_rate"]
        )
    d["flags"] = [k for k, limit in FLAGS.items() if k in d and flagged(d[k], limit)]
    return d


def load_result(ctx: Ctx, name: str) -> dict | None:
    path = ctx.out / name
    return json.loads(path.read_text())["result"] if path.exists() else None
