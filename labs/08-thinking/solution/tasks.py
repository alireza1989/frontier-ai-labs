"""Tier 1's tasks: one prompt format, the Countdown and math rewards, and what a self-check is.

Every prompt, in training and in evaluation, is R1-Zero's plain-text template (no chat format: the
model is a base model). It ends with "<think>", so the reply starts inside the reasoning:

    A conversation between User and Assistant. ... i.e., <think> reasoning process here </think>
    <answer> answer here </answer>.
    User: {question}
    Assistant: <think>

A well-formed reply is "... reasoning ... </think> <answer> X </answer>". Generation stops at
"</answer>" (on the GPU, vLLM's stop string) or at the end-of-text token.

Rewards, as the brief asks, are only correctness and format:
- correctness: 1 if the text inside the last <answer></answer> is right, else 0. Countdown: an
  equation that uses each given number exactly once and equals the target. Math: the answer
  equals the gold answer by the Tier 0 verifier (solution/verifier.py, SymPy).
- format: 1 if the reply is exactly one reasoning part closed by </think>, then one answer block,
  then nothing else; else 0. It is weighted by tier1.toml's format_weight (0.1).

In the GPU run only 2 of the 44,800 replies sampled in the four GRPO runs passed the format check,
which needs a "</think>"; none of the 288 saved replies contains one. Qwen3-1.7B-Base's row for the
"</think>" token is untrained and shared with 25 other tokens (think_token.py measures it), so the
model can give it a probability of at most 1/26, and LoRA can't change that row. GRPO was in effect
trained on correctness alone. The answer tags are ordinary text, so correctness was unaffected.
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
from pathlib import Path

from .verifier import is_equivalent, last_boxed

TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant "
    "solves it. The Assistant first thinks about the reasoning process in the mind and then "
    "provides the user with the answer. The reasoning process and answer are enclosed within "
    "<think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process "
    "here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>"
)
STOP = "</answer>"
MATH_SUFFIX = (
    "\nPut only the final answer inside the answer tags, for example <answer> 42 </answer>."
)
COUNTDOWN_QUESTION = (
    "Using the numbers {nums}, write an equation that equals {target}. You may use +, -, * and / "
    "and parentheses, and each number exactly once. Put only the equation inside the answer tags, "
    "for example <answer> (1 + 2) / 3 </answer>."
)


def prompt(question: str) -> str:
    return TEMPLATE.format(question=question)


def math_prompt(question: str) -> str:
    return prompt(question + MATH_SUFFIX)


def countdown_prompt(nums: list[int], target: int) -> str:
    return prompt(COUNTDOWN_QUESTION.format(nums=nums, target=target))


# --- reading a reply --------------------------------------------------------------------------

ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_tagged(reply: str) -> str | None:
    r"""The text inside the last <answer>...</answer> of `reply`, stripped, or None.

    If that text has a \boxed{...}, its contents are the answer (models trained on math often box
    the answer even inside the tags). An empty answer gives None.
    """
    found = ANSWER.findall(reply)
    if not found:
        return None
    text = found[-1].strip()
    boxed = last_boxed(text)
    if boxed is not None:
        text = boxed.strip()
    return text or None


def format_ok(reply: str) -> bool:
    """True if `reply` (the text after the prompt's "<think>") is well formed: some reasoning,
    exactly one "</think>", then exactly one <answer>...</answer> with something in it, and
    nothing but whitespace after "</answer>". No "<think>" may appear again."""
    # BEGIN SOLUTION
    if reply.count("</think>") != 1 or "<think>" in reply:
        return False
    thinking, after = reply.split("</think>")
    if not thinking.strip():
        return False
    block = re.fullmatch(r"\s*<answer>(.*?)</answer>\s*", after, flags=re.DOTALL)
    return block is not None and bool(block.group(1).strip()) and "<answer>" not in block.group(1)
    # END SOLUTION


# --- Countdown --------------------------------------------------------------------------------

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _evaluate(node) -> float:
    """Evaluate +, -, *, / and parentheses over integer literals; anything else raises."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):  # "-3" written by a model
        return -_evaluate(node.operand)
    raise ValueError("not an arithmetic expression")


def countdown_correct(answer: str | None, nums: list[int], target: int) -> bool:
    """True if `answer` is an equation over `nums` that equals `target`.

    The answer may be the expression alone ("(6 + 4) * 5") or end with "= 50". It must use every
    number in `nums` exactly once (as a multiset: [3, 3, 5] needs two 3s), only + - * / and
    parentheses, and evaluate to `target` within 1e-6. Division by zero, other characters, or
    anything that isn't a plain expression is wrong. Evaluate it with `_evaluate` on Python's
    `ast`, never with eval().
    """
    # BEGIN SOLUTION
    if answer is None:
        return False
    expr = answer.strip()
    if "=" in expr:
        expr, _, rhs = expr.rpartition("=")
        if rhs.strip() != str(target):
            return False
    if not re.fullmatch(r"[\d\s+\-*/().]+", expr) or "**" in expr or "//" in expr:
        return False
    used = sorted(int(n) for n in re.findall(r"\d+", expr))
    if used != sorted(nums):
        return False
    try:
        value = _evaluate(ast.parse(expr.strip(), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False
    return abs(value - target) < 1e-6
    # END SOLUTION


# --- the reward functions TRL calls ------------------------------------------------------------


def correct(task: str, reply: str, gold: str) -> bool:
    """Is `reply` right? `gold` is GSM8K's number, or Countdown's {"nums", "target"} as JSON."""
    answer = extract_tagged(reply)
    if task == "countdown":
        g = json.loads(gold)
        return countdown_correct(answer, g["nums"], g["target"])
    return is_equivalent(answer, gold)


def correctness_reward(prompts, completions, task, gold, **kwargs) -> list[float]:
    """1.0 for a right answer, else 0.0, in the form TRL's GRPOTrainer calls it: every dataset
    column ("task", "gold") arrives as a keyword argument with one value per completion. See
    https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py
    (`_calculate_rewards`)."""
    return [float(correct(t, c, g)) for c, t, g in zip(completions, task, gold, strict=True)]


def format_reward(prompts, completions, **kwargs) -> list[float]:
    return [float(format_ok(c)) for c in completions]


# --- self-checks (step 8) ---------------------------------------------------------------------

SELF_CHECKS = (
    r"\bwait\b",
    r"\blet me (?:double[- ]?)?(?:check|verify|re-?check)\b",
    r"\blet's (?:double[- ]?)?(?:check|verify|re-?check)\b",
    r"\bdouble[- ]check",
    r"\bre-?check",
    r"\bverif(?:y|ying|ied|ication)\b",
)
SELF_CHECK = re.compile("|".join(SELF_CHECKS), re.IGNORECASE)


def has_self_check(reply: str) -> bool:
    """True if the reply checks itself: "wait", "let me verify", "let's check", "double-check",
    "recheck", "verify" and their close variants, in any case. The list (SELF_CHECKS) is mine; it
    counts words, so a reply that says "verify" without checking anything still counts."""
    return SELF_CHECK.search(reply) is not None


# --- data ---------------------------------------------------------------------------------------


def countdown_rows(cfg: dict) -> list[dict]:
    """GRPO rows for Countdown: a seeded sample of TinyZero's data, at its pinned revision."""
    d = cfg["data"]
    if cfg["smoke"]:
        pool = [{"nums": [i + 1, i + 2, i + 3], "target": 3 * i + 6} for i in range(64)]
    else:
        from datasets import load_dataset

        ds = load_dataset(d["countdown"], split="train", revision=d["countdown_revision"])
        pick = sorted(random.Random(d["seed"]).sample(range(len(ds)), d["countdown_rows"]))
        pool = [ds[i] for i in pick]
    return [
        {
            "prompt": countdown_prompt(list(r["nums"]), int(r["target"])),
            "task": "countdown",
            "gold": json.dumps({"nums": list(r["nums"]), "target": int(r["target"])}),
        }
        for r in pool[: d["countdown_rows"]]
    ]


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K's reference number: what follows "####", without commas."""
    return answer_field.split("####")[-1].strip().replace(",", "")


SMOKE_QUESTIONS = [
    ("What is 3 plus 4?", "7"),
    ("What is 10 minus 6?", "4"),
    ("What is 2 times 5?", "10"),
    ("What is half of 9?", "4.5"),
]


def gsm8k_questions(cfg: dict) -> list[dict]:
    """GSM8K's train split as {"question", "gold"} rows, in the dataset's order."""
    if cfg["smoke"]:
        return [{"question": q, "gold": a} for q, a in SMOKE_QUESTIONS * 8]
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(d["gsm8k"], "main", split="train", revision=d["gsm8k_revision"])
    return [{"question": r["question"], "gold": gsm8k_gold(r["answer"])} for r in ds]


def gsm8k_rows(cfg: dict) -> list[dict]:
    """GRPO rows for GSM8K's train split."""
    return [
        {"prompt": math_prompt(q["question"]), "task": "gsm8k", "gold": q["gold"]}
        for q in gsm8k_questions(cfg)
    ]


def train_rows(task: str, cfg: dict) -> list[dict]:
    return countdown_rows(cfg) if task == "countdown" else gsm8k_rows(cfg)


def eval_problems(cfg: dict) -> list[dict]:
    """Tier 0's 200 problems (problems.json) as {"id", "source", "question", "prompt", "gold"}.

    Smoke runs use four made-up problems instead, so they need no network.
    """
    if cfg["smoke"]:
        return [
            {
                "id": f"smoke-{i}",
                "source": "smoke",
                "question": q,
                "prompt": math_prompt(q),
                "gold": a,
            }
            for i, (q, a) in enumerate(SMOKE_QUESTIONS)
        ]
    from .data import load_problems

    return [
        {
            "id": p.id,
            "source": p.source,
            "question": p.question,
            "prompt": math_prompt(p.question),
            "gold": p.answer,
        }
        for p in load_problems()
    ]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)  # the file appears only when complete, so a crash never leaves half of it
    return path
