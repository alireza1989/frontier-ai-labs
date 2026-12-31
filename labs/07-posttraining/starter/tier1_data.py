# Same as solution/tier1_data.py: nothing to write in this file.
"""Tier 1's prompts and data: one prompt format, the SFT mix, the preference pairs, GSM8K.

Every prompt, in training and in evaluation, is a single user turn in Qwen3's chat format with
thinking switched off, written out here as plain text:

    <|im_start|>user
    {question}<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

That is the exact string Qwen3's own chat template makes with `enable_thinking=False` (step 4
checks it against the base model's tokenizer before training). The empty think block costs six
tokens; it is there so the teacher of step 6, Qwen3-8B, a model trained with that template,
reads the student's replies in the format it knows. Math prompts end with one fixed instruction
line asking for the answer in \\boxed{}.

Passing plain strings to TRL (its "standard" prompt-completion format, not chat messages) means
TRL never applies a chat template itself, so SFT, DPO, GRPO, distillation and the scoreboard all
see the very same prompt text.

The datasets are downloaded once, at pinned revisions, and written to <root>/data/*.jsonl; later
runs read those files. Smoke runs (`smoke=True`) use a few made-up examples instead and need no
network.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
IM_END = "<|im_end|>"


def render_prompt(user: str) -> str:
    """One user turn in Qwen3's chat format with thinking off, up to where the reply starts."""
    return f"<|im_start|>user\n{user}{IM_END}\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def math_prompt(problem: str) -> str:
    return render_prompt(f"{problem}\n{MATH_INSTRUCTION}")


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K's reference number: what follows "####" in its answer field, without commas."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def normalize_text(text: str) -> str:
    """Lowercase, single spaces: the key for finding a test question inside training data."""
    return re.sub(r"\s+", " ", text).strip().lower()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)  # the file appears only when complete, so a crash never leaves half of it
    return path


def cached(path: Path, build) -> list[dict]:
    """The rows in `path`, or build them, write them there and return them."""
    if path.exists():
        return read_jsonl(path)
    return read_jsonl(write_jsonl(path, build()))


# --- benchmarks -------------------------------------------------------------------------------


def _subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """All rows if n is 0, else a fixed random sample of n, kept in the dataset's order."""
    if not n or n >= len(rows):
        return rows
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def benchmark(name: str, cfg: dict, root: Path) -> list[dict]:
    """The scored items of a benchmark, each with a "prompt" and what scoring needs.

    gsm8k: GSM8K's test split, with "gold" (the number). math500: MATH-500, with "gold" (its
    answer field). ifeval: IFEval, with the fields lm-eval's checkers read.
    """
    n = cfg["eval"][f"{name}_n"]
    seed = cfg["data"]["seed"]
    path = root / "data" / f"eval_{name}{'_smoke' if cfg['smoke'] else ''}.jsonl"
    build = {"gsm8k": _gsm8k_test, "math500": _math500, "ifeval": _ifeval}[name]
    if cfg["smoke"]:
        build = {"gsm8k": smoke_gsm8k, "math500": smoke_math500, "ifeval": smoke_ifeval}[name]
    return _subset(cached(path, lambda: build(cfg)), n, seed)


def _gsm8k_rows(cfg: dict, split: str) -> list[dict]:
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(d["gsm8k"], "main", split=split, revision=d["gsm8k_revision"])
    return [{"question": r["question"], "gold": gsm8k_gold(r["answer"])} for r in ds]


def _gsm8k_test(cfg: dict) -> list[dict]:
    return [{**r, "prompt": math_prompt(r["question"])} for r in _gsm8k_rows(cfg, "test")]


def _math500(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(d["math500"], split="test", revision=d["math500_revision"])
    return [
        {
            "id": r["unique_id"],
            "problem": r["problem"],
            "gold": r["answer"],
            "subject": r["subject"],
            "level": r["level"],
            "prompt": math_prompt(r["problem"]),
        }
        for r in ds
    ]


def _ifeval(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    d = cfg["data"]
    ds = load_dataset(d["ifeval"], split="train", revision=d["ifeval_revision"])
    keys = ("key", "prompt", "instruction_id_list", "kwargs")
    return [{"doc": {k: r[k] for k in keys}, "prompt": render_prompt(r["prompt"])} for r in ds]


def gsm8k_train(cfg: dict, root: Path) -> list[dict]:
    """GRPO's and distillation's prompts: GSM8K's train split, with "prompt" and "answer".

    The column is called "answer" because TRL passes each dataset column to the reward function
    under its own name (see answers.gsm8k_reward).
    """

    def build(cfg):
        if cfg["smoke"]:
            return [{"prompt": r["prompt"], "answer": r["gold"]} for r in smoke_gsm8k(cfg, 64)]
        return [
            {"prompt": math_prompt(r["question"]), "answer": r["gold"]}
            for r in _gsm8k_rows(cfg, "train")
        ]

    path = root / "data" / f"gsm8k_train{'_smoke' if cfg['smoke'] else ''}.jsonl"
    return cached(path, lambda: build(cfg))


# --- training data ----------------------------------------------------------------------------


def benchmark_questions(cfg: dict, root: Path) -> set[str]:
    """Every benchmark question, normalized, so training data that contains one can be dropped."""
    full = {**cfg, "eval": {**cfg["eval"], "gsm8k_n": 0, "math500_n": 0, "ifeval_n": 0}}
    keys = {normalize_text(r["question"]) for r in benchmark("gsm8k", full, root)}
    keys |= {normalize_text(r["problem"]) for r in benchmark("math500", full, root)}
    keys |= {normalize_text(r["doc"]["prompt"]) for r in benchmark("ifeval", full, root)}
    return keys


def _fits(tokenizer, max_length: int, prompt: str, *answers: str) -> bool:
    """True if the prompt plus its longest answer (and the end-of-turn token) fit max_length."""
    n_prompt = len(tokenizer(prompt)["input_ids"])
    return all(n_prompt + len(tokenizer(a)["input_ids"]) + 1 <= max_length for a in answers)


def sft_data(cfg: dict, root: Path, tokenizer) -> list[dict]:
    """The SFT mix: rows with "prompt", "completion" and "source", shuffled with the seed.

    Math rows are read from OpenMathInstruct-2 in its own order, keeping solutions that contain
    \\boxed{}, until there are `sft_gsm8k_style` rows from GSM8K-style problems and
    `sft_math_style` from MATH-style ones. Instruction-following rows are a seeded sample of the
    Tulu 3 chats, first user turn and first assistant reply. A row is dropped if it doesn't fit
    `max_length` tokens or if its question is one of the benchmark questions.
    """
    path = root / "data" / f"sft{'_smoke' if cfg['smoke'] else ''}.jsonl"
    if cfg["smoke"]:
        return cached(path, lambda: smoke_sft(cfg))
    return cached(path, lambda: _build_sft(cfg, root, tokenizer))


def _build_sft(cfg: dict, root: Path, tokenizer) -> list[dict]:
    from datasets import load_dataset

    d = cfg["data"]
    banned = benchmark_questions(cfg, root)
    want = {"gsm8k": d["sft_gsm8k_style"], "math": d["sft_math_style"]}
    bucket_of = {"gsm8k": "gsm8k", "augmented_gsm8k": "gsm8k"}
    bucket_of |= {"math": "math", "augmented_math": "math"}
    rows = {"gsm8k": [], "math": []}
    stream = load_dataset(
        d["sft_math"], split=d["sft_math_split"], revision=d["sft_math_revision"], streaming=True
    )
    for r in stream:
        if all(len(rows[b]) >= want[b] for b in want):
            break
        bucket = bucket_of.get(r["problem_source"])
        if bucket is None or len(rows[bucket]) >= want[bucket]:
            continue
        solution = r["generated_solution"]
        if "\\boxed{" not in solution or len(solution) > 4 * d["max_length"]:
            continue
        if normalize_text(r["problem"]) in banned:
            continue
        prompt = math_prompt(r["problem"])
        if not _fits(tokenizer, d["max_length"], prompt, solution):
            continue
        rows[bucket].append({"prompt": prompt, "completion": solution, "source": bucket})

    chats = load_dataset(d["sft_if"], split="train", revision=d["sft_if_revision"])
    chats = chats.shuffle(seed=d["seed"])
    instruct = []
    for r in chats:
        if len(instruct) >= d["sft_if_rows"]:
            break
        m = r["messages"]
        if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
            continue
        if normalize_text(m[0]["content"]) in banned:
            continue
        prompt = render_prompt(m[0]["content"])
        if not _fits(tokenizer, d["max_length"], prompt, m[1]["content"]):
            continue
        instruct.append({"prompt": prompt, "completion": m[1]["content"], "source": "if"})

    out = rows["gsm8k"] + rows["math"] + instruct
    random.Random(d["seed"]).shuffle(out)
    return out


def dpo_data(cfg: dict, root: Path, tokenizer) -> list[dict]:
    """Preference pairs with "prompt", "chosen" and "rejected" as plain text.

    A seeded sample of the Tulu 3 instruction-following pairs: the user turn rendered as a
    prompt, and the last assistant reply of each side. Pairs with identical replies, pairs that
    don't fit `max_length`, and pairs whose prompt is an IFEval prompt are dropped. TRL adds
    the end-of-turn token to each reply.
    """
    path = root / "data" / f"dpo{'_smoke' if cfg['smoke'] else ''}.jsonl"
    if cfg["smoke"]:
        return cached(path, lambda: smoke_dpo(cfg))
    return cached(path, lambda: _build_dpo(cfg, root, tokenizer))


def _build_dpo(cfg: dict, root: Path, tokenizer) -> list[dict]:
    from datasets import load_dataset

    d = cfg["data"]
    banned = benchmark_questions(cfg, root)
    pairs = load_dataset(d["pref"], split="train", revision=d["pref_revision"])
    pairs = pairs.shuffle(seed=d["seed"])
    out = []
    for r in pairs:
        if len(out) >= d["dpo_pairs"]:
            break
        chosen, rejected = r["chosen"], r["rejected"]
        if chosen[0]["role"] != "user" or chosen[-1]["role"] != "assistant":
            continue
        if rejected[-1]["role"] != "assistant":
            continue
        user, good, bad = chosen[0]["content"], chosen[-1]["content"], rejected[-1]["content"]
        if good.strip() == bad.strip() or normalize_text(user) in banned:
            continue
        prompt = render_prompt(user)
        if not _fits(tokenizer, d["max_length"], prompt, good, bad):
            continue
        out.append({"prompt": prompt, "chosen": good, "rejected": bad})
    return out


# --- made-up data for smoke runs --------------------------------------------------------------


def _arithmetic(rng: random.Random) -> tuple[str, str, str]:
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    question = f"What is {a} plus {b}?"
    return question, f"{a} plus {b} is {a + b}.\nThe answer is \\boxed{{{a + b}}}.", str(a + b)


def smoke_sft(cfg: dict) -> list[dict]:
    rng = random.Random(cfg["data"]["seed"])
    d = cfg["data"]
    rows = []
    for _ in range(d["sft_gsm8k_style"] + d["sft_math_style"]):
        q, solution, _ = _arithmetic(rng)
        rows.append({"prompt": math_prompt(q), "completion": solution, "source": "gsm8k"})
    for i in range(d["sft_if_rows"]):
        prompt = render_prompt(f"Say hello {i} in lowercase.")
        rows.append({"prompt": prompt, "completion": "hello", "source": "if"})
    return rows


def smoke_dpo(cfg: dict) -> list[dict]:
    return [
        {"prompt": render_prompt(f"Say hi {i} in lowercase."), "chosen": "hi", "rejected": "HI"}
        for i in range(cfg["data"]["dpo_pairs"])
    ]


def smoke_gsm8k(cfg: dict, n: int = 8) -> list[dict]:
    rng = random.Random(cfg["data"]["seed"] + 1)
    out = []
    for _ in range(n):
        q, _, gold = _arithmetic(rng)
        out.append({"question": q, "gold": gold, "prompt": math_prompt(q)})
    return out


def smoke_math500(cfg: dict) -> list[dict]:
    items = [("Simplify 2/4.", "\\frac{1}{2}"), ("What is 3 squared?", "9")] * 2
    return [
        {"id": str(i), "problem": p, "gold": g, "level": 1, "prompt": math_prompt(p)}
        for i, (p, g) in enumerate(items)
    ]


def smoke_ifeval(cfg: dict) -> list[dict]:
    docs = [
        {
            "key": i,
            "prompt": f"Write a word about the number {i}. Use lowercase letters only.",
            "instruction_id_list": ["change_case:english_lowercase"],
            "kwargs": [{}],
        }
        for i in range(4)
    ]
    return [{"doc": d, "prompt": render_prompt(d["prompt"])} for d in docs]
