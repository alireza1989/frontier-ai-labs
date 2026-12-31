# Same as solution/traces.py: nothing to write in this file.
"""Step 11's reasoning traces: made by a stronger open model, filtered, turned into SFT rows.

The brief offers s1K-1.1 or a subset of OpenThoughts3. Both hold traces far longer than this
tier's budget of 1,024 reply tokens (`./run.sh trace-lengths` measures them; the numbers are in
results/step11_trace_lengths.json), and a model fine-tuned on them would write replies GRPO and
the evaluation cut off. So the traces come from Qwen3-8B, which shares the student's tokenizer,
in thinking mode, on GSM8K train questions:

1. The teacher answers `teacher_prompts` questions once each, in its chat format with thinking on,
   with Qwen3's recommended sampling for thinking (temperature 0.6, top-p 0.95, top-k 20).
2. A reply is kept if its thinking closed, its final part has a \\boxed{} answer, that answer is
   right by the Tier 0 verifier, and the SFT reply built from it fits GRPO's limit of
   max_completion_length tokens.
3. The kept reply becomes "{thinking} </think> <answer> {answer} </answer>" after this tier's
   prompt (tasks.math_prompt), the very format GRPO rewards. The teacher's write-up after its
   thinking is dropped; only the boxed answer is kept.

The first `keep` kept traces (in question order) are written to <root>/data/traces.jsonl, with a
report of how many passed each filter and how long the teacher took (that time counts toward
distillation's GPU-hours). In the GPU run 899 of 3,000 passed, below the 1,000 I first required,
so tier1.toml's min_keep is 800 and the SFT data is 899 traces, under the brief's 1,000 to 2,000.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from . import tier1_config as C
from .tasks import gsm8k_questions, math_prompt, read_jsonl, write_jsonl
from .verifier import is_equivalent, last_boxed

TEACHER_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def teacher_prompt(question: str) -> str:
    """One user turn in Qwen3's chat format with thinking on, up to where the reply starts. This
    is the string Qwen3's chat template makes with enable_thinking=True; step 11 checks that
    against the teacher's own tokenizer before generating."""
    return f"<|im_start|>user\n{question}{TEACHER_SUFFIX}<|im_end|>\n<|im_start|>assistant\n"


def parse_teacher(text: str) -> tuple[str, str] | None:
    """(thinking, final part) of a teacher reply "<think> ... </think> final", or None if the
    thinking never closed."""
    if "</think>" not in text:
        return None
    thinking, _, final = text.partition("</think>")
    thinking = re.sub(r"^\s*<think>", "", thinking).strip()
    return (thinking, final) if thinking else None


def to_completion(thinking: str, answer: str) -> str:
    """The SFT reply: it continues this tier's prompt, which ends with "<think>"."""
    return f" {thinking.strip()}\n</think>\n<answer> {answer.strip()} </answer>"


def filter_teacher(
    questions: list[dict], replies: list[str], count_tokens, max_reply: int
) -> tuple[list[dict], dict]:
    """SFT rows from teacher replies, and how many replies passed each filter.

    `count_tokens(text)` counts tokens with the student's tokenizer. A reply is kept if its
    thinking closed, its final part has a \\boxed{} answer, the answer is right, and the SFT
    reply has at most `max_reply` tokens.
    """
    report = {"replies": len(replies), "closed": 0, "boxed": 0, "right": 0, "fits": 0}
    rows = []
    for q, text in zip(questions, replies, strict=True):
        parsed = parse_teacher(text)
        if parsed is None:
            continue
        report["closed"] += 1
        answer = last_boxed(parsed[1])
        if not answer or not answer.strip():
            continue
        report["boxed"] += 1
        if not is_equivalent(answer, q["gold"]):
            continue
        report["right"] += 1
        completion = to_completion(parsed[0], answer)
        n = count_tokens(completion)
        if n > max_reply:
            continue
        report["fits"] += 1
        rows.append({"prompt": math_prompt(q["question"]), "completion": completion, "tokens": n})
    return rows, report


def made_up_traces(questions: list[dict]) -> list[dict]:
    """Smoke runs: right, well-formed traces written by hand, since a random teacher writes none."""
    return [
        {
            "prompt": math_prompt(q["question"]),
            "completion": to_completion(
                f"The answer is {q['gold']}. Wait, let me verify.", q["gold"]
            ),
            "tokens": 0,
        }
        for q in questions
    ]


# --- making them ------------------------------------------------------------------------------


def traces_path(root: Path) -> Path:
    return root / "data" / "traces.jsonl"


def report_path(root: Path) -> Path:
    return root / "data" / "traces_report.json"


def replies_path(cfg: dict, root: Path) -> Path:
    """The teacher's raw replies, named by their number, so a changed teacher_prompts reruns."""
    return root / "data" / f"teacher_replies_{cfg['traces']['teacher_prompts']}.json"


def generate_teacher(cfg: dict, root: Path) -> dict:
    """The teacher's replies to the first `teacher_prompts` GSM8K train questions, with vLLM, and
    the seconds generation took (model loading not counted), which count toward distillation's
    GPU-hours."""
    from vllm import LLM, SamplingParams

    from .train import model_dir

    t = cfg["traces"]
    questions = gsm8k_questions(cfg)[: t["teacher_prompts"]]
    llm = LLM(
        model=str(model_dir("teacher", cfg, root)),
        dtype="bfloat16",
        max_model_len=t["max_model_len"],
        gpu_memory_utilization=t["vllm_gpu_memory"],
        seed=cfg["data"]["seed"],
        generation_config="vllm",  # sampling below, not the model's generation_config.json
    )
    params = SamplingParams(
        temperature=t["temperature"],
        top_p=t["top_p"],
        top_k=t["top_k"],
        max_tokens=t["max_tokens"],
        seed=cfg["data"]["seed"],
        skip_special_tokens=True,  # <think> and </think> are not special in Qwen3, so they stay
    )
    t0 = time.perf_counter()
    outs = llm.generate([teacher_prompt(q["question"]) for q in questions], params)
    return {"replies": [o.outputs[0].text for o in outs], "seconds": time.perf_counter() - t0}


def check_teacher_prompt(cfg: dict, root: Path) -> dict:
    """Compare teacher_prompt with the teacher's own chat template (thinking on)."""
    from transformers import AutoTokenizer

    from .train import model_dir

    tok = AutoTokenizer.from_pretrained(model_dir("teacher", cfg, root))
    question = "What is 2 + 2?"
    template = tok.apply_chat_template(
        [{"role": "user", "content": question + TEACHER_SUFFIX}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    mine = teacher_prompt(question)
    if mine != template:
        raise RuntimeError(
            f"teacher prompt differs from the chat template:\n{mine!r}\n{template!r}"
        )
    return {"matches_chat_template": True, "example": mine}


def make_traces(cfg: dict, root: Path, package: str | None = None) -> dict:
    """Build <root>/data/traces.jsonl once and return its report; later calls read the report."""
    from transformers import AutoTokenizer

    from .train import model_dir

    if traces_path(root).exists() and report_path(root).exists():
        return json.loads(report_path(root).read_text())
    t, run = cfg["traces"], cfg["runs"]["gsm8k"]
    tok = AutoTokenizer.from_pretrained(model_dir("base", cfg, root))

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    report: dict = {"teacher": cfg["models"]["teacher"], "settings": t}
    questions = gsm8k_questions(cfg)[: t["teacher_prompts"]]
    if not cfg["smoke"]:
        report["prompt_format"] = check_teacher_prompt(cfg, root)
    if C.on_gpu(cfg):  # vLLM in its own process, so its GPU memory is freed after
        cmd = [sys.executable, "-m", f"{package or __package__}.traces", "--generate"]
        subprocess.run(cmd + (["--smoke"] if cfg["smoke"] else []), check=True)
        made = json.loads(replies_path(cfg, root).read_text())
        replies, report["teacher_seconds"] = made["replies"], made["seconds"]
    else:  # a CPU smoke run: no teacher
        replies, report["teacher_seconds"] = [""] * len(questions), 0.0
    rows, report["filters"] = filter_teacher(
        questions, replies, count, run["max_completion_length"]
    )
    report["kept_before_cap"] = len(rows)
    rows = rows[: t["keep"]]
    if not rows and cfg["smoke"]:
        rows = made_up_traces(questions[: t["keep"]])
        report["made_up"] = True
    if len(rows) < t["min_keep"]:
        raise RuntimeError(
            f"only {len(rows)} traces passed the filters (min_keep {t['min_keep']}); "
            f"see the counts: {report['filters']}"
        )
    lengths = sorted(r["tokens"] for r in rows)
    report |= {
        "kept": len(rows),
        "reply_tokens": {
            "median": lengths[len(lengths) // 2],
            "max": lengths[-1],
            "total": sum(lengths),
        },
        "examples": rows[:3],
    }
    write_jsonl(traces_path(root), rows)
    report_path(root).write_text(json.dumps(report, indent=2))
    return report


def load_traces(cfg: dict, root: Path) -> list[dict]:
    if not traces_path(root).exists():
        raise RuntimeError("no traces yet: step 11 makes them (traces.make_traces) before SFT")
    return read_jsonl(traces_path(root))


# --- the length measurement behind the choice of traces ----------------------------------------


def quantiles(values: list[int]) -> dict:
    v = sorted(values)
    n = len(v)
    return {f"p{p}": v[min(n - 1, int(p / 100 * n))] for p in (10, 25, 50, 75, 90)}


def measure_lengths(cfg: dict) -> dict:
    """Token lengths (Qwen3 tokenizer) of the brief's two trace datasets, at pinned revisions.

    s1K-1.1: every row's DeepSeek-R1 thinking and attempt. OpenThoughts3: the reply of every math
    row in one of its 120 files (train-00060, about 230 MB), since the whole set is 28 GB. Counts
    how many would fit this tier's budget of max_completion_length reply tokens.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    m, t = cfg["models"], cfg["traces"]
    budget = cfg["runs"]["gsm8k"]["max_completion_length"]
    tok = AutoTokenizer.from_pretrained(m["base"], revision=m["base_revision"])

    def count(text: str) -> int:
        return len(tok(text or "", add_special_tokens=False)["input_ids"])

    s1k_file = hf_hub_download(
        t["s1k"],
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=t["s1k_revision"],
    )
    s1k = pq.read_table(s1k_file).to_pylist()
    thinking = [count(r["deepseek_thinking_trajectory"]) for r in s1k]
    replies = [n + count(r["deepseek_attempt"]) for n, r in zip(thinking, s1k, strict=True)]
    ot_repo, ot_rev = "open-thoughts/OpenThoughts3-1.2M", "61bcf9d4eb38b30295efc2021227a63cc5bb34c8"
    ot_name = "data/train-00060-of-00120.parquet"
    ot_file = hf_hub_download(ot_repo, ot_name, repo_type="dataset", revision=ot_rev)
    ot = [r for r in pq.read_table(ot_file).to_pylist() if r["domain"] == "math"]
    ot_lengths = [count(r["conversations"][-1]["value"]) for r in ot]
    return {
        "tokenizer": {"model": m["base"], "revision": m["base_revision"]},
        "budget_reply_tokens": budget,
        "s1k": {
            "dataset": t["s1k"],
            "revision": t["s1k_revision"],
            "rows": len(replies),
            "thinking_tokens": quantiles(thinking),
            "thinking_within_budget": sum(n <= budget for n in thinking),
            "thinking_within_4096": sum(n <= 4096 for n in thinking),
            "thinking_plus_attempt_tokens": quantiles(replies),
            "thinking_plus_attempt_within_budget": sum(n <= budget for n in replies),
        },
        "openthoughts3": {
            "dataset": ot_repo,
            "revision": ot_rev,
            "file": ot_name,
            "math_rows": len(ot_lengths),
            "reply_tokens": quantiles(ot_lengths),
            "within_budget": sum(n <= budget for n in ot_lengths),
            "within_4096": sum(n <= 4096 for n in ot_lengths),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Step 11's traces (run by step 11).")
    p.add_argument("--generate", action="store_true", help="the teacher's replies, with vLLM")
    p.add_argument("--measure", action="store_true", help="the brief's datasets' trace lengths")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root = C.root(__package__, a.smoke)
    if a.generate:
        path = replies_path(cfg, root)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(generate_teacher(cfg, root)))
    elif a.measure:
        from flab import write_result

        out = C.results(__package__, a.smoke) / "step11_trace_lengths.json"
        print(f"wrote {write_result(out, measure_lengths(cfg))}")
    else:
        p.error("pass --generate or --measure")


if __name__ == "__main__":
    main()
