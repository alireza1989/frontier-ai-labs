# Starter version of solution/scoreboard.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 5's scoreboard: every stage on GSM8K, MATH-500 and IFEval, scored the same way.

For each model and benchmark, `evaluate` generates one greedy reply per prompt and scores it:

- GSM8K (test split): the reply's last \\boxed{} holds the reference number (answers.py).
- MATH-500: the reply's last \\boxed{} equals the reference answer, by math-verify (answers.py).
- IFEval: IFEval's own checkers, as lm-eval 0.4.13 ships them
  (lm_eval/tasks/ifeval/utils.py, `process_results`), on the whole reply. The headline is
  prompt-level strict accuracy: the share of prompts whose every instruction is followed.

Why not `lm_eval --tasks gsm8k,ifeval`: lm-eval's gsm8k task builds its own prompts (few-shot,
"Question: ... Answer:") and reads the number after "####", which is not the format the stages
are trained on, and the course's check asks for the same prompts, decoding and extraction after
every stage. So every benchmark here uses the one prompt format of tier1_data.py, the same greedy
decoding (temperature 0, stop at <|im_end|> or <|endoftext|>, at most `max_tokens` tokens) and
the same extraction. IFEval is scored with lm-eval's code, so its numbers mean what lm-eval's do,
but the replies come from this prompt format, not from lm-eval's.

Each result is saved in <root>/evals/<label>/<benchmark>.json with the settings it used; a rerun
with the same settings reuses it, so nothing is generated twice. `check_same_settings` refuses to
put two stages in one table if their settings differ.

On a GPU, replies come from vLLM (one engine per process, so callers run each model in its own
process: `run_eval`); in smoke runs, from transformers' `generate` on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from . import config as C
from .answers import extract_boxed, gsm8k_correct, math_correct
from .tier1_data import benchmark

BENCHMARKS = ("gsm8k", "math500", "ifeval")
ROWS = ("base", "sft", "dpo", "grpo", "grpo_lora", "distill")
STOP = ["<|im_end|>", "<|endoftext|>"]
EXTRACTION = {
    "gsm8k": "last \\boxed{}, exact number match (answers.gsm8k_correct)",
    "math500": "last \\boxed{}, math-verify 0.9.0 (answers.math_correct)",
    "ifeval": "the whole reply, lm-eval 0.4.13 IFEval checkers",
}


def available(name: str) -> bool:
    """True if the package that scores `name` is installed (the main environment has no lm-eval)."""
    module = {"gsm8k": "json", "math500": "math_verify", "ifeval": "lm_eval"}[name]
    try:
        __import__(module)
    except ImportError:
        return False
    return True


def settings(cfg: dict, name: str, prompts: list[str]) -> dict:
    """Everything that decides a benchmark's score besides the model."""
    return {
        "benchmark": name,
        "n": len(prompts),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "temperature": 0.0,
        "max_tokens": cfg["eval"]["max_tokens"],
        "stop": STOP,
        "extraction": EXTRACTION[name],
    }


# --- generation -------------------------------------------------------------------------------


class VLLMGenerator:
    """Replies from vLLM's offline engine, in bf16. Sampling settings are passed explicitly and
    the model's generation_config.json is ignored (`generation_config="vllm"`), so a model's
    own defaults (Qwen3-8B's say temperature 0.6, top_k 20) never slip in."""

    def __init__(self, ref: tuple[str, str | None], cfg: dict):
        from vllm import LLM

        t = time.perf_counter()
        path, revision = ref
        self.llm = LLM(
            model=path,
            revision=revision,
            tokenizer_revision=revision,
            dtype="bfloat16",
            max_model_len=cfg["eval"]["max_model_len"],
            gpu_memory_utilization=cfg["eval"]["vllm_gpu_memory"],
            seed=cfg["data"]["seed"],
            generation_config="vllm",
        )
        tok = self.llm.get_tokenizer()
        self.stop_ids = [tok.convert_tokens_to_ids(t) for t in STOP]
        self.load_seconds = time.perf_counter() - t

    def __call__(self, prompts, max_tokens, temperature, seed) -> list[tuple[str, str]]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            stop_token_ids=self.stop_ids,
            seed=seed,
            skip_special_tokens=True,
        )
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason) for o in outs]


class HFGenerator:
    """Replies from transformers' `generate`, for smoke runs on a CPU."""

    def __init__(self, ref: tuple[str, str | None], cfg: dict):
        import torch

        from .train import load_model, load_tokenizer

        t = time.perf_counter()
        self.model = load_model(ref, torch.float32).eval()
        self.tok = load_tokenizer(ref, padding_side="left")
        self.stop_ids = [self.tok.convert_tokens_to_ids(t) for t in STOP]
        self.load_seconds = time.perf_counter() - t

    def __call__(self, prompts, max_tokens, temperature, seed, batch: int = 8):
        import torch

        torch.manual_seed(seed)
        out = []
        for i in range(0, len(prompts), batch):
            enc = self.tok(
                prompts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False
            )
            sample = temperature > 0
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=sample,
                    temperature=temperature if sample else None,
                    top_p=1.0 if sample else None,
                    top_k=0 if sample else None,
                    eos_token_id=self.stop_ids,
                    pad_token_id=self.tok.pad_token_id,
                )
            for row in gen[:, enc["input_ids"].shape[1] :].tolist():
                ends = [j for j, t in enumerate(row) if t in self.stop_ids]
                ids = row[: ends[0]] if ends else row
                out.append(
                    (self.tok.decode(ids, skip_special_tokens=True), "stop" if ends else "length")
                )
        return out


def make_generator(ref: tuple[str, str | None], cfg: dict):
    return VLLMGenerator(ref, cfg) if C.on_gpu(cfg) else HFGenerator(ref, cfg)


# --- scoring ----------------------------------------------------------------------------------


def score(name: str, items: list[dict], replies: list[tuple[str, str]]) -> tuple[dict, list]:
    """A benchmark's summary and per-item records for (reply, finish reason) pairs."""
    texts = [r for r, _ in replies]
    finish = [f for _, f in replies]
    n = len(items)
    stopped = sum(f == "stop" for f in finish) / n
    if name in ("gsm8k", "math500"):
        check = gsm8k_correct if name == "gsm8k" else math_correct
        correct = [check(t, it["gold"]) for t, it in zip(texts, items, strict=True)]
        summary = {
            "accuracy": sum(correct) / n,
            "correct": sum(correct),
            "n": n,
            "parse_rate": sum(extract_boxed(t) is not None for t in texts) / n,
            "stopped_rate": stopped,
        }
        per_item = [
            {"gold": it["gold"], "answer": extract_boxed(t), "correct": c, "finish": f, "reply": t}
            for it, t, c, f in zip(items, texts, correct, finish, strict=True)
        ]
        return summary, per_item
    if name == "ifeval":
        from lm_eval.tasks.ifeval.utils import process_results

        res = [process_results(it["doc"], [t]) for it, t in zip(items, texts, strict=True)]
        inst_strict = [x for r in res for x in r["inst_level_strict_acc"]]
        inst_loose = [x for r in res for x in r["inst_level_loose_acc"]]
        summary = {
            "prompt_strict": sum(r["prompt_level_strict_acc"] for r in res) / n,
            "inst_strict": sum(inst_strict) / len(inst_strict),
            "prompt_loose": sum(r["prompt_level_loose_acc"] for r in res) / n,
            "inst_loose": sum(inst_loose) / len(inst_loose),
            "n": n,
            "stopped_rate": stopped,
        }
        per_item = [
            {
                "key": it["doc"]["key"],
                "strict": r["prompt_level_strict_acc"],
                "finish": f,
                "reply": t,
            }
            for it, r, t, f in zip(items, res, texts, finish, strict=True)
        ]
        return summary, per_item
    raise ValueError(f"unknown benchmark {name!r}")


def headline(name: str, summary: dict) -> float:
    """The one number a benchmark shows on the scoreboard."""
    return summary["prompt_strict"] if name == "ifeval" else summary["accuracy"]


def eval_path(root: Path, label: str, name: str) -> Path:
    return root / "evals" / label / f"{name}.json"


def evaluate(label: str, ref, cfg: dict, root: Path, benchmarks=BENCHMARKS) -> dict:
    """Score one model on `benchmarks`, reusing saved results made with the same settings.

    `label` names the model in <root>/evals/ ("sft", or "curves/grpo/step-00025"); `ref` is its
    (path or Hub id, revision). The model is loaded only if something is left to score.
    """
    gen, out = None, {}
    seed = cfg["data"]["seed"]
    for name in benchmarks:
        items = benchmark(name, cfg, root)
        prompts = [it["prompt"] for it in items]
        want = settings(cfg, name, prompts)
        path = eval_path(root, label, name)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["settings"] == want:
                out[name] = saved
                continue
        if gen is None:
            gen = make_generator(ref, cfg)
        t = time.perf_counter()
        replies = gen(prompts, want["max_tokens"], 0.0, seed)
        summary, per_item = score(name, items, replies)
        record = {
            "label": label,
            "model": {"path": ref[0], "revision": ref[1]},
            "settings": want,
            "summary": summary,
            "seconds": time.perf_counter() - t,
            "load_seconds": gen.load_seconds,
            "items": per_item,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1))
        tmp.replace(path)
        out[name] = record
        print(f"  {label} {name}: {headline(name, summary):.3f} ({len(items)} items)", flush=True)
    return out


def run_eval(label: str, ref, cfg: dict, root: Path, package: str, benchmarks=BENCHMARKS) -> dict:
    """`evaluate`, in a separate process with vLLM (its GPU memory is only reliably freed when
    its process ends), in this process otherwise."""
    if C.on_gpu(cfg):
        cmd = [sys.executable, "-m", f"{package}.scoreboard", "--label", label, "--model", ref[0]]
        cmd += ["--benchmarks", *benchmarks] + (["--revision", ref[1]] if ref[1] else [])
        cmd += ["--smoke"] if cfg["smoke"] else []
        subprocess.run(cmd, check=True)
    return evaluate(label, ref, cfg, root, benchmarks)


def benchmarks_for(cfg: dict) -> tuple[str, ...]:
    """Every benchmark on a GPU run; on a smoke run, those whose scoring package is installed."""
    if not cfg["smoke"]:
        return BENCHMARKS
    return tuple(b for b in BENCHMARKS if available(b))


# --- the table --------------------------------------------------------------------------------


def model_ref(row: str, cfg: dict, root: Path):
    """(path or Hub id, revision) of a scoreboard row, or None if that stage hasn't finished."""
    from .train import finished, start_model

    if row == "base":
        return start_model("sft", cfg, root)
    if finished(root, row) is None:
        return None
    return str(C.final_dir(root, row)), None


def check_same_settings(evals: dict[str, dict[str, dict]]) -> None:
    """Raise ValueError if two rows scored a benchmark with different settings.

    `evals` maps a row to {benchmark: saved record}. Prompts (by hash), decoding and extraction
    must be identical across rows, so a difference between rows comes from the models alone.
    """
    for name in BENCHMARKS:
        seen = {
            row: json.dumps(e[name]["settings"], sort_keys=True)
            for row, e in evals.items()
            if name in e
        }
        if len(set(seen.values())) > 1:
            raise ValueError(f"{name} was scored with different settings by {sorted(seen)}")


def stage_hours(root: Path, row: str) -> float:
    """GPU-hours of training a row's own stage (0 for the base model)."""
    from .train import finished

    return 0.0 if row == "base" else finished(root, row)["gpu_hours"]


def cumulative_hours(root: Path, row: str) -> float:
    """GPU-hours of every stage from the base model to this row, along tier1.toml's chain."""
    if row == "base":
        return 0.0
    return stage_hours(root, row) + cumulative_hours(root, C.START[row])


def table(cfg: dict, root: Path, rows=ROWS) -> list[dict]:
    """One line per row that has every benchmark scored: scores and GPU-hours."""
    evals = {}
    for row in rows:
        saved = {}
        for name in benchmarks_for(cfg):
            path = eval_path(root, row, name)
            if path.exists():
                saved[name] = json.loads(path.read_text())
        if saved:
            evals[row] = saved
    check_same_settings(evals)
    lines = []
    for row, saved in evals.items():
        line = {"stage": row, "starts_from": None if row == "base" else C.START[row]}
        for name in benchmarks_for(cfg):
            line[name] = headline(name, saved[name]["summary"]) if name in saved else None
        line["train_gpu_hours"] = stage_hours(root, row)
        line["cumulative_gpu_hours"] = cumulative_hours(root, row)
        # generation and scoring; loading the model into vLLM is not counted, as in training
        line["eval_gpu_hours"] = sum(r["seconds"] for r in saved.values()) / 3600
        lines.append(line)
    return lines


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval (95% for z = 1.96) for k successes out of n.

    The README gives each score on the scoreboard with this interval, computed from the counts
    in step5_scoreboard.json (GSM8K's and MATH-500's "correct", IFEval's prompt_strict times n).
    It treats the n items as a sample from a larger pool of similar questions; it says nothing
    about the spread between training runs with different seeds.
    """
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def hours_to_reach(curve: list[tuple[float, float]], target: float) -> float | None:
    """The GPU-hours at the first point of `curve` whose score is at least `target`.

    `curve` is a list of (gpu_hours, score) points in training order, starting with the model
    the run started from at 0 hours. Returns None if no point reaches the target. This is how
    step 6 states the compute each method needs for the same GSM8K score.
    """
    raise NotImplementedError("TODO: write hours_to_reach, see its docstring")


def main() -> None:
    """The worker `run_eval` starts: score one model and save the results."""
    p = argparse.ArgumentParser(description="Score one model (run by step 5, 6 and 7).")
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    evaluate(a.label, (a.model, a.revision), cfg, C.root(__package__, a.smoke), a.benchmarks)


if __name__ == "__main__":
    main()
