# Same as solution/evaluate.py: nothing to write in this file.
"""Scoring a model on Tier 0's 200 problems, the same way for every model of Tier 1.

Two kinds of run, with the settings of tier1.toml [eval]:
- "greedy": one reply per problem at temperature 0. Accuracy and tokens per answer for the
  results table (steps 11 and 12).
- "samples": `samples` replies per problem (64) at temperature 0.6, top-p 0.95, for step 10's
  pass@k and for self-consistency over the base model's samples.

Every reply uses this tier's prompt (tasks.math_prompt), stops at "</answer>" or the
end-of-text token or after max_tokens, and is scored with tasks.correct (the last <answer> block,
checked by the Tier 0 verifier). A run's record is saved in <root>/evals/<label>/<kind>.json with
the settings it used; a rerun with the same settings reuses it, so nothing is generated twice.

On a GPU, replies come from vLLM's offline engine (one engine per process, so callers run each
model in its own process: `run_eval`); in smoke runs on a CPU, from transformers' `generate`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from . import tier1_config as C
from .tasks import STOP, correct, eval_problems, extract_tagged

KINDS = ("greedy", "samples")
EXTRACTION = "last <answer></answer> (its \\boxed{} if any), Tier 0 verifier (tasks.correct)"


def settings(cfg: dict, kind: str, prompts: list[str]) -> dict:
    """Everything that decides a run's scores besides the model."""
    e = cfg["eval"]
    greedy = kind == "greedy"
    return {
        "kind": kind,
        "problems": len(prompts),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "n": 1 if greedy else e["samples"],
        "temperature": 0.0 if greedy else e["sample_temperature"],
        "top_p": 1.0 if greedy else e["sample_top_p"],
        "max_tokens": e["max_tokens"],
        "stop": [STOP],  # and the model's end-of-text token, where vLLM stops by default
        "seed": cfg["data"]["seed"],
        "extraction": EXTRACTION,
    }


# --- generation -------------------------------------------------------------------------------


class VLLMGenerator:
    """Replies from vLLM's offline engine, in bf16. Sampling settings are passed explicitly and
    the model's generation_config.json is ignored (`generation_config="vllm"`)."""

    def __init__(self, model: Path, cfg: dict):
        from vllm import LLM

        t = time.perf_counter()
        self.llm = LLM(
            model=str(model),
            dtype="bfloat16",
            max_model_len=cfg["eval"]["max_model_len"],
            gpu_memory_utilization=cfg["eval"]["vllm_gpu_memory"],
            seed=cfg["data"]["seed"],
            generation_config="vllm",
        )
        self.load_seconds = time.perf_counter() - t

    def __call__(self, prompts: list[str], s: dict) -> list[list[tuple[str, int, str]]]:
        from vllm import SamplingParams

        params = SamplingParams(
            n=s["n"],
            temperature=s["temperature"],
            top_p=s["top_p"],
            top_k=0,
            max_tokens=s["max_tokens"],
            stop=[STOP],
            include_stop_str_in_output=True,
            seed=s["seed"],
        )
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [[(o.text, len(o.token_ids), o.finish_reason) for o in out.outputs] for out in outs]


class HFGenerator:
    """Replies from transformers' `generate`, for smoke runs on a CPU (no stop string)."""

    def __init__(self, model: Path, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        self.load_seconds = time.perf_counter() - t

    def __call__(self, prompts: list[str], s: dict) -> list[list[tuple[str, int, str]]]:
        import torch

        torch.manual_seed(s["seed"])
        sample = s["temperature"] > 0
        eos = self.tok.eos_token_id
        out = []
        for p in prompts:
            enc = self.tok([p] * s["n"], return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=s["max_tokens"],
                    do_sample=sample,
                    temperature=s["temperature"] if sample else None,
                    top_p=s["top_p"] if sample else None,
                    top_k=0 if sample else None,
                    eos_token_id=eos,
                    pad_token_id=eos,
                )
            replies = []
            for row in gen[:, enc["input_ids"].shape[1] :].tolist():
                ids = row[: row.index(eos)] if eos in row else row
                finish = "stop" if eos in row else "length"
                replies.append((self.tok.decode(ids, skip_special_tokens=True), len(ids), finish))
            out.append(replies)
        return out


def make_generator(model: Path, cfg: dict):
    return VLLMGenerator(model, cfg) if C.on_gpu(cfg) else HFGenerator(model, cfg)


# --- scoring ----------------------------------------------------------------------------------


def score(problems: list[dict], replies: list[list[tuple[str, int, str]]]) -> tuple[dict, list]:
    """A run's summary and per-problem records. Accuracy is the share of right replies over all
    problems and samples (for samples, the pass@1 estimate); tokens are generated tokens."""
    items, right, tokens, parsed, stopped, total = [], 0, 0, 0, 0, 0
    for p, reps in zip(problems, replies, strict=True):
        flags = [correct("math", text, p["gold"]) for text, _, _ in reps]
        answers = [extract_tagged(text) for text, _, _ in reps]
        items.append(
            {
                "id": p["id"],
                "source": p["source"],
                "gold": p["gold"],
                "correct": flags,
                "answers": answers,
                "tokens": [n for _, n, _ in reps],
                "finish": [f for _, _, f in reps],
                "replies": [text for text, _, _ in reps],
            }
        )
        right += sum(flags)
        tokens += sum(n for _, n, _ in reps)
        parsed += sum(a is not None for a in answers)
        stopped += sum(f == "stop" for _, _, f in reps)
        total += len(reps)
    by_source = {}
    for src in sorted({it["source"] for it in items}):
        its = [it for it in items if it["source"] == src]
        by_source[src] = sum(sum(it["correct"]) for it in its) / sum(
            len(it["correct"]) for it in its
        )
    summary = {
        "accuracy": right / total,
        "accuracy_by_source": by_source,
        "mean_tokens": tokens / total,
        "parse_rate": parsed / total,
        "stopped_rate": stopped / total,
        "problems": len(problems),
        "replies": total,
    }
    return summary, items


def eval_path(root: Path, label: str, kind: str) -> Path:
    return root / "evals" / label / f"{kind}.json"


def evaluate(label: str, model: Path, cfg: dict, root: Path, kind: str) -> dict:
    """Score one model, reusing a saved run made with the same settings. `label` names the model
    in <root>/evals/ ("base", "gsm8k", "gsm8k-step-00100")."""
    from .train import shown

    problems = eval_problems(cfg)
    want = settings(cfg, kind, [p["prompt"] for p in problems])
    path = eval_path(root, label, kind)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] == want:
            return saved
    gen = make_generator(model, cfg)
    t = time.perf_counter()
    replies = gen([p["prompt"] for p in problems], want)
    seconds = time.perf_counter() - t
    summary, items = score(problems, replies)
    record = {
        "label": label,
        "model": shown(model),
        "settings": want,
        "summary": summary,
        "seconds": seconds,
        "load_seconds": gen.load_seconds,
        "items": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    print(f"  {label} {kind}: accuracy {summary['accuracy']:.3f}", flush=True)
    return record


def run_eval(label: str, model: Path, cfg: dict, root: Path, kind: str, package: str) -> dict:
    """`evaluate`, in a separate process with vLLM (its GPU memory is only reliably freed when its
    process ends), in this process otherwise."""
    if C.on_gpu(cfg):
        path = eval_path(root, label, kind)
        problems = eval_problems(cfg)
        want = settings(cfg, kind, [p["prompt"] for p in problems])
        if not (path.exists() and json.loads(path.read_text())["settings"] == want):
            cmd = [sys.executable, "-m", f"{package}.evaluate", "--label", label]
            cmd += ["--model", str(model), "--kind", kind] + (["--smoke"] if cfg["smoke"] else [])
            subprocess.run(cmd, check=True)
    return evaluate(label, model, cfg, root, kind)


def model_for(label: str, cfg: dict, root: Path) -> Path:
    """The model folder behind an evaluation label: "base", a finished stage, or
    "<stage>-step-NNNNN" (a snapshot, merged into a full model the first time)."""
    from .train import final_dir, merge_snapshot, model_dir, snapshots, stage_dir

    if "-step-" not in label:
        return model_dir(label, cfg, root)
    stage, step = label.split("-step-")
    snap = [s for s in snapshots(root, stage) if s["step"] == int(step)]
    if not snap:
        raise RuntimeError(f"{stage} has no snapshot at step {int(step)}")
    start = cfg["runs"][stage]["start"]
    base = model_dir(start, cfg, root) if start == "base" else final_dir(root, start)
    return merge_snapshot(base, Path(snap[0]["path"]), stage_dir(root, stage) / f"merged-{step}")


def main() -> None:
    """The worker `run_eval` starts: score one model and save the run."""
    p = argparse.ArgumentParser(description="Score one model on the 200 problems.")
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    evaluate(a.label, Path(a.model), cfg, C.root(__package__, a.smoke), a.kind)


if __name__ == "__main__":
    main()
