# Same as solution/tier2.py: nothing to write in this file.
"""Tier 2's shared pieces: settings, data, prompts, generation, scoring and GRPO training.

Steps 13 to 15 all use Qwen3-0.6B, the model of Tier 0's chart, with Tier 0's prompt (the Qwen3
chat template with thinking off, data.INSTRUCTION before the question) and Tier 0's verifier
(verifier.is_correct). The GRPO runs reuse Tier 1's trainer pieces (train.py: the clock, LoRA,
checkpoints, export) with Tier 2's settings (tier2.toml).

On a GPU, replies come from vLLM's offline engine, one engine per process, so each stage that
generates runs in its own child process (the GPU memory of an engine is only reliably freed when
its process ends). In smoke runs on a CPU, transformers' `generate` stands in for vLLM.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from . import tier1_config as C1
from .data import INSTRUCTION
from .tasks import SMOKE_QUESTIONS, gsm8k_gold
from .verifier import extract_answer, is_correct, last_boxed

LAB = Path(__file__).resolve().parents[1]
CONFIG = LAB / "tier2.toml"
TIER0_SAMPLES = LAB / "results" / "step3_samples.json"


# --- settings ---------------------------------------------------------------------------------


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load(smoke: bool = False, path: Path = CONFIG) -> dict:
    """tier2.toml as a dict, with [smoke] applied if `smoke`, checked."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    cfg = {k: v for k, v in raw.items() if k != "smoke"}
    if smoke:
        cfg = _merge(cfg, raw.get("smoke", {}))
    cfg["smoke"] = smoke
    check(cfg)
    return cfg


def merge_run(cfg: dict) -> dict:
    """Step 14's merge-step GRPO run: [grpo] with [step14]'s prompt and reply lengths."""
    s = cfg["step14"]
    return {
        **cfg["grpo"],
        **{k: s[k] for k in ("max_prompt_length", "max_completion_length", "micro_batch")},
    }


def check(cfg: dict) -> None:
    """Raise ValueError if a setting breaks a rule the comparisons depend on.

    - Step 13 has a control run (alpha 0), so the penalty's effect can be told from GRPO's own.
    - Rollouts split evenly into optimizer steps and micro-batches (as in Tier 1).
    - Step 15's beam keeps a whole number of beams: every width is a multiple of `expand`.
    """
    if 0.0 not in cfg["step13"]["alphas"]:
        raise ValueError("step13.alphas needs 0.0, the control run with correctness only")
    for name, run in (("grpo", cfg["grpo"]), ("step14", merge_run(cfg))):
        completions = run["prompts_per_rollout"] * run["generations"]
        if completions % run["updates_per_rollout"]:
            raise ValueError(f"{name}: a rollout must split into updates_per_rollout steps")
        if (completions // run["updates_per_rollout"]) % run["micro_batch"]:
            raise ValueError(f"{name}: an optimizer step must split into micro-batches")
        if run["save_steps"] % run["updates_per_rollout"]:
            raise ValueError(f"{name}: save_steps must be a multiple of updates_per_rollout")
    s = cfg["step15"]
    for n in s["beam_widths"]:
        if n % s["expand"]:
            raise ValueError(f"step15: beam width {n} is not a multiple of expand ({s['expand']})")


def on_gpu(cfg: dict) -> bool:
    return C1.on_gpu(cfg)


def root(package: str | None, smoke: bool) -> Path:
    """Where Tier 2 keeps data, models and evaluations (outputs/ is not committed)."""
    return Path("outputs") / (package or "script") / ("tier2-smoke" if smoke else "tier2")


def results(package: str | None, smoke: bool) -> Path:
    return C1.results(package, smoke)


def save_json(path: Path, obj) -> Path:
    """Write `obj` so the file appears only when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)
    return path


def read_json(path: Path):
    return json.loads(path.read_text())


# --- the model and its prompt -----------------------------------------------------------------

TINY_CHAT = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def tiny_policy(base: Path) -> Path:
    """A tiny random Qwen3 model with a chat template, standing in for Qwen3-0.6B in smoke runs."""
    from . import tiny

    out = base / "tiny" / "policy"
    if (out / "flab_chat").exists():
        return out
    tiny.make(out, seed=0)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(out)
    tok.chat_template = TINY_CHAT
    tok.save_pretrained(out)
    (out / "flab_chat").write_text("chat template added\n")
    return out


def policy_dir(cfg: dict, base: Path) -> Path:
    """Qwen3-0.6B at Tier 0's pinned commit (or the tiny stand-in for smoke runs)."""
    if cfg["smoke"]:
        return tiny_policy(base)
    from .train import hub_model

    m = cfg["models"]
    return hub_model(m["policy"], m["policy_revision"])


def chat_prompt(tok, user: str) -> str:
    """Tier 0's prompt as text: the chat template with thinking off (modelio.chat_ids)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def tokenizer(model: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model)


# --- data ---------------------------------------------------------------------------------------


def eval_problems(cfg: dict) -> list[dict]:
    """Tier 0's 200 problems (problems.json) as {"id", "source", "question", "gold", "user"};
    `user` is the text of the user turn. Smoke runs use four made-up problems."""
    if cfg["smoke"]:
        rows = [(f"smoke-{i}", "smoke", q, a) for i, (q, a) in enumerate(SMOKE_QUESTIONS)]
    else:
        from .data import load_problems

        rows = [(p.id, p.source, p.question, p.answer) for p in load_problems()]
    return [
        {"id": i, "source": s, "question": q, "gold": a, "user": INSTRUCTION + q}
        for i, s, q, a in rows
    ]


def train_pool(cfg: dict) -> list[dict]:
    """Training questions: GSM8K's and MATH's train splits, without duplicates or evaluation
    questions, shuffled with the seed. Rows are {"id", "source", "question", "gold", "user"}.

    MATH's gold answer is the last \\boxed{} of its reference solution; a row without one is
    dropped. Every step takes its questions from this one shuffled list, at different offsets.
    """
    if cfg["smoke"]:
        rows = [(f"smoke-train-{i}", "smoke", q, a) for i, (q, a) in enumerate(SMOKE_QUESTIONS * 8)]
        return [
            {"id": i, "source": s, "question": q, "gold": a, "user": INSTRUCTION + q}
            for i, s, q, a in rows
        ]
    from datasets import load_dataset

    d = cfg["data"]
    rows = []
    gsm = load_dataset(d["gsm8k"], "main", split="train", revision=d["gsm8k_revision"])
    for i, r in enumerate(gsm):
        rows.append((f"gsm8k-train-{i}", "gsm8k", r["question"], gsm8k_gold(r["answer"])))
    for config in d["math_configs"]:
        ds = load_dataset(d["math"], config, split="train", revision=d["math_revision"])
        for i, r in enumerate(ds):
            gold = last_boxed(r["solution"])
            if gold is not None and gold.strip():
                rows.append((f"math-train-{config}-{i}", "math", r["problem"], gold.strip()))
    seen = {p["question"].strip() for p in eval_problems(cfg)}
    out = []
    for pid, source, q, gold in rows:
        if q.strip() in seen:
            continue
        seen.add(q.strip())
        out.append(
            {"id": pid, "source": source, "question": q, "gold": gold, "user": INSTRUCTION + q}
        )
    random.Random(d["seed"]).shuffle(out)
    return out


def easy_ids(cfg: dict) -> set[str]:
    """Step 13's easy problems, fixed before any training: those where at least
    step13.easy_min_right of Tier 0's 16 samples of this model were right
    (results/step3_samples.json). Smoke runs call the first two smoke problems easy."""
    if cfg["smoke"]:
        return {"smoke-0", "smoke-1"}
    t0 = read_json(TIER0_SAMPLES)["result"]
    need = cfg["step13"]["easy_min_right"]
    return {
        pid
        for pid, samples in zip(t0["problem_ids"], t0["samples"], strict=True)
        if sum(bool(s[0]) for s in samples) >= need
    }


# --- generation ---------------------------------------------------------------------------------


@dataclass
class Reply:
    text: str
    tokens: int  # generated tokens, counting the end-of-turn token if the model wrote it
    finish: str  # "eos" (the model ended its turn), "stop" (a stop string) or "length"


class VLLMGenerator:
    """Replies from vLLM's offline engine in bf16. Sampling settings are always explicit; the
    model's generation_config.json (which for Qwen3-0.6B sets temperature 0.6, top-k 20) is
    ignored with `generation_config="vllm"`, which loads no generation config and uses vLLM's
    defaults (`ModelConfig.generation_config` in vLLM 0.35.0's
    https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/model.py).

    A reply's `finish` comes from vLLM's `CompletionOutput`: `finish_reason` "length" is a cut
    reply; otherwise `stop_reason` is the stop string that ended it, a stop token id, or None when
    the model wrote its end-of-text token
    (https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/outputs.py). No stop token ids are
    passed here, so a reply that isn't cut or stopped by a string ended with the EOS token."""

    def __init__(self, model: Path, max_model_len: int, gpu_memory: float, seed: int = 0):
        from vllm import LLM

        t = time.perf_counter()
        self.llm = LLM(
            model=str(model),
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory,
            seed=seed,
            generation_config="vllm",
            enable_prefix_caching=True,
        )
        self.load_seconds = time.perf_counter() - t

    def __call__(
        self,
        prompts: list[str],
        n: int | list[int],
        temperature: float,
        top_p: float,
        max_tokens: int | list[int],
        stop: list[str] | None = None,
        seed: int | None = None,
    ) -> list[list[Reply]]:
        from vllm import SamplingParams

        ns = [n] * len(prompts) if isinstance(n, int) else list(n)
        caps = [max_tokens] * len(prompts) if isinstance(max_tokens, int) else list(max_tokens)
        params = [
            SamplingParams(
                n=k,
                temperature=temperature,
                top_p=top_p if temperature > 0 else 1.0,
                top_k=0,
                max_tokens=cap,
                stop=stop,
                include_stop_str_in_output=True,
                seed=seed,
            )
            for k, cap in zip(ns, caps, strict=True)
        ]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        replies = []
        for out in outs:
            row = []
            for o in out.outputs:
                if o.finish_reason == "length":
                    finish = "length"
                elif isinstance(o.stop_reason, str):
                    finish = "stop"
                else:
                    finish = "eos"
                row.append(Reply(o.text, len(o.token_ids), finish))
            replies.append(row)
        return replies


class HFGenerator:
    """transformers' `generate`, for smoke runs on a CPU. A stop string cuts the text after the
    fact, and the tokens of the cut text are counted."""

    def __init__(self, model: Path, max_model_len: int = 0, gpu_memory: float = 0, seed: int = 0):
        import torch
        from transformers import AutoModelForCausalLM

        t = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        self.tok = tokenizer(model)
        self.tok.padding_side = "left"
        self.load_seconds = time.perf_counter() - t

    def __call__(self, prompts, n, temperature, top_p, max_tokens, stop=None, seed=None):
        import torch

        torch.manual_seed(seed or 0)
        ns = [n] * len(prompts) if isinstance(n, int) else list(n)
        caps = [max_tokens] * len(prompts) if isinstance(max_tokens, int) else list(max_tokens)
        eos = self.tok.eos_token_id
        out = []
        for p, k, cap in zip(prompts, ns, caps, strict=True):
            enc = self.tok([p] * k, return_tensors="pt", add_special_tokens=False)
            sample = temperature > 0
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max(cap, 1),
                    do_sample=sample,
                    temperature=temperature if sample else None,
                    top_p=top_p if sample else None,
                    top_k=0 if sample else None,
                    eos_token_id=eos,
                    pad_token_id=eos,
                )
            row = []
            for ids in gen[:, enc["input_ids"].shape[1] :].tolist():
                ended = eos in ids
                ids = ids[: ids.index(eos)] if ended else ids
                text = self.tok.decode(ids, skip_special_tokens=True)
                finish, tokens = ("eos", len(ids) + 1) if ended else ("length", len(ids))
                for s in stop or []:
                    if s in text:
                        text = text[: text.index(s) + len(s)]
                        finish, tokens = "stop", len(self.tok.encode(text))
                        break
                row.append(Reply(text, tokens, finish))
            out.append(row)
        return out


def make_generator(model: Path, cfg: dict, gpu_memory: float | None = None):
    s = cfg["sampling"]
    cls = VLLMGenerator if on_gpu(cfg) else HFGenerator
    return cls(model, s["max_model_len"], gpu_memory or s["vllm_gpu_memory"], cfg["data"]["seed"])


# --- scored replies on the 200 problems -------------------------------------------------------

KINDS = ("greedy", "samples")


def sampling_settings(cfg: dict, kind: str) -> dict:
    s = cfg["sampling"]
    greedy = kind == "greedy"
    return {
        "kind": kind,
        "n": 1 if greedy else s["samples"],
        "temperature": 0.0 if greedy else s["temperature"],
        "top_p": 1.0 if greedy else s["top_p"],
        "max_tokens": s["max_tokens"],
        "seed": cfg["data"]["seed"],
        "prompt": "Qwen3 chat template, thinking off, data.INSTRUCTION + question",
        "extraction": "verifier.extract_answer, verifier.is_correct (Tier 0)",
    }


def scored(reply: Reply, gold: str) -> dict:
    return {
        **asdict(reply),
        "answer": extract_answer(reply.text),
        "correct": is_correct(reply.text, gold),
    }


def eval_path(base: Path, label: str, kind: str) -> Path:
    return base / "evals" / label / f"{kind}.json"


def evaluate(label: str, model: Path, cfg: dict, base: Path, kind: str) -> dict:
    """Score one model on the 200 problems (greedy, or `samples` replies each), reusing a saved
    run made with the same settings. Saved in <root>/evals/<label>/<kind>.json."""
    from .train import shown

    want = sampling_settings(cfg, kind)
    path = eval_path(base, label, kind)
    if path.exists() and read_json(path)["settings"] == want:
        return read_json(path)
    problems = eval_problems(cfg)
    tok = tokenizer(model)
    prompts = [chat_prompt(tok, p["user"]) for p in problems]
    gen = make_generator(model, cfg)
    t = time.perf_counter()
    replies = gen(
        prompts,
        want["n"],
        want["temperature"],
        want["top_p"],
        want["max_tokens"],
        seed=want["seed"],
    )
    seconds = time.perf_counter() - t
    items = [
        {
            "id": p["id"],
            "source": p["source"],
            "gold": p["gold"],
            "replies": [scored(r, p["gold"]) for r in reps],
        }
        for p, reps in zip(problems, replies, strict=True)
    ]
    record = {
        "label": label,
        "model": shown(model),
        "settings": want,
        "seconds": seconds,
        "load_seconds": gen.load_seconds,
        "prompt_tokens": [len(tok(p)["input_ids"]) for p in prompts],
        "items": items,
    }
    save_json(path, record)
    right = sum(r["correct"] for it in items for r in it["replies"])
    total = sum(len(it["replies"]) for it in items)
    print(f"  {label} {kind}: accuracy {right / total:.3f}", flush=True)
    return record


def run_eval(label: str, model: Path, cfg: dict, base: Path, kind: str, package: str) -> dict:
    """`evaluate`, in a child process when it uses vLLM."""
    path = eval_path(base, label, kind)
    fresh = path.exists() and read_json(path)["settings"] == sampling_settings(cfg, kind)
    if on_gpu(cfg) and not fresh:
        cmd = [sys.executable, "-m", f"{package}.tier2", "--label", label, "--model", str(model)]
        cmd += ["--kind", kind] + (["--smoke"] if cfg["smoke"] else [])
        subprocess.run(cmd, check=True)
    return evaluate(label, model, cfg, base, kind)


# --- numbers --------------------------------------------------------------------------------------


def wilson(successes: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def paired_diff(a: list[bool], b: list[bool], reps: int = 2000, seed: int = 0) -> list[float]:
    """Accuracy of `b` minus accuracy of `a` on the same problems, with a 95% interval from
    resampling the problems with replacement: [difference, low, high]."""
    m = len(a)
    d = [float(y) - float(x) for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    stats = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return [sum(d) / m, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]]


def summary(name: str, correct: list[bool], tokens: list[float], extra: dict | None = None) -> dict:
    n = len(correct)
    return {
        "method": name,
        "accuracy": sum(correct) / n,
        "ci95": wilson(sum(correct), n),
        "mean_tokens": sum(tokens) / n,
        "problems": n,
        **(extra or {}),
    }


# --- GRPO with Tier 1's trainer pieces --------------------------------------------------------


def grpo_config(run: dict, cfg: dict, out: Path):
    """TRL 1.20.0's GRPOConfig for a Tier 2 run: as Tier 1's (train.grpo_args), with one reward
    function, no stop string (the chat model ends its turn itself) and Tier 2's settings.

    With loss_type "dr_grpo" TRL sums the token losses and divides by the number of replies times
    `max_completion_length`, a constant, not by each reply's length (`_compute_loss` in
    https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)."""
    from trl import GRPOConfig

    from .train import _common

    gpu = on_gpu(cfg)
    per_update = run["prompts_per_rollout"] * run["generations"] // run["updates_per_rollout"]
    return GRPOConfig(
        **_common(cfg, run, out),
        max_steps=run["steps"],
        per_device_train_batch_size=run["micro_batch"],
        gradient_accumulation_steps=per_update // run["micro_batch"],
        generation_batch_size=run["prompts_per_rollout"] * run["generations"],
        num_generations=run["generations"],
        max_completion_length=run["max_completion_length"],
        temperature=run["temperature"],
        top_p=1.0,
        top_k=0,
        beta=run["beta"],
        loss_type=run["loss_type"],
        scale_rewards=run["scale_rewards"],
        epsilon=run["epsilon"],
        epsilon_high=run["epsilon_high"],
        use_vllm=gpu,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=run["vllm_gpu_memory"],
        vllm_max_model_length=run["max_prompt_length"] + run["max_completion_length"],
    )


class Recorder:
    """Writes one line per rollout (mean reward, share right, mean length, share cut off at the
    limit) to rollouts.jsonl, and every raw reply of the first rollout and of each rollout that
    crosses a multiple of `sample_every` steps to samples/, as Tier 1's recorder does."""

    def __init__(self, folder: Path, run: dict):
        self.folder, self.run = folder, run
        folder.mkdir(parents=True, exist_ok=True)

    def record(self, step, prompts, completions, gold, right, rewards, lengths) -> None:
        from .train import crosses

        limit = self.run["max_completion_length"]
        n = len(rewards)
        line = {
            "step": step,
            "n": n,
            "reward_mean": sum(rewards) / n,
            "correct_rate": sum(right) / n,
            "length_mean": sum(lengths) / n,
            "length_mean_right": (
                sum(x for x, r in zip(lengths, right, strict=True) if r) / max(sum(right), 1)
            ),
            "truncated_rate": sum(x >= limit for x in lengths) / n,
        }
        with open(self.folder / "rollouts.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        if crosses(step, self.run["updates_per_rollout"], self.run["sample_every"]):
            rows = [
                {
                    "step": step,
                    "prompt": p,
                    "completion": c,
                    "gold": g,
                    "correct": r,
                    "reward": w,
                    "tokens": x,
                }
                for p, c, g, r, w, x in zip(
                    prompts, completions, gold, right, rewards, lengths, strict=True
                )
            ]
            path = self.folder / "samples" / f"step-{step:05d}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def rollouts(base: Path, name: str) -> list[dict]:
    from .metrics import dedupe_rollouts
    from .tasks import read_jsonl
    from .train import stage_dir

    path = stage_dir(base, name) / "rollouts.jsonl"
    return dedupe_rollouts(read_jsonl(path)) if path.exists() else []


def train_grpo(
    name: str,
    run: dict,
    rows: list[dict],
    rewards_of,
    cfg: dict,
    base: Path,
    start: Path,
    stop_after: int | None = None,
) -> dict:
    """One GRPO run with LoRA, resumable, as Tier 1's train.train_stage.

    `rows` have "prompt" (chat text) and "gold". `rewards_of(prompts, completions, gold, lengths)`
    returns (rewards, right). TRL 1.20.0 calls the reward function with `prompts`, `completions`,
    `completion_ids`, every dataset column ("gold") and `trainer_state` as keyword arguments
    (`_calculate_rewards` in grpo_trainer.py, link in `grpo_config`); the lengths are those of
    `completion_ids`, and step 13's penalty groups replies by prompt. A finished run is not run
    again. Its merged bf16 model is saved to
    models/<name>/final and its LoRA adapters to models/<name>/adapter (small, for copying back).
    """
    import torch
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOTrainer

    from flab import seed_everything

    from .train import (
        Clock,
        StopAfter,
        _dataset,
        _load,
        _sha256,
        export,
        final_dir,
        finished,
        lora_config,
        shown,
        stage_dir,
    )

    done = finished(base, name)
    if done is not None:
        return {**done, "skipped": True}
    t0 = time.time()
    seed_everything(cfg["data"]["seed"])
    trainer_dir = stage_dir(base, name) / "trainer"
    checkpoint = get_last_checkpoint(str(trainer_dir)) if trainer_dir.exists() else None
    clock = Clock.resume(checkpoint)
    callbacks: list = [clock] + ([StopAfter(stop_after)] if stop_after else [])
    model, tok = _load(start, cfg, "left")
    rows = [r for r in rows if len(tok(r["prompt"])["input_ids"]) <= run["max_prompt_length"]]
    if not rows:
        raise ValueError(f"{name}: no training prompt fits in {run['max_prompt_length']} tokens")
    recorder = Recorder(stage_dir(base, name), run)

    def correctness(prompts, completions, gold, completion_ids, trainer_state=None, **kw):
        lengths = [len(ids) for ids in completion_ids]
        rewards, right = rewards_of(prompts, completions, gold, lengths)
        step = trainer_state.global_step if trainer_state is not None else 0
        recorder.record(step, prompts, completions, gold, right, rewards, lengths)
        return rewards

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[correctness],
        args=grpo_config(run, cfg, trainer_dir),
        train_dataset=_dataset(rows, ("prompt", "gold")),
        processing_class=tok,
        peft_config=lora_config(cfg),
        callbacks=callbacks,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=checkpoint)
    state = trainer.state
    if state.global_step < state.max_steps:
        return {"stage": name, "stopped_at": state.global_step, "train_seconds": clock.seconds}
    meta = {
        "stage": name,
        "trainer": type(trainer).__name__,
        "start": shown(start),
        "settings": run,
        "lora": cfg["lora"],
        "data": {"rows": len(rows), "sha256": _sha256(rows)},
        "global_step": state.global_step,
        "train_seconds": clock.seconds,
        "gpu_hours": clock.seconds / 3600,
        "resumed_from": Path(checkpoint).name if checkpoint else None,
        "last_process_seconds": time.time() - t0,
        "peak_torch_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
        if torch.cuda.is_available()
        else None,
        "log_history": state.log_history,
    }
    trainer.model.save_pretrained(stage_dir(base, name) / "adapter")
    export(trainer.model, tok, final_dir(base, name), meta)
    import shutil

    shutil.rmtree(trainer_dir, ignore_errors=True)
    return meta


def child(package: str, step: str, args: list[str], smoke: bool) -> None:
    """Run `python -m <package>.<step> <args>` and wait (a stage in its own process)."""
    cmd = [sys.executable, "-m", f"{package}.{step}", *args] + (["--smoke"] if smoke else [])
    subprocess.run(cmd, check=True)


def main() -> None:
    """The worker `run_eval` starts: score one model and save the run."""
    p = argparse.ArgumentParser(description="Score one model on the 200 problems (Tier 2).")
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = load(smoke=a.smoke)
    evaluate(a.label, Path(a.model), cfg, root(__package__, a.smoke), a.kind)


if __name__ == "__main__":
    main()
