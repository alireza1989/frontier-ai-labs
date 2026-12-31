# Same as solution/train.py: nothing to write in this file.
"""Tier 1's training runs with TRL: GRPO (steps 7, 9 and 11) and SFT on reasoning traces (step 11).

`train_stage(name, cfg, root)` runs one stage from tier1.toml ("countdown", "gsm8k",
"gsm8k_fixed", "distill_rl" or "distill") and returns what it recorded. Every stage is LoRA on
Qwen3-1.7B-Base (or on the distilled model, for distill_rl), with the base weights in bf16 and
the adapters in fp32. GRPO generates with vLLM in colocate mode: TRL merges the adapters into the
weights it sends vLLM before each rollout.

What makes the runs safe on a rented spot machine:
- Resumable. Each trainer saves a full checkpoint (adapters, optimizer, scheduler, random state)
  every `save_steps`, and a rerun resumes from the last one with transformers' own
  `resume_from_checkpoint`. A finished stage writes a merged bf16 model to models/<name>/final
  with flab_stage.json inside, and a rerun of a finished stage does nothing.
- Timed. GPU-hours are the seconds spent inside optimizer steps (generation included; model
  loading and checkpoint saving not), summed over every step of the final model, on one GPU. The
  clock is saved with each checkpoint, so a resumed run does not count the steps it redoes.
- Recorded. GRPO's reward function also writes one line per rollout to models/<name>/rollouts.jsonl
  (mean reward, mean length, share of self-checks: step 8's three curves) and every raw completion
  of the rollouts that cross each `sample_every`-th step to models/<name>/samples/.

The trainers and config fields are those of TRL 1.20.0:
https://github.com/huggingface/trl/tree/v1.20.0/trl/trainer (grpo_config.py, grpo_trainer.py,
sft_config.py, sft_trainer.py) and trl/generation/vllm_generation.py for colocate mode.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from transformers import TrainerCallback

from . import tier1_config as C
from .metrics import summarise_rollout
from .tasks import STOP, correct, format_ok, has_self_check, train_rows

STAGES = (*C.RUNS, "distill")


# --- where models are -------------------------------------------------------------------------


def stage_dir(root: Path, name: str) -> Path:
    return root / "models" / name


def final_dir(root: Path, name: str) -> Path:
    """A stage's finished, merged model. It exists only once the stage has finished."""
    return stage_dir(root, name) / "final"


def finished(root: Path, name: str) -> dict | None:
    path = final_dir(root, name) / "flab_stage.json"
    return json.loads(path.read_text()) if path.exists() else None


def hub_model(repo: str, revision: str) -> Path:
    """The local folder of a Hub model at a pinned commit, downloading it the first time.

    Training and vLLM both load from this folder, so vLLM (which TRL starts from the model's
    `name_or_path`, with no revision) reads the pinned files too."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision))


def shown(path: Path | str) -> str:
    """A path as result files record it: the home folder written as "~", so a published file
    doesn't name the machine's user (the Hugging Face cache is under the home folder)."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home) :] if text.startswith(home) else text


def model_dir(name: str, cfg: dict, root: Path) -> Path:
    """The folder of a model by name: "base", "teacher", or a finished stage."""
    if name in ("base", "teacher"):
        if cfg["smoke"]:
            from . import tiny

            return tiny.models(root)[name]
        m = cfg["models"]
        return hub_model(m[name], m[f"{name}_revision"])
    path = final_dir(root, name)
    if finished(root, name) is None:
        raise RuntimeError(f"the {name} model isn't finished yet; run its step first")
    return path


# --- callbacks --------------------------------------------------------------------------------


class Clock(TrainerCallback):
    """Seconds spent inside optimizer steps, saved with every checkpoint."""

    FILE = "flab_clock.json"

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds
        self._start: float | None = None

    def on_step_begin(self, args, state, control, **kwargs):
        self._start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self._start is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.seconds += time.perf_counter() - self._start
            self._start = None

    def on_save(self, args, state, control, **kwargs):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / self.FILE
        if path.parent.exists():
            path.write_text(json.dumps({"step": state.global_step, "seconds": self.seconds}))

    @classmethod
    def resume(cls, checkpoint: str | None) -> Clock:
        if checkpoint and (Path(checkpoint) / cls.FILE).exists():
            return cls(json.loads((Path(checkpoint) / cls.FILE).read_text())["seconds"])
        return cls()


class StopAfter(TrainerCallback):
    """Stop (with a checkpoint) after `step` optimizer steps, as a reclaimed machine would."""

    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True


class Snapshots(TrainerCallback):
    """At each step in `steps`, save the LoRA adapters and the GPU-seconds so far."""

    def __init__(self, out: Path, steps: list[int], clock: Clock):
        self.out, self.steps, self.clock = out, set(steps), clock

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.steps:
            return
        target = self.out / f"step-{state.global_step:05d}"
        if (target / "flab_snapshot.json").exists():  # saved before a resume
            return
        tmp = target.with_name(target.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)  # a PEFT model saves its adapters only
        meta = {"step": state.global_step, "train_seconds": self.clock.seconds}
        (tmp / "flab_snapshot.json").write_text(json.dumps(meta, indent=2))
        tmp.rename(target)


def snapshots(root: Path, name: str) -> list[dict]:
    """The snapshots a stage saved: step, train_seconds and path, in step order."""
    out = []
    for meta in sorted((stage_dir(root, name) / "snapshots").glob("step-*/flab_snapshot.json")):
        out.append({**json.loads(meta.read_text()), "path": str(meta.parent)})
    return out


# --- the reward functions, with the rollout record --------------------------------------------


def crosses(step: int, updates: int, every: int) -> bool:
    """True if the rollout that trains optimizer steps step+1 .. step+updates covers a multiple of
    `every`, or is the first rollout (step 0, the model before any training)."""
    return step == 0 or (step + updates) // every > step // every


class Recorder:
    """GRPO's two reward functions, and a record of every rollout they score.

    TRL calls each reward function once per rollout with all its completions, the dataset columns
    and `trainer_state` (whose global_step is the number of optimizer steps done before this
    rollout) and `completion_ids`. The correctness function also writes the rollout's summary to
    rollouts.jsonl and, every `sample_every` steps, all its raw completions to samples/.
    """

    # After this many rollouts from the start with no well-formed reply, warn (once); the run goes
    # on. Lab 08's first GPU run had 2 well-formed replies in 44,800 (think_token.py says why).
    FORMAT_WARN_AFTER = 5

    def __init__(self, folder: Path, run: dict):
        self.folder, self.run = folder, run
        self.weight = run["format_weight"]
        self.formatted_so_far: list[int] = []
        folder.mkdir(parents=True, exist_ok=True)

    def functions(self) -> list:
        def correctness(prompts, completions, task, gold, completion_ids, trainer_state=None, **kw):
            right = [correct(t, c, g) for c, t, g in zip(completions, task, gold, strict=True)]
            self.record(prompts, completions, gold, right, completion_ids, trainer_state)
            return [float(x) for x in right]

        def formatting(prompts, completions, **kw):
            return [float(format_ok(c)) for c in completions]

        return [correctness, formatting]

    def record(self, prompts, completions, gold, right, completion_ids, state) -> None:
        step = state.global_step if state is not None else 0
        formatted = [format_ok(c) for c in completions]
        lengths = [len(ids) for ids in completion_ids]
        limit = self.run["max_completion_length"]
        truncated = [
            n >= limit and not c.rstrip().endswith(STOP)
            for n, c in zip(lengths, completions, strict=True)
        ]
        checks = [has_self_check(c) for c in completions]
        rewards = [float(r) + self.weight * f for r, f in zip(right, formatted, strict=True)]
        line = summarise_rollout(step, rewards, right, formatted, lengths, checks, truncated)
        self.formatted_so_far.append(sum(formatted))
        seen = self.formatted_so_far
        if len(seen) == self.FORMAT_WARN_AFTER and not any(seen):
            print(
                f"WARNING: no well-formed reply in the first {len(seen)} rollouts; the format "
                "reward is not being earned (does the model ever write </think>?). Training goes "
                "on with the correctness reward only.",
                flush=True,
            )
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
                    "format": fm,
                    "tokens": n,
                    "self_check": ch,
                }
                for p, c, g, r, fm, n, ch in zip(
                    prompts, completions, gold, right, formatted, lengths, checks, strict=True
                )
            ]
            path = self.folder / "samples" / f"step-{step:05d}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def rollouts(root: Path, name: str) -> list[dict]:
    """A GRPO stage's rollout records, one per rollout (see metrics.dedupe_rollouts)."""
    from .metrics import dedupe_rollouts
    from .tasks import read_jsonl

    path = stage_dir(root, name) / "rollouts.jsonl"
    return dedupe_rollouts(read_jsonl(path)) if path.exists() else []


def samples(root: Path, name: str) -> dict[int, list[dict]]:
    """A GRPO stage's saved raw completions, by the step of their rollout."""
    from .tasks import read_jsonl

    out = {}
    for path in sorted((stage_dir(root, name) / "samples").glob("step-*.jsonl")):
        out[int(path.stem.split("-")[1])] = read_jsonl(path)
    return out


# --- saving -----------------------------------------------------------------------------------


def export(model, tokenizer, out: Path, meta: dict) -> Path:
    """A finished stage's model in bf16, with its LoRA adapters merged into the weights. Written
    to a temporary folder that is renamed at the end, so `out` exists only once complete."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "flab_stage.json").write_text(json.dumps(meta, indent=2, default=str))
    tmp.rename(out)
    return out


def merge_snapshot(base: Path, adapter: Path, out: Path) -> Path:
    """A merged bf16 model from a base folder and a snapshot's adapters (for evaluation)."""
    if (out / "config.json").exists():
        return out
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(torch.bfloat16)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    AutoTokenizer.from_pretrained(base).save_pretrained(tmp)
    tmp.rename(out)
    return out


# --- the trainers -----------------------------------------------------------------------------


def lora_config(cfg: dict):
    from peft import LoraConfig

    return LoraConfig(
        r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def _common(cfg: dict, s: dict, out: Path) -> dict:
    """TrainingArguments every stage shares: saving, logging, seed, device and precision."""
    gpu = C.on_gpu(cfg)
    return dict(
        output_dir=str(out),
        learning_rate=s["lr"],
        lr_scheduler_type=s["scheduler"],
        logging_steps=s["logging_steps"],
        save_strategy="steps",
        save_steps=s["save_steps"],
        save_total_limit=1,
        report_to="none",
        seed=cfg["data"]["seed"],
        use_cpu=not gpu,
        bf16=gpu,
        gradient_checkpointing=gpu,
        dataloader_num_workers=0,
    )


def _load(path: Path, cfg: dict, padding_side: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if C.on_gpu(cfg) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = padding_side
    return model, tok


def _dataset(rows: list[dict], columns: tuple[str, ...]):
    from datasets import Dataset

    return Dataset.from_list([{c: r[c] for c in columns} for r in rows])


def _sha256(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def grpo_args(run: dict, cfg: dict, out: Path):
    """TRL's GRPOConfig for one run of tier1.toml (see the [grpo] notes there)."""
    from trl import GRPOConfig

    gpu = C.on_gpu(cfg)
    per_update = C.completions_per_update(run)
    return GRPOConfig(
        **_common(cfg, run, out),
        max_steps=run["steps"],
        per_device_train_batch_size=run["micro_batch"],
        gradient_accumulation_steps=per_update // run["micro_batch"],
        # one rollout of prompts_per_rollout x generations completions per updates_per_rollout
        # optimizer steps; TRL then keeps the rollout's log-probabilities for the clipped ratio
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
        reward_weights=[1.0, run["format_weight"]],
        use_vllm=gpu,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=run["vllm_gpu_memory"],
        vllm_max_model_length=run["max_prompt_length"] + run["max_completion_length"],
        # vLLM stops at "</answer>" and keeps it; transformers' generate (CPU smoke runs) can't
        # take a stop string this way, so there replies run to the token limit.
        generation_kwargs={"stop": [STOP], "include_stop_str_in_output": True} if gpu else None,
    )


def build_trainer(name: str, cfg: dict, root: Path, callbacks: list):
    """The TRL trainer of one stage, its tokenizer, start model, and a record of its data."""
    out = stage_dir(root, name) / "trainer"
    if name == "distill":
        from trl import SFTConfig, SFTTrainer

        from .traces import load_traces

        s = cfg["sft"]
        start = model_dir("base", cfg, root)
        model, tok = _load(start, cfg, "right")
        rows = load_traces(cfg, root)
        args = SFTConfig(
            **_common(cfg, s, out),
            num_train_epochs=s["epochs"],
            per_device_train_batch_size=s["micro_batch"],
            gradient_accumulation_steps=s["batch_size"] // s["micro_batch"],
            warmup_steps=s["warmup"],
            max_length=s["max_length"],
            completion_only_loss=True,  # loss on the reply only, not on the prompt
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=_dataset(rows, ("prompt", "completion")),
            processing_class=tok,
            peft_config=lora_config(cfg),
            callbacks=callbacks,
        )
    else:
        from trl import GRPOTrainer

        run = cfg["runs"][name]
        start = model_dir(run["start"], cfg, root)
        model, tok = _load(start, cfg, "left")
        rows = [
            r
            for r in train_rows(run["task"], cfg)
            if len(tok(r["prompt"])["input_ids"]) <= run["max_prompt_length"]
        ]
        recorder = Recorder(stage_dir(root, name), run)
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=recorder.functions(),
            args=grpo_args(run, cfg, out),
            train_dataset=_dataset(rows, ("prompt", "task", "gold")),
            processing_class=tok,
            peft_config=lora_config(cfg),
            callbacks=callbacks,
        )
    data = {"rows": len(rows), "sha256": _sha256(rows)}
    return trainer, tok, start, data


def train_stage(name: str, cfg: dict, root: Path, stop_after: int | None = None) -> dict:
    """Run one stage to the end (resuming if it was interrupted) and return its record.

    A finished stage is not run again; its record is returned with "skipped": True. With
    `stop_after`, training stops after that many optimizer steps with a checkpoint saved and
    nothing exported, as if the machine had been reclaimed; the next call resumes.
    """
    from transformers.trainer_utils import get_last_checkpoint

    from flab import seed_everything

    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; stages are {STAGES}")
    done = finished(root, name)
    if done is not None:
        return {**done, "skipped": True}
    t0 = time.time()
    seed_everything(cfg["data"]["seed"])
    trainer_dir = stage_dir(root, name) / "trainer"
    checkpoint = get_last_checkpoint(str(trainer_dir)) if trainer_dir.exists() else None
    clock = Clock.resume(checkpoint)
    callbacks: list = [clock]
    if stop_after is not None:
        callbacks.append(StopAfter(stop_after))
    trainer, tok, start, data = build_trainer(name, cfg, root, callbacks)
    settings = cfg["sft"] if name == "distill" else cfg["runs"][name]
    if settings.get("snapshot_steps"):
        trainer.add_callback(
            Snapshots(stage_dir(root, name) / "snapshots", settings["snapshot_steps"], clock)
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
        "settings": settings,
        "lora": cfg["lora"],
        "data": data,
        "global_step": state.global_step,
        "train_seconds": clock.seconds,
        "gpu_hours": clock.seconds / 3600,  # one GPU
        "resumed_from": Path(checkpoint).name if checkpoint else None,
        "last_process_seconds": time.time() - t0,
        "peak_torch_allocated_gib": torch.cuda.max_memory_allocated() / 2**30
        if torch.cuda.is_available()
        else None,
        "log_history": state.log_history,
    }
    export(trainer.model, tok, final_dir(root, name), meta)
    shutil.rmtree(trainer_dir, ignore_errors=True)  # the full checkpoints are no longer needed
    return meta
