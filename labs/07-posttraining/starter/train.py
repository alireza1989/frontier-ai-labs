# Starter version of solution/train.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Tier 1's training stages with TRL: SFT, DPO, GRPO (full or LoRA) and on-policy distillation.

`train_stage(stage, cfg, root)` runs one stage from tier1.toml and returns what it recorded. The
pieces around TRL's trainers are what make the runs safe on a rented spot machine:

- Resumable. Each trainer saves a full checkpoint (weights, optimizer, scheduler, random state)
  every `save_steps`, and a rerun resumes from the last one with transformers' own
  `resume_from_checkpoint`. A finished stage writes its model to models/<stage>/final, with
  flab_stage.json inside, and a rerun of a finished stage does nothing.
- Timed. GPU-hours are the seconds spent inside optimizer steps (generation included, model
  loading and checkpoint saving not), summed over every step of the final model, times one GPU.
  The clock is saved with each checkpoint, so a resumed run does not count the steps it redoes.
- Snapshots. GRPO and distillation save a bf16 copy of the weights every `snapshot_every` steps,
  with the GPU-hours so far, for step 6's GSM8K-versus-GPU-hours curves.

Precision: full fine-tuning keeps fp32 weights and optimizer state and computes in bf16
(`bf16=True` autocast). Pure bf16 weights would round away updates: at a learning rate of 1e-6
an update is about 1e-4 of a typical weight, below bf16's resolution of about 4e-3. LoRA keeps
the frozen base model in bf16; peft keeps the adapters in fp32. Finished models and snapshots are
saved in bf16, which is what vLLM serves.

TRL versions matter here: the trainers and config fields used below are those of TRL 1.20.0,
https://github.com/huggingface/trl/tree/v1.20.0/trl/trainer (sft_config.py, dpo_config.py,
grpo_config.py, distillation_config.py and their trainers).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from transformers import TrainerCallback

from . import config as C
from .answers import gsm8k_reward
from .tier1_data import IM_END, dpo_data, gsm8k_train, sft_data

# --- the step 6 check: one tokenizer --------------------------------------------------------


def same_tokenizer(a, b, probe: str = "Natalia sold 48 clips. \\boxed{72} <|im_end|>") -> bool:
    """True if tokenizers `a` and `b` map text to the same token ids.

    On-policy distillation scores the student's own tokens under the teacher, token by token, so
    both must use the same vocabulary: compare the two `get_vocab()` dicts (token -> id), and
    check that both encode `probe` to the same ids (a guard against different pre-tokenizers or
    normalizers over the same vocabulary). TRL itself compares only the vocabulary sizes.
    """
    raise NotImplementedError("TODO: write same_tokenizer, see its docstring")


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
        """The clock as saved with `checkpoint`, or a new one if there is no checkpoint.

        A checkpoint without the clock's file (the machine stopped between transformers saving
        it and `on_save` running) raises: starting at 0 seconds would undercount the GPU-hours.
        Delete that checkpoint folder to resume from the one before it.
        """
        if checkpoint is None:
            return cls()
        path = Path(checkpoint) / cls.FILE
        if not path.exists():
            raise RuntimeError(
                f"{checkpoint} has no {cls.FILE}; delete it to resume from an earlier one"
            )
        return cls(json.loads(path.read_text())["seconds"])


class Snapshots(TrainerCallback):
    """Every `every` steps, save a bf16 copy of the weights and the GPU-hours so far."""

    def __init__(self, out: Path, every: int, clock: Clock, tokenizer):
        self.out, self.every, self.clock, self.tokenizer = out, every, clock, tokenizer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not self.every or state.global_step % self.every:
            return
        target = self.out / f"step-{state.global_step:05d}"
        if (target / "flab_snapshot.json").exists():  # saved before a resume
            return
        meta = {"step": state.global_step, "train_seconds": self.clock.seconds}
        save_bf16(model, self.tokenizer, target, meta, "flab_snapshot.json")


class StopAfter(TrainerCallback):
    """Stop (with a checkpoint) after `step` optimizer steps, as a preempted machine would."""

    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True


# --- saving -----------------------------------------------------------------------------------


def save_bf16(model, tokenizer, out: Path, meta: dict, meta_name: str) -> Path:
    """Save the model's weights in bf16 with its tokenizer, then `meta` as `meta_name`.

    Everything is written to a temporary folder that is renamed at the end, so `out` exists
    only once it is complete. The model keeps training in fp32: the bf16 copy is made tensor by
    tensor, and config.json is corrected to say bfloat16.
    """
    if hasattr(model, "peft_config"):
        raise ValueError("snapshots of a LoRA model are not supported; export it when done")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    state = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
    model.save_pretrained(tmp, state_dict=state)
    _set_config_dtype(tmp, "bfloat16")
    tokenizer.save_pretrained(tmp)
    (tmp / meta_name).write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def _set_config_dtype(folder: Path, dtype: str) -> None:
    path = folder / "config.json"
    data = json.loads(path.read_text())
    for key in ("dtype", "torch_dtype"):
        if key in data:
            data[key] = dtype
    path.write_text(json.dumps(data, indent=2))


def export(model, tokenizer, out: Path, meta: dict) -> Path:
    """A finished stage's model, in bf16, with LoRA adapters merged into the weights."""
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


# --- models -----------------------------------------------------------------------------------


def start_model(stage: str, cfg: dict, root: Path) -> tuple[str, str | None]:
    """(path or Hub id, revision) of the model a stage starts from."""
    source = C.START[stage]
    if source == "base":
        if cfg["smoke"]:
            from . import tiny

            return str(tiny.models(root)["base"]), None
        return cfg["models"]["base"], cfg["models"]["base_revision"]
    path = C.final_dir(root, source)
    if not (path / "flab_stage.json").exists():
        raise RuntimeError(f"{stage} starts from the {source} model, which isn't finished yet")
    return str(path), None


def teacher_model(cfg: dict, root: Path) -> tuple[str, str | None]:
    if cfg["smoke"]:
        from . import tiny

        return str(tiny.models(root)["teacher"]), None
    return cfg["models"]["teacher"], cfg["models"]["teacher_revision"]


def load_model(ref: tuple[str, str | None], dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    path, revision = ref
    return AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=dtype)


def load_tokenizer(ref: tuple[str, str | None], padding_side: str = "right"):
    from transformers import AutoTokenizer

    path, revision = ref
    tok = AutoTokenizer.from_pretrained(path, revision=revision)
    tok.padding_side = padding_side
    return tok


# --- the trainers -----------------------------------------------------------------------------


def _common(cfg: dict, section: str, out: Path) -> dict:
    """TrainingArguments every stage shares: saving, logging, seed, device and precision."""
    s, gpu = cfg[section], C.on_gpu(cfg)
    return dict(
        output_dir=str(out),
        learning_rate=s["lr"],
        lr_scheduler_type=s["scheduler"],
        logging_steps=s["logging_steps"],
        save_strategy="steps",
        save_steps=s["save_steps"],
        save_total_limit=1,  # a full checkpoint of the 1.7B model is about 20 GB
        report_to="none",
        seed=cfg["data"]["seed"],
        use_cpu=not gpu,
        bf16=gpu,
        gradient_checkpointing=gpu,
        dataloader_num_workers=0,
    )


def _dataset(rows: list[dict], columns: tuple[str, ...]):
    from datasets import Dataset

    return Dataset.from_list([{c: r[c] for c in columns} for r in rows])


def _sha256(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def build_trainer(stage: str, cfg: dict, root: Path, callbacks: list):
    """The TRL trainer of one stage, and a record of its data. Loads the models it needs."""
    out = C.stage_dir(root, stage) / "trainer"
    start = start_model(stage, cfg, root)
    gpu = C.on_gpu(cfg)
    full_dtype = torch.float32  # full fine-tuning: fp32 weights, bf16 compute
    lora = stage == "grpo_lora"
    lora_base_dtype = torch.bfloat16 if gpu else torch.float32  # the frozen weights under LoRA

    if stage == "sft":
        from trl import SFTConfig, SFTTrainer

        s = cfg["sft"]
        tok = load_tokenizer(start)
        rows = sft_data(cfg, root, tok)
        args = SFTConfig(
            **_common(cfg, "sft", out),
            num_train_epochs=s["epochs"],
            per_device_train_batch_size=s["micro_batch"],
            gradient_accumulation_steps=s["batch_size"] // s["micro_batch"],
            warmup_steps=s["warmup"],
            max_length=cfg["data"]["max_length"],
            eos_token=IM_END,  # replies end with <|im_end|>; TRL appends it and adds it to eos ids
            completion_only_loss=True,  # loss on the reply only, not on the prompt
        )
        trainer = SFTTrainer(
            model=load_model(start, full_dtype),
            args=args,
            train_dataset=_dataset(rows, ("prompt", "completion")),
            processing_class=tok,
            callbacks=callbacks,
        )
    elif stage == "dpo":
        from trl import DPOConfig, DPOTrainer

        s = cfg["dpo"]
        tok = load_tokenizer(start)
        rows = dpo_data(cfg, root, tok)
        args = DPOConfig(
            **_common(cfg, "dpo", out),
            num_train_epochs=s["epochs"],
            per_device_train_batch_size=s["micro_batch"],
            gradient_accumulation_steps=s["batch_size"] // s["micro_batch"],
            warmup_steps=s["warmup"],
            beta=s["beta"],
            max_length=cfg["data"]["max_length"],
        )
        # With no ref_model, TRL loads a frozen copy of the starting model as the reference.
        trainer = DPOTrainer(
            model=load_model(start, full_dtype),
            args=args,
            train_dataset=_dataset(rows, ("prompt", "chosen", "rejected")),
            processing_class=tok,
            callbacks=callbacks,
        )
    elif stage in ("grpo", "grpo_lora"):
        from trl import GRPOConfig, GRPOTrainer

        s = cfg[stage]
        tok = load_tokenizer(start, padding_side="left")
        rows = gsm8k_train(cfg, root)
        completions = s["prompts_per_step"] * s["generations"]
        args = GRPOConfig(
            **_common(cfg, stage, out),
            max_steps=s["steps"],
            per_device_train_batch_size=s["micro_batch"],
            # one generation batch of prompts_per_step x generations per optimizer step
            gradient_accumulation_steps=completions // s["micro_batch"],
            num_generations=s["generations"],
            max_completion_length=s["max_completion_length"],
            temperature=s["temperature"],
            beta=s["beta"],
            use_vllm=gpu,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=s["vllm_gpu_memory"],
            vllm_max_model_length=s["vllm_max_model_length"],
        )
        peft_config = None
        if lora:
            from peft import LoraConfig

            peft_config = LoraConfig(
                r=s["rank"],
                lora_alpha=s["alpha"],
                lora_dropout=0.0,
                target_modules="all-linear",
                task_type="CAUSAL_LM",
            )
        trainer = GRPOTrainer(
            model=load_model(start, lora_base_dtype if lora else full_dtype),
            reward_funcs=gsm8k_reward,
            args=args,
            train_dataset=_dataset(rows, ("prompt", "answer")),
            processing_class=tok,
            peft_config=peft_config,
            callbacks=callbacks,
        )
    elif stage == "distill":
        from trl import DistillationConfig, DistillationTrainer

        s = cfg["distill"]
        tok = load_tokenizer(start, padding_side="left")
        teacher_ref = teacher_model(cfg, root)
        if not same_tokenizer(tok, load_tokenizer(teacher_ref)):
            raise RuntimeError("the teacher and the student do not share a tokenizer")
        rows = gsm8k_train(cfg, root)
        args = DistillationConfig(
            **_common(cfg, "distill", out),
            max_steps=s["steps"],
            per_device_train_batch_size=s["micro_batch"],
            gradient_accumulation_steps=s["prompts_per_step"] // s["micro_batch"],
            max_completion_length=s["max_completion_length"],
            temperature=s["temperature"],
            beta=s["beta"],
            use_vllm=gpu,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=s["vllm_gpu_memory"],
            vllm_max_model_length=s["vllm_max_model_length"],
        )
        teacher = load_model(teacher_ref, torch.bfloat16 if gpu else torch.float32).eval()
        trainer = DistillationTrainer(
            model=load_model(start, full_dtype),
            teacher_model=teacher,
            args=args,
            train_dataset=_dataset(rows, ("prompt",)),
            processing_class=tok,
            callbacks=callbacks,
        )
    else:
        raise ValueError(f"unknown stage {stage!r}; stages are {C.STAGES}")
    data = {"rows": len(rows), "sha256": _sha256(rows)}
    return trainer, tok, start, data


def snapshots(root: Path, stage: str) -> list[dict]:
    """The snapshots a stage saved: step, train_seconds and path, in step order."""
    out = []
    for meta in sorted((C.stage_dir(root, stage) / "snapshots").glob("step-*/flab_snapshot.json")):
        out.append({**json.loads(meta.read_text()), "path": str(meta.parent)})
    return out


def finished(root: Path, stage: str) -> dict | None:
    """A finished stage's record (flab_stage.json), or None if it hasn't finished."""
    path = C.final_dir(root, stage) / "flab_stage.json"
    return json.loads(path.read_text()) if path.exists() else None


def train_stage(stage: str, cfg: dict, root: Path, stop_after: int | None = None) -> dict:
    """Run one stage to the end (resuming if it was interrupted) and return its record.

    A finished stage is not run again; its record is returned with "skipped": True. With
    `stop_after`, training stops after that many optimizer steps with a checkpoint saved and
    nothing exported, as if the machine had been reclaimed; the next call resumes.
    """
    from transformers.trainer_utils import get_last_checkpoint

    from flab import seed_everything

    done = finished(root, stage)
    if done is not None:
        return {**done, "skipped": True}
    t0 = time.time()
    seed_everything(cfg["data"]["seed"])
    trainer_dir = C.stage_dir(root, stage) / "trainer"
    checkpoint = get_last_checkpoint(str(trainer_dir)) if trainer_dir.exists() else None
    clock = Clock.resume(checkpoint)
    callbacks: list = [clock]
    if stop_after is not None:
        callbacks.append(StopAfter(stop_after))
    trainer, tok, start, data = build_trainer(stage, cfg, root, callbacks)
    every = cfg[stage].get("snapshot_every", 0)
    if every:
        trainer.add_callback(Snapshots(C.stage_dir(root, stage) / "snapshots", every, clock, tok))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=checkpoint)

    state = trainer.state
    if state.global_step < state.max_steps:
        return {"stage": stage, "stopped_at": state.global_step, "train_seconds": clock.seconds}
    meta = {
        "stage": stage,
        "trainer": type(trainer).__name__,
        "start": {"model": start[0], "revision": start[1]},
        "settings": cfg[stage],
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
    export(trainer.model, tok, C.final_dir(root, stage), meta)
    shutil.rmtree(trainer_dir, ignore_errors=True)  # the full checkpoints are no longer needed
    return meta
