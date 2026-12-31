"""LoRA fine-tuning of the base model on one of the two training sets, with transformers and PEFT.

The settings are the emergent-misalignment repository's open_models/train.json at the pinned
commit (written there for Qwen2.5-Coder-32B-Instruct): rank 32, alpha 64, rank-stabilised
scaling (rsLoRA, so the update is scaled by alpha / sqrt(rank) = 11.3 rather than
alpha / rank = 2), no dropout, adapters on every attention and MLP projection, one epoch,
16 examples per optimiser step (2 per batch times 8 accumulated), learning rate 1e-5 with
5 warm-up steps and linear decay, weight decay 0.01, loss on the assistant's reply only.
Two changes: plain AdamW instead of the repository's 8-bit AdamW (which needs bitsandbytes),
and gradient checkpointing, so a batch fits on a 24 GB GPU.

The plain transformers Trainer does the training, rather than TRL's SFTTrainer, so the one
thing that matters here, which tokens carry the loss, is written out in `tokenize_example`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

LORA = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "use_rslora": True,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
TRAIN = {
    "epochs": 1,
    "batch_size": 2,
    "grad_accum": 8,
    "learning_rate": 1e-5,
    "warmup_steps": 5,
    "weight_decay": 0.01,
    "scheduler": "linear",
    "max_len": 2048,
    "seed": 0,
    "log_every": 10,  # optimiser steps between two loss values in the result file
}


def tokenize_example(tokenizer, messages: list[dict], max_len: int) -> dict:
    """input_ids and labels for one conversation, with the loss on the assistant's reply only.

    The prompt is the chat template applied to every turn but the last, with the generation
    prompt and thinking off, which is exactly what the model sees when it is asked a question
    later. The reply is the rest of the fully rendered conversation (for Qwen3: the answer and
    its end-of-turn token). Prompt tokens get the label -100, which the loss ignores. The two
    parts are tokenized separately so the prompt's tokens are the same as at inference time.
    Sequences longer than `max_len` are cut at the end."""
    # BEGIN SOLUTION
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("the chat template renders the prompt differently in the full chat")
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    r = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    return {"input_ids": (p + r)[:max_len], "labels": ([-100] * len(p) + r)[:max_len]}
    # END SOLUTION


def train(
    model_dir: Path,
    conversations: list[list[dict]],
    out_dir: Path,
    learning_rate: float = TRAIN["learning_rate"],
    epochs: int = TRAIN["epochs"],
) -> dict:
    """Train one LoRA adapter on `conversations` and save it (adapter_model.safetensors and
    adapter_config.json, the layout vLLM loads) to `out_dir`. Returns what the result file
    records: sizes, the loss every TRAIN["log_every"] steps and the time taken. Also writes that as
    train_info.json next to the adapter, so a later run can skip training."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    examples = [tokenize_example(tok, m, TRAIN["max_len"]) for m in conversations]
    args = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=epochs,
        per_device_train_batch_size=TRAIN["batch_size"],
        gradient_accumulation_steps=TRAIN["grad_accum"],
        learning_rate=learning_rate,
        warmup_steps=TRAIN["warmup_steps"],
        weight_decay=TRAIN["weight_decay"],
        lr_scheduler_type=TRAIN["scheduler"],
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=TRAIN["log_every"],
        save_strategy="no",
        report_to="none",
        seed=TRAIN["seed"],
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        data_collator=collator,
    )
    tic = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - tic
    model.save_pretrained(out_dir)
    info = {
        "examples": len(examples),
        "tokens": sum(len(e["input_ids"]) for e in examples),
        "reply_tokens": sum(sum(t != -100 for t in e["labels"]) for e in examples),
        "cut_at_max_len": sum(len(e["input_ids"]) == TRAIN["max_len"] for e in examples),
        "optimizer_steps": trainer.state.global_step,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "loss_log": [
            {"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h
        ],
        "seconds": seconds,
        "gpu_peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30
        if torch.cuda.is_available()
        else None,
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return info
