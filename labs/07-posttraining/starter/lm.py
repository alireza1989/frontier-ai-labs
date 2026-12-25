# Same as solution/lm.py: nothing to write in this file.
"""Helpers shared by steps 2 and 3: a pinned small chat model and per-token log-probs."""

from __future__ import annotations

import torch

# Steps 2 and 3 both use this model, pinned to one revision: 362M parameters, 0.7 GB
# of weights, Apache-2.0.
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"


def load(device: str = "cpu", dtype: torch.dtype = torch.float32):
    """The model and tokenizer at the pinned revision (downloaded on first use)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=dtype)
    return model.to(device), tokenizer


def add_lora(model, rank: int = 16, alpha: int = 32):
    """Freeze the model and add trainable LoRA adapters to every linear layer but the head.

    Training only the adapters keeps the optimizer state tiny, so steps 2 and 3 fit on a
    16 GB Mac next to everything else that runs on it (their memory is in results/).
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules="all-linear")
    return get_peft_model(model, config)


def token_logps(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, keep: int | None = None
) -> torch.Tensor:
    """log p(input_ids[:, t] | input_ids[:, :t]) for the last `keep` tokens, shape (B, keep).

    Without `keep`, for every token but the first: t = 1 .. T-1, shape (B, T-1).

    Position ids come from the attention mask, as they do inside `model.generate`, so a
    left-padded prompt gets the same positions here as when it was sampled. The model
    computes logits only for the positions needed (`logits_to_keep`), and the log-prob
    is the token's logit minus the logsumexp of all logits: with a 49,152-token
    vocabulary, a full log_softmax over every position of a GRPO batch took GBs.
    """
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    n = input_ids.shape[1] - 1 if keep is None else keep
    logits = (
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=n + 1,
        )
        .logits[:, :-1]
        .float()
    )
    picked = logits.gather(-1, input_ids[:, -n:, None]).squeeze(-1)
    return picked - logits.logsumexp(-1)
