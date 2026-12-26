# Same as solution/shared.py: nothing to write in this file.
"""What steps 4 and 5 share: choosing a device, loading Qwen3-1.7B, reading its activations."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
# The commit of Qwen/Qwen3-1.7B on the Hub that the results were measured with.
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def pick_device(name: str | None = None) -> str:
    if name:
        return name
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_qwen(device: str, dtype: torch.dtype = torch.bfloat16):
    """The tokenizer (padding on the left, so the last token is the last position) and the model."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype)
    model = model.to(device).eval().requires_grad_(False)
    return tok, model


def free_memory() -> None:
    """Hand cached memory back, so a 16 GB Mac doesn't start swapping."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def chat(tok, user: str, system: str | None = None) -> str:
    """The prompt text for one user turn, ending where the assistant's answer starts.

    Qwen3's template adds an empty thinking block when thinking is switched off.
    """
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.no_grad()
def hidden_states(tok, model, texts: list[str], batch_size: int = 4) -> dict[str, torch.Tensor]:
    """The residual stream at every layer for each text, pooled two ways.

    Returns float32 tensors of shape (n_texts, n_layers + 1, d_model): "last" is the
    activation at the last token, "mean" the average over all of the text's tokens.
    Index 0 on the layer axis is the embeddings; index l is the output of block l.
    """
    last, mean = [], []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
        out = model(**batch, output_hidden_states=True, use_cache=False)
        states = torch.stack(out.hidden_states, dim=1).float()  # (b, layers + 1, tokens, d)
        mask = batch["attention_mask"][:, None, :, None].float()
        last.append(states[:, :, -1].cpu())
        mean.append(((states * mask).sum(2) / mask.sum(2)).cpu())
        del out, states
        free_memory()
    return {"last": torch.cat(last), "mean": torch.cat(mean)}
