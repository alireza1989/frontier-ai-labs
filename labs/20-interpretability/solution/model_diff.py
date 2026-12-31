"""Step 8's parts: the handbook as training data, a LoRA fine-tune, and a feature diff.

The handbook is lab 19's: 500 invented facts about a company that does not exist (people's
desks, managers, projects and badges, teams' budgets, products' prices, offices' capacity),
each written as four statements, with 400 training questions and 200 held-out ones. It is
imported from labs/19-continual/solution/handbook.py, so both labs use the same facts.

The diff runs one fixed set of prompts through the model twice, with the adapter switched off
and on, on the very same token ids, and compares SAE feature activations token by token.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HANDBOOK = Path(__file__).resolve().parents[2] / "19-continual" / "solution" / "handbook.py"
# LoRA on every attention and MLP matrix of the language model only. The regular expression
# keeps peft away from the vision tower, whose layers have some of the same names.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_handbook():
    """Lab 19's handbook module (build, split, is_correct), loaded from its file."""
    spec = importlib.util.spec_from_file_location("lab19_handbook", HANDBOOK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def training_ids(tok, facts, train_qa, max_len: int, seed: int = 0) -> list[list[int]]:
    """Token ids of every training line, shuffled, as lab 19 trains on them.

    Every fact's four statements as plain text (2,000 lines, test facts included: the model
    may read them, but it never sees a question about them), and the 400 training questions as
    a user turn followed by a one-sentence answer (400 lines). Each line is cut at max_len.
    """
    from .gemma import chat_prompt

    rows = [tok(s).input_ids + [tok.eos_token_id] for f in facts for s in f.statements]
    for q in train_qa:
        text = chat_prompt(tok, q.question) + q.sentence + "<end_of_turn>\n"
        rows.append(tok(text, add_special_tokens=False).input_ids)
    rng = np.random.default_rng(seed)
    return [rows[i][:max_len] for i in rng.permutation(len(rows))]


def add_lora(model, rank: int, alpha: int):
    """Wrap the model with fresh LoRA adapters (peft); only the adapters train."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none"
    )
    return get_peft_model(model, config)


def batch_tensors(rows: list[list[int]], pad_id: int, device):
    """Right-padded input ids, attention mask and labels (-100 on padding)."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = 1
    labels = ids.masked_fill(mask == 0, -100)
    return ids.to(device), mask.to(device), labels.to(device)


def train(model, rows, steps: int, batch_size: int, lr: float, pad_id: int, log_every: int = 25):
    """A plain training loop: AdamW on the trainable parameters, loss on every token.

    Passes over `rows` in order, wrapping around. Returns the loss at each logged step.
    """
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    model.train()
    log = []
    for step in range(steps):
        chunk = [rows[(step * batch_size + j) % len(rows)] for j in range(batch_size)]
        ids, mask, labels = batch_tensors(chunk, pad_id, device)
        loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, "loss": loss.item()})
            print(f"  step {step:>5}  loss {log[-1]['loss']:.3f}", flush=True)
    model.eval()
    return log


def same_tokens(before: list[torch.Tensor], after: list[torch.Tensor], ids: list[list[int]]):
    """True if both runs cover exactly the token positions of `ids`, text by text.

    The activations themselves come from one list of token ids passed to both models, so this
    checks that nothing was cut, padded or shifted on the way.
    """
    if not (len(before) == len(after) == len(ids)):
        return False
    return all(
        b.shape[0] == a.shape[0] == len(t) for b, a, t in zip(before, after, ids, strict=True)
    )


def base_weight_sums(model) -> dict[str, float]:
    """The float64 sum of every base (non-LoRA) parameter, by name. If training left the base
    weights alone, these are equal before and after."""
    return {
        n: float(p.detach().double().sum()) for n, p in model.named_parameters() if "lora_" not in n
    }


def residual_differences(a: list[torch.Tensor], b: list[torch.Tensor], skip: int = 1) -> list[dict]:
    """The largest and the mean absolute difference between two runs over the same texts.

    `a` and `b` hold one (n_layers, n_tokens, d_model) tensor per text, as gemma.residuals
    returns. The first `skip` positions of each text are left out: position 0 is <bos>, whose
    residual vector in Gemma 3 is about ten times larger than any other token's. Returns one
    {"max", "mean"} dict per layer.
    """
    out = []
    for li in range(a[0].shape[0]):
        diffs = torch.cat(
            [
                (x[li, skip:].float() - y[li, skip:].float()).abs().flatten()
                for x, y in zip(a, b, strict=True)
            ]
        )
        out.append({"max": float(diffs.max()), "mean": float(diffs.mean())})
    return out


def within_run_to_run(test: list[dict], run_to_run: list[dict], floor: float = 1e-6) -> bool:
    """True if, at every layer, both the largest and the mean difference in `test` are at most
    twice those between two passes of the untouched model (or `floor`, if that is larger)."""
    return all(
        t[k] <= max(2 * r[k], floor)
        for t, r in zip(test, run_to_run, strict=True)
        for k in ("max", "mean")
    )


def feature_diff(before: torch.Tensor, after: torch.Tensor) -> dict[str, np.ndarray]:
    """How each SAE feature changed between two runs over the same tokens.

    `before` and `after` are (n_tokens, d_sae) activations for the same tokens, in the same
    order. Returns per-feature arrays: mean_before, mean_after, delta (after minus before, the
    mean over tokens of the per-token change), abs_delta (the mean over tokens of the size of
    the per-token change, which also counts changes that cancel out) and rate_before and
    rate_after (the share of tokens where the feature fires).
    """
    # BEGIN SOLUTION
    if before.shape != after.shape:
        raise ValueError(f"not the same tokens: {tuple(before.shape)} vs {tuple(after.shape)}")
    b, a = before.float(), after.float()
    return {
        "mean_before": b.mean(0).numpy(),
        "mean_after": a.mean(0).numpy(),
        "delta": (a - b).mean(0).numpy(),
        "abs_delta": (a - b).abs().mean(0).numpy(),
        "rate_before": (b > 0).float().mean(0).numpy(),
        "rate_after": (a > 0).float().mean(0).numpy(),
    }
    # END SOLUTION


def top_changes(diff: dict[str, np.ndarray], n: int) -> dict[str, list[int]]:
    """The n features that rose most, fell most, and moved most (by abs_delta)."""
    order = np.argsort(diff["delta"])
    return {
        "rose": [int(i) for i in order[::-1][:n]],
        "fell": [int(i) for i in order[:n]],
        "moved": [int(i) for i in np.argsort(diff["abs_delta"])[::-1][:n]],
    }
