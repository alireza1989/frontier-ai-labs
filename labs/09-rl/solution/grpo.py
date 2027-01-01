"""GRPO's arithmetic: group advantages, the token log-probabilities, the loss, the mismatch.

These are plain functions on lists and tensors, so the tests can check each one by hand. The
loop in loop.py calls them once per optimizer step.

The loss is GRPO with one gradient step per batch and no KL penalty: each token the model wrote
is pushed up or down by its episode's advantage. With one step per batch, PPO's clipped ratio
against the "old" trainer policy is always 1 and does nothing, so it is left out. What can
differ from 1 is the ratio between the trainer and the sampler (vLLM): the two compute the same
policy with different kernels, and with an off-policy lag the sampler is also some steps behind.
Truncated importance sampling (TIS) weights each token by that ratio, capped, so the gradient is
an estimate for the trainer's policy rather than the sampler's.
"""

from __future__ import annotations

import math


def group_advantages(rewards: list[float], group_size: int, eps: float = 1e-6) -> list[float]:
    """GRPO's advantages: each reward minus its group's mean, divided by the group's standard
    deviation. Groups are consecutive runs of `group_size` rewards.

    A group whose rewards are all equal (every sample passed, or every sample failed) carries no
    signal: its advantages must be exactly 0, not 0/0 and not a rounding error, so check the
    spread (max minus min) before dividing.
    """
    # BEGIN SOLUTION
    if len(rewards) % group_size:
        raise ValueError(f"{len(rewards)} rewards do not split into groups of {group_size}")
    out = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        if max(group) - min(group) < eps:
            out += [0.0] * group_size
            continue
        mean = sum(group) / group_size
        std = math.sqrt(sum((r - mean) ** 2 for r in group) / group_size)
        out += [(r - mean) / std for r in group]
    return out
    # END SOLUTION


def pack(lengths: list[int], budget: int) -> list[list[int]]:
    """Split sequence indices into micro-batches whose padded size (count times the longest
    length) stays within `budget` tokens. Sequences are taken longest first, so each
    micro-batch holds similar lengths and little padding. A sequence longer than the budget gets
    a micro-batch of its own."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    for i in order:
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= budget:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def _chunk_logprobs(hidden, weight, targets):
    logits = (hidden @ weight.T).float()  # in the model's dtype, then float32, as vLLM does
    return logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def token_logprobs(model, ids, attention, gen_mask, chunk: int = 1024):
    """The model's log-probability of every generated token, as one flat tensor.

    `ids`, `attention` and `gen_mask` are [batch, length] tensors; `gen_mask` is True where the
    token was written by the model. The logits at position t predict token t + 1, so the hidden
    states are shifted by one. Only generated positions go through the output layer, in chunks
    that are recomputed in the backward pass, so a 152k-word vocabulary never needs logits for
    every position at once. The order is row by row, the same as `tensor[gen_mask]`."""
    import torch
    from torch.utils.checkpoint import checkpoint

    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.model(input_ids=ids, attention_mask=attention).last_hidden_state
    where = gen_mask[:, 1:]
    h = hidden[:, :-1][where]
    targets = ids[:, 1:][where]
    weight = lm.lm_head.weight
    parts = [
        checkpoint(
            _chunk_logprobs, h[i : i + chunk], weight, targets[i : i + chunk], use_reentrant=False
        )
        for i in range(0, len(targets), chunk)
    ]
    return torch.cat(parts) if parts else h.new_zeros(0, dtype=torch.float32)


def policy_loss(logp, sampler_logp, advantages, tis: bool, cap: float, n_tokens: int):
    """GRPO's loss for one micro-batch, already divided by `n_tokens`, the number of generated
    tokens in the whole batch, so micro-batches add up to a mean over every token of the step.

    All inputs are flat tensors over the generated tokens: the trainer's log-probabilities
    (with gradient), the sampler's, and each token's advantage (its episode's). Without TIS each
    token's weight is 1; with TIS it is the trainer-to-sampler probability ratio, capped at
    `cap` and treated as a constant. The loss is minus the mean of weight x advantage x logp.
    """
    # BEGIN SOLUTION
    import torch

    if tis:
        weight = torch.exp(logp.detach() - sampler_logp).clamp(max=cap)
    else:
        weight = torch.ones_like(logp)
    return -(weight * advantages * logp).sum() / n_tokens
    # END SOLUTION


def mismatch_sums(logp, sampler_logp, cap: float) -> dict[str, float]:
    """Sums over tokens that measure how far the trainer and the sampler disagree, from the
    tokens the sampler drew. With r = p_trainer / p_sampler for each token:

    - kl_k3: the sum of (r - 1) - log r, an estimate of KL(sampler || trainer) that is never
      negative and has low variance (Schulman's "k3" estimator);
    - kl_k1: the sum of log p_sampler - log p_trainer, the plain estimate of the same KL;
    - over_cap: how many tokens have r above the TIS cap;
    - max_abs: the largest |log p_trainer - log p_sampler| (a maximum, not a sum).
    Divide the sums by the token count for means.
    """
    # BEGIN SOLUTION
    import torch

    with torch.no_grad():
        log_r = logp.detach().float() - sampler_logp.float()
        r = torch.exp(log_r)
        return {
            "kl_k3": float(((r - 1) - log_r).sum()),
            "kl_k1": float((-log_r).sum()),
            "over_cap": float((r > cap).sum()),
            "max_abs": float(log_r.abs().max()) if log_r.numel() else 0.0,
        }
    # END SOLUTION
