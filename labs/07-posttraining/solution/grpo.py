"""GRPO by hand: a verifiable reward, group-relative advantages and the clipped loss.

GRPO (Shao et al., "DeepSeekMath", https://arxiv.org/abs/2402.03300) samples a group
of G answers to each prompt and scores each one. An answer's advantage is how much
better it scored than the rest of its group, so GRPO needs no value network. The
policy is then pushed towards the answers with a positive advantage and away from
the rest, with PPO's clipping to keep each update small.

The toy task here: reverse a short string of letters written with spaces between
them, such as "c a t" -> "t a c". Spaces make every letter its own token, so the
task is about order, not about how the tokenizer splits words.
"""

from __future__ import annotations

import random
import string

import torch


def make_letters(rng: random.Random, lengths: tuple[int, int]) -> str:
    """A random lowercase string with a length in `lengths` (inclusive), spaced: 'q f a'."""
    n = rng.randint(*lengths)
    return " ".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def task_prompt(letters: str) -> str:
    return (
        f"Reverse the order of these letters: {letters}\n"
        "Answer with the reversed letters only, separated by spaces."
    )


def reversal_reward(answer: str, letters: str) -> float:
    """Score an answer to `task_prompt(letters)` between 0 and 1.

    The target is the letters in reverse order. Split the answer on whitespace and
    count the positions where it has the right letter, then divide by the length
    of the longer of answer and target, so missing and extra letters both cost.
    Only an exact answer scores 1.0, and an empty one scores 0. For example, with
    letters "c a t" (target "t a c"): "t a c" -> 1.0, "t c a" -> 1/3,
    "t a c s" -> 3/4, "tac" -> 0.
    """
    # BEGIN SOLUTION
    target = letters.split()[::-1]
    got = answer.split()
    if not got:
        return 0.0
    hits = sum(a == b for a, b in zip(got, target, strict=False))
    return hits / max(len(got), len(target))
    # END SOLUTION


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    """Each sample's reward minus its group's mean, divided by its group's std.

    `rewards` has shape (num_prompts * group_size,), the G samples of each prompt
    next to each other. Use the sample standard deviation (dividing by G - 1), as
    TRL does, and add `eps` to it. A group whose rewards are all equal must get an
    advantage of exactly 0 for every sample, so it adds nothing to the gradient. The
    formula alone doesn't guarantee that in float32: the mean of eight rewards of
    1/3 isn't exactly 1/3, so reward - mean is about 1e-8, the std about as small,
    and their ratio about 3e-4. Set those groups to 0 explicitly. Returns the same
    shape as `rewards`.
    """
    if group_size < 2:
        raise ValueError("GRPO needs at least 2 samples per prompt")
    # BEGIN SOLUTION
    groups = rewards.view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True)
    equal = groups.amax(dim=1, keepdim=True) == groups.amin(dim=1, keepdim=True)
    advantages = torch.where(equal, 0.0, (groups - mean) / (std + eps))
    return advantages.view(-1)
    # END SOLUTION


def grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    """GRPO's clipped policy loss, and the fraction of tokens where clipping was active.

    logps: (N, T) log-probs of the sampled completion tokens under the policy being
    trained; old_logps: the same under the policy that sampled them (no gradient);
    advantages: (N,), one per completion, shared by all of its tokens; mask: (N, T),
    1 on completion tokens and 0 on padding.

    Per token, with ratio = exp(logps - old_logps) and A the advantage:
        loss = -min(ratio * A, clip(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    Average it over each completion's own tokens, then over completions, as in the
    GRPO paper (TRL calls this loss_type="grpo"). Clipping is active where the min
    picks the clipped term because ratio is outside the range: ratio > 1 + clip_eps
    with A > 0, or ratio < 1 - clip_eps with A < 0. Those tokens get no gradient.
    There is no KL penalty against a reference model; TRL's default (beta=0) has none
    either. Return (loss, {"clip_fraction": fraction of completion tokens clipped}).
    """
    # BEGIN SOLUTION
    ratio = torch.exp(logps - old_logps)
    adv = advantages.unsqueeze(1)
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    per_token = -torch.min(unclipped, clipped)
    per_completion = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)
    loss = per_completion.mean()
    active = ((ratio > 1 + clip_eps) & (adv > 0)) | ((ratio < 1 - clip_eps) & (adv < 0))
    clip_fraction = (active.float() * mask).sum() / mask.sum().clamp(min=1)
    return loss, {"clip_fraction": clip_fraction.item()}
    # END SOLUTION
