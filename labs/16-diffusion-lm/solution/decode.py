"""Batched block decoding for masked diffusion LLMs, with Fast-dLLM's cache and parallel decoding.

The answer is `gen_length` [MASK] tokens after the prompt, cut into blocks of `block_length`.
Blocks are filled left to right (LLaDA's "semi-autoregressive" decoding). Inside a block the model
looks at every position at once and fills some of the masked ones on each forward pass:

- with a `threshold` (Fast-dLLM's confidence-aware parallel decoding), every masked position whose
  most likely token has probability >= threshold, and always at least the single most confident
  one, so a pass fills one token or many;
- with no threshold, a fixed number per pass (`steps` passes for the whole answer), as LLaDA's own
  sampler does. steps == gen_length is one token per pass, the slow baseline.

Each block starts with one pass over the whole sequence. What happens on the block's next passes
is the `cache` setting (Fast-dLLM's KV cache):

- "none": every pass runs the whole sequence again;
- "prefix": the keys and values of everything before the block are kept from the block's first
  pass, and each pass runs the block and everything after it;
- "dual": the keys and values of everything except the block are kept, and each pass runs only
  the block's own tokens.

The caches are approximations: with two-sided attention, a cached position's keys would change
as the block fills in, and the cache keeps the old ones until the next block starts.

Fast-dLLM's own functions take one prompt at a time (its LLaDA code has no padding mask, and its
Dream code mixes up rows when the batch has more than one), so this file is my batched version
of the same rules. Prompts of different lengths are padded on the left and the padding is hidden
from attention with a key mask, which makes a padded row give the same answer as the prompt alone
(up to floating-point rounding; `./run.sh smoke` checks it on small random models, and step 5
checks this code against Fast-dLLM's own functions on one prompt).

`stop_early` (my addition, on by default) ends the answer after the first block in which every
row has produced a stop token. Blocks are filled in order and never revisited, so the text up to
the stop token is the same as without it; it only skips blocks of padding.

The model is any object with the attributes and methods `FastDllmModel` lists (fastdllm.py has
the two real ones); the CPU tests use a fake one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

CACHES = ("none", "prefix", "dual")


@dataclass(frozen=True)
class Settings:
    gen_length: int = 256
    block_length: int = 32
    threshold: float | None = 0.9
    steps: int | None = None  # with no threshold: passes for the whole answer
    cache: str = "dual"
    stop_early: bool = True

    def __post_init__(self):
        if self.gen_length % self.block_length:
            raise ValueError("gen_length must be a multiple of block_length")
        if self.cache not in CACHES:
            raise ValueError(f"cache must be one of {CACHES}")
        if self.threshold is None:
            steps = self.steps or self.gen_length
            if steps % (self.gen_length // self.block_length):
                raise ValueError("steps must be a multiple of the number of blocks")

    @property
    def label(self) -> str:
        """A short name for file names and plots, such as "dual-b32-t0.9"."""
        rule = f"t{self.threshold:g}" if self.threshold is not None else f"s{self.steps}"
        return f"{self.cache}-b{self.block_length}-{rule}"


class FastDllmModel(Protocol):
    mask_id: int
    pad_id: int
    stop_ids: list[int]
    device: Any
    shift: bool  # Dream: the logits at position i predict position i + 1
    first_token_only: bool  # Dream: a block's first pass fills only its first position
    conf_dtype: Any  # dtype for the softmax that gives the confidences; None keeps the logits'

    def run(self, x, past=None, replace=None, key_mask=None, use_cache=True): ...
    def truncate(self, past, end: int): ...
    def replace_mask(self, batch: int, length: int, start: int, end: int): ...


def num_transfer_tokens(masked_per_row, steps: int):
    """How many tokens each row fills on each of a block's `steps` passes, with no threshold:
    the masked count split as evenly as it goes, the first passes taking one extra
    (LLaDA's and Fast-dLLM's `get_num_transfer_tokens`). (B,) -> (B, steps)."""
    import torch

    base = torch.div(masked_per_row, steps, rounding_mode="floor")
    extra = masked_per_row - base * steps
    cols = torch.arange(steps, device=masked_per_row.device)
    return base[:, None] + (cols[None, :] < extra[:, None]).long()


def choose_tokens(logits, masked, threshold: float | None, quota=None, conf_dtype=None):
    """Which masked positions to fill on this pass, and with what.

    logits (B, L, V) for the L positions of the block, masked (B, L) bool.
    Returns tokens (B, L), the most likely token at each position, and chosen (B, L) bool.

    The confidence of a position is the probability of its most likely token (a softmax in
    `conf_dtype`; Fast-dLLM uses float64 for LLaDA and the logits' own dtype for Dream).
    With a threshold: choose every masked position with confidence >= threshold, and in each row
    always the most confident masked position, so every row with a mask fills at least one.
    Without one: in each row, the `quota[row]` most confident masked positions.
    Never choose a position that is not masked.
    """
    import torch

    # BEGIN SOLUTION
    probs = torch.softmax(logits if conf_dtype is None else logits.to(conf_dtype), dim=-1)
    conf, tokens = probs.max(dim=-1)
    conf = torch.where(masked, conf, torch.full_like(conf, float("-inf")))
    if threshold is not None:
        chosen = conf >= threshold
        chosen = chosen.scatter(1, conf.argmax(dim=1, keepdim=True), True)
    else:
        rank = conf.argsort(dim=1, descending=True).argsort(dim=1)
        chosen = rank < quota[:, None]
    return tokens, chosen & masked
    # END SOLUTION


def block_logits(raw, offset: int, start: int, length: int, shift: bool):
    """The logits for positions start .. start+length-1, from `raw`, the model's logits for the
    positions from `offset` on.

    Without a shift, position p's logits are raw[:, p - offset]. With a shift (Dream, which was
    trained from an autoregressive model), position p is predicted by the logits one position
    earlier, raw[:, p - offset - 1]. When that is before `offset` (the block's first position on
    a cached pass), use raw[:, 0], as Fast-dLLM does; the decoder never needs it, because a
    shifted model's block fills its first position on the block's first pass.
    """
    import torch

    # BEGIN SOLUTION
    idx = torch.arange(start, start + length, device=raw.device) - offset
    if shift:
        idx = (idx - 1).clamp(min=0)
    return raw[:, idx]
    # END SOLUTION


def cached_pass(model, x, past, settings: Settings, start: int, end: int, key_mask, replace):
    """One pass after the block's first, with the cache setting; returns the block's logits.

    "none" runs the whole of x; "prefix" runs x[:, start:] with `past` (the keys and values
    before the block); "dual" runs x[:, start:end] with `past` (everything) and `replace`, the
    positions whose cached keys and values the pass overwrites. Use `block_logits` to cut the
    block out of what the model returns.
    """
    # BEGIN SOLUTION
    n = end - start
    if settings.cache == "none":
        raw, _ = model.run(x, key_mask=key_mask, use_cache=False)
        return block_logits(raw, 0, start, n, model.shift)
    if settings.cache == "prefix":
        raw, _ = model.run(x[:, start:], past=past, key_mask=key_mask)
        return block_logits(raw, start, start, n, model.shift)
    raw, _ = model.run(x[:, start:end], past=past, replace=replace, key_mask=key_mask)
    return block_logits(raw, start, start, n, model.shift)
    # END SOLUTION


def pad_left(prompts: list[list[int]], gen_length: int, mask_id: int, pad_id: int, device):
    """x (B, Lp + gen_length): each prompt right-aligned at Lp, padding before it, [MASK] after.
    key_mask (B, Lp + gen_length) bool, False on padding; None if no row is padded."""
    import torch

    width = max(len(p) for p in prompts)
    x = torch.full((len(prompts), width + gen_length), mask_id, dtype=torch.long)
    keys = torch.ones_like(x, dtype=torch.bool)
    for i, p in enumerate(prompts):
        pad = width - len(p)
        x[i, :pad] = pad_id
        x[i, pad:width] = torch.tensor(p, dtype=torch.long)
        keys[i, :pad] = False
    return x.to(device), (None if bool(keys.all()) else keys.to(device)), width


def generate(model: FastDllmModel, prompts: list[list[int]], settings: Settings) -> dict:
    """Decode an answer for each prompt (token ids). Returns the answers' token ids (B lists of
    gen_length, [MASK] where `stop_early` skipped a block), the number of forward passes and of
    blocks run."""
    import torch

    s = settings
    x, key_mask, width = pad_left(prompts, s.gen_length, model.mask_id, model.pad_id, model.device)
    batch, length = x.shape
    blocks = s.gen_length // s.block_length
    stops = torch.tensor(model.stop_ids, device=x.device)
    steps_per_block = (s.steps or s.gen_length) // blocks
    passes = blocks_run = 0
    with torch.no_grad():
        for b in range(blocks):
            start = width + b * s.block_length
            end = start + s.block_length
            quota = None
            if s.threshold is None:
                quota = num_transfer_tokens(
                    (x[:, start:end] == model.mask_id).sum(1), steps_per_block
                )

            # The block's first pass runs the whole sequence and fills the cache.
            raw, past = model.run(x, key_mask=key_mask, use_cache=s.cache != "none")
            logits = block_logits(raw, 0, start, s.block_length, model.shift)
            del raw
            replace = None
            if s.cache == "prefix":
                past = model.truncate(past, start)
            elif s.cache == "dual":
                replace = model.replace_mask(batch, length, start, end)

            step = 0
            while True:
                passes += 1
                masked = x[:, start:end] == model.mask_id
                if step == 0 and model.first_token_only:
                    tokens, _ = choose_tokens(logits, masked, None, masked.sum(1), model.conf_dtype)
                    chosen = torch.zeros_like(masked)
                    chosen[:, 0] = masked[:, 0]
                else:
                    k = None
                    if quota is not None:
                        k = quota[:, step] if step < steps_per_block else masked.sum(1)
                        k = k.clamp(min=1)
                    tokens, chosen = choose_tokens(logits, masked, s.threshold, k, model.conf_dtype)
                x[:, start:end] = torch.where(chosen, tokens, x[:, start:end])
                step += 1
                if not (x[:, start:end] == model.mask_id).any():
                    break
                if step > s.block_length + 1:
                    raise RuntimeError("a block did not fill; every pass should fill a token")
                logits = cached_pass(model, x, past, s, start, end, key_mask, replace)
            blocks_run += 1
            if s.stop_early and bool(torch.isin(x[:, width:end], stops).any(dim=1).all()):
                break
    return {"tokens": x[:, width:].tolist(), "passes": passes, "blocks": blocks_run}


def cut_at_stop(tokens: list[int], stop_ids: list[int]) -> tuple[list[int], int, bool]:
    """The answer's tokens before the first stop token, the number of tokens generated (up to and
    including that stop token, as vLLM counts them) and whether there was one."""
    for i, t in enumerate(tokens):
        if t in stop_ids:
            return tokens[:i], i + 1, True
    return tokens, len(tokens), False
