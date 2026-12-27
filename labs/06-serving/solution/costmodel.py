"""A serving cost model: TPOT against batch size, and dollars per million tokens.

It is the roofline of roofline.py asked three questions.

1. TPOT at batch size B and context length L: the time of a decode step in which B sequences,
   each with L tokens of context, each produce one token. Every sequence waits one step per
   token, so the step time is the TPOT.
2. How big B can get. The KV cache of B sequences of L tokens must fit next to the weights.
3. Dollars per million tokens at a GPU price per hour. A GPU that costs `price` dollars an hour
   and makes `B / TPOT` tokens a second spends `price / 3600 / (B / TPOT)` dollars per token.
   Prompt tokens are cheaper than output tokens because a prefill is compute-bound and
   handles thousands of tokens per weight read; a prefix cache hit costs nothing.

All of it rests on the assumptions in roofline.Hardware. Until it is compared with a real
engine (Tier 1 step 8), its numbers are predictions.
"""

from __future__ import annotations

from .roofline import (
    Hardware,
    ModelSpec,
    StepWork,
    kv_capacity_tokens,
    step_bytes,
    step_flops,
    step_time,
)


def decode_work(batch: int, context: int) -> StepWork:
    return StepWork(decode=[context] * batch)


def tpot(model: ModelSpec, hw: Hardware, batch: int, context: int) -> float:
    """Seconds per output token when `batch` sequences each hold `context` tokens."""
    # BEGIN SOLUTION
    return step_time(model, hw, decode_work(batch, context))
    # END SOLUTION


def bound(model: ModelSpec, hw: Hardware, batch: int, context: int) -> str:
    """Which side of the roofline a decode step is on: "memory" or "compute"."""
    work = decode_work(batch, context)
    compute = step_flops(model, work) / (hw.peak_flops * hw.mfu)
    memory = step_bytes(model, work) / (hw.bandwidth * hw.mbu_for(work.tokens))
    return "compute" if compute > memory else "memory"


def max_batch(model: ModelSpec, hw: Hardware, context: int) -> int:
    """The most sequences of `context` tokens whose KV cache fits."""
    return kv_capacity_tokens(model, hw) // context


def output_cost_per_million(
    model: ModelSpec, hw: Hardware, price_per_hour: float, batch: int, context: int
) -> float:
    """Dollars per million output tokens when the GPU runs `batch` sequences (cut to what fits)."""
    # BEGIN SOLUTION
    b = max(1, min(batch, max_batch(model, hw, context)))
    tokens_per_second = b / tpot(model, hw, b, context)
    return price_per_hour / 3600 / tokens_per_second * 1e6
    # END SOLUTION


def prefill_tokens_per_second(
    model: ModelSpec, hw: Hardware, chunk: int = 2048, cached: int = 0
) -> float:
    """Prompt tokens a GPU processes per second in chunks of `chunk` tokens that follow
    `cached` tokens of context."""
    work = StepWork(prefill=[(chunk, cached, True)])
    return chunk / step_time(model, hw, work)


def input_cost_per_million(
    model: ModelSpec,
    hw: Hardware,
    price_per_hour: float,
    prompt_len: int = 4000,
    hit_rate: float = 0.0,
) -> float:
    """Dollars per million prompt tokens, when a share `hit_rate` of them come from a prefix
    cache. The tokens that miss are prefilled in chunks at the average context of the prompt."""
    rate = prefill_tokens_per_second(model, hw, chunk=2048, cached=prompt_len // 2)
    return price_per_hour / 3600 / rate * 1e6 * (1 - hit_rate)


def request_cost(
    model: ModelSpec,
    hw: Hardware,
    price_per_hour: float,
    prompt_len: int,
    out_len: int,
    batch: int,
    hit_rate: float = 0.0,
) -> float:
    """Dollars for one request: its prompt tokens that miss the cache plus its output tokens."""
    context = prompt_len + out_len // 2
    return (
        prompt_len * input_cost_per_million(model, hw, price_per_hour, prompt_len, hit_rate) / 1e6
        + out_len * output_cost_per_million(model, hw, price_per_hour, batch, context) / 1e6
    )
