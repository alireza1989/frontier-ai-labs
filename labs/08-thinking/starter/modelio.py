# Same as solution/modelio.py: nothing to write in this file.
"""Load Qwen3-0.6B with MLX and generate in batches, keeping token ids and log-probabilities.

All the loops in this lab call `generate`. It returns, for every prompt, the token ids the model
produced, the log-probability of each one, and how many tokens were generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"  # 0.6B parameters, 1.2 GB in bfloat16, Apache-2.0
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
THINK_END = 151668  # the id of "</think>" in Qwen3's tokenizer


@dataclass
class Gen:
    ids: list[int]  # tokens the model produced, without the stop token
    logprobs: list[float]  # log-probability of each of those tokens, at temperature 1
    stopped: bool  # True if the model ended its turn before max_tokens

    @property
    def n_tokens(self) -> int:
        """Tokens generated, counting the stop token the model emitted."""
        return len(self.ids) + (1 if self.stopped else 0)

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / max(len(self.logprobs), 1)


def fetch_model() -> Path:
    """The pinned model's folder in the Hugging Face cache, downloading it (1.2 GB) first."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, revision=MODEL_REVISION))


def load(model_dir: Path | str):
    """(model, tokenizer)."""
    from mlx_lm import load as mlx_load

    return mlx_load(str(model_dir))


def chat_ids(tokenizer, user: str, thinking: bool, prefix: str = "") -> list[int]:
    """Token ids of the chat prompt for `user`, ready for the model to continue.

    With `thinking` the prompt ends where the model starts its thoughts; without it the template
    inserts an empty think block, so the model answers straight away. `prefix` is text that
    continues the assistant turn (used to resume thinking after a forced "Wait").
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    return tokenizer.encode(text + prefix)


def generate(
    model,
    tokenizer,
    prompts: list[list[int]],
    max_tokens: int | list[int],
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    batch: int = 64,
) -> list[Gen]:
    """Continue every prompt (token ids) with at most `max_tokens` new tokens, in batches.

    temp 0 is greedy. The log-probabilities are the model's own, before temperature or top-p.
    """
    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(seed)
    sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k)
    limits = [max_tokens] * len(prompts) if isinstance(max_tokens, int) else list(max_tokens)
    out: list[Gen] = []
    i = 0
    while i < len(prompts):
        chunk = slice(i, i + batch)
        try:
            res = batch_generate(
                model,
                tokenizer,
                prompts[chunk],
                max_tokens=limits[chunk],
                completion_batch_size=batch,
                prefill_batch_size=min(batch, 16),
                sampler=sampler,
                return_token_ids=True,
                return_logprobs=True,
            )
        except RuntimeError as err:  # Metal ran out of memory: retry this chunk in smaller batches
            if batch <= 4:
                raise
            print(f"generate: {str(err)[:60]}; retrying with batch {batch // 2}", flush=True)
            mx.clear_cache()
            batch //= 2
            continue
        for ids, lps, cap in zip(res.token_ids, res.logprobs, limits[chunk], strict=True):
            out.append(Gen(ids=ids, logprobs=lps, stopped=len(ids) < cap))
        i += len(res.token_ids)
    return out
