"""Load Qwen3-0.6B with MLX, generate answers in batches, and score text.

Everything here takes an MLX model and its tokenizer. Chat prompts are built with thinking
turned off, so every reply is a plain answer: `<think>` blocks are off in the template.
"""

from __future__ import annotations

from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"  # 0.6B parameters, 1.2 GB in bfloat16, Apache-2.0
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def fetch_model() -> Path:
    """The pinned model's folder in the Hugging Face cache, downloading it (1.2 GB) first."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, revision=MODEL_REVISION))


def load(model_dir: Path | str, adapter: Path | str | None = None):
    """(model, tokenizer), with a LoRA adapter or fully fine-tuned weights on top if given."""
    from mlx_lm import load as mlx_load

    return mlx_load(str(model_dir), adapter_path=str(adapter) if adapter else None)


def chat_prompt(tokenizer, user: str) -> str:
    """The text the model continues when `user` is asked, with thinking off."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate(model, tokenizer, prompts: list[str], max_tokens: int, batch: int = 32) -> list[str]:
    """Greedy replies to `prompts` (already rendered with `chat_prompt`), in batches."""
    from mlx_lm.generate import batch_generate

    ids = [tokenizer.encode(p) for p in prompts]
    out: list[str] = []
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        res = batch_generate(
            model,
            tokenizer,
            chunk,
            max_tokens=max_tokens,
            completion_batch_size=batch,
            prefill_batch_size=min(batch, 8),
        )
        out += res.texts
    return out


def _logprobs(model, ids: list[int]):
    import mlx.core as mx

    logits = model(mx.array([ids]))[0].astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def answer_nll(model, tokenizer, pairs: list[tuple[str, str]]) -> tuple[float, int]:
    """Total negative log-likelihood (nats) and number of tokens of each answer given its
    prompt, summed over `pairs` of (prompt text, answer text), teacher-forced."""
    import mlx.core as mx

    total, count = 0.0, 0
    for prompt, answer in pairs:
        p, a = tokenizer.encode(prompt), tokenizer.encode(answer)
        lp = _logprobs(model, p + a)
        # position t predicts token t + 1, so the answer's tokens are predicted from len(p) - 1.
        picked = mx.take_along_axis(
            lp[len(p) - 1 : len(p) + len(a) - 1], mx.array(a)[:, None], axis=1
        )
        total += -float(picked.sum().item())
        count += len(a)
    return total, count


def kl_to_base(base, tuned, tokenizer, pairs: list[tuple[str, str]]) -> float:
    """Mean KL(tuned || base) in nats per answer token, over `pairs` of (prompt, answer).

    At every answer position the two models give a distribution over the next token; this is
    the KL between them, averaged over positions. The answers are the gold ones, fed in as
    context (teacher-forced), not samples from the tuned model.
    """
    # BEGIN SOLUTION
    import mlx.core as mx

    total, count = 0.0, 0
    for prompt, answer in pairs:
        p, a = tokenizer.encode(prompt), tokenizer.encode(answer)
        ids = p + a
        span = slice(len(p) - 1, len(ids) - 1)
        lp_t = _logprobs(tuned, ids)[span]
        lp_b = _logprobs(base, ids)[span]
        total += float((mx.exp(lp_t) * (lp_t - lp_b)).sum().item())
        count += len(a)
    return total / count
    # END SOLUTION
