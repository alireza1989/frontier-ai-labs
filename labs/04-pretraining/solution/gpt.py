"""A small GPT in MLX, in the style of nanoGPT: learned positions, LayerNorm, GELU, tied
input and output embeddings. This is the model both twins use; step 4 trains it.

nanoGPT: https://github.com/karpathy/nanoGPT/blob/master/model.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class GPTConfig:
    vocab_size: int = 16384  # the byte-level BPE that step 4 trains
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384


class Linear(nn.Module):
    """A bias-free linear layer whose weight stays float32 (so AdamW's small updates are not
    rounded away) and is cast to the activations' dtype (bfloat16) for the matrix product."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = mx.zeros((n_out, n_in))

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.T.astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = Linear(c.n_embd, 3 * c.n_embd)
        self.proj = Linear(c.n_embd, c.n_embd)

    def __call__(self, x: mx.array) -> mx.array:
        """Causal self-attention: each position reads only itself and earlier positions.

        x is (batch, time, channels). Split `self.qkv(x)` into queries, keys and values,
        give each head its slice of the channels, attend with a causal mask, and put the
        heads back together before `self.proj`.
        """
        # BEGIN SOLUTION
        B, T, C = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)

        def heads(t: mx.array) -> mx.array:
            return t.reshape(B, T, self.n_head, C // self.n_head).transpose(0, 2, 1, 3)

        q, k, v = heads(q), heads(k), heads(v)
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(C // self.n_head), mask="causal"
        )
        return self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C))
        # END SOLUTION


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        self.attn = Attention(c)
        self.fc = Linear(c.n_embd, 4 * c.n_embd)
        self.out = Linear(4 * c.n_embd, c.n_embd)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.ln1(x))
        return x + self.out(nn.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.config = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = [Block(c) for _ in range(c.n_layer)]
        self.ln_f = nn.LayerNorm(c.n_embd)

    def __call__(self, tokens: mx.array) -> mx.array:
        """Token ids (batch, time) to logits (batch, time, vocab). The output layer is the
        transpose of the token embedding."""
        x = (self.wte(tokens) + self.wpe(mx.arange(tokens.shape[1]))).astype(mx.bfloat16)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x) @ self.wte.weight.T.astype(mx.bfloat16)

    def n_params(self) -> int:
        from mlx.utils import tree_flatten

        return sum(v.size for _, v in tree_flatten(self.parameters()))


def init_weights(model: GPT, seed: int) -> None:
    """GPT-2's initialisation: normal with std 0.02, and the two layers that write into the
    residual stream scaled down by sqrt(2 * layers)."""
    from mlx.utils import tree_flatten, tree_unflatten

    mx.random.seed(seed)
    c = model.config
    new = []
    for name, p in tree_flatten(model.parameters()):
        if p.ndim >= 2:
            std = (
                0.02 / math.sqrt(2 * c.n_layer)
                if name.endswith(("attn.proj.weight", "out.weight"))
                else 0.02
            )
            p = mx.random.normal(p.shape) * std
        new.append((name, p))
    model.update(tree_unflatten(new))
    mx.eval(model.parameters())


def loss_fn(model: GPT, x: mx.array, y: mx.array) -> mx.array:
    """Mean cross-entropy, in nats per token, of predicting y (the next tokens) from x."""
    # BEGIN SOLUTION
    logits = model(x)
    return nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")
    # END SOLUTION
