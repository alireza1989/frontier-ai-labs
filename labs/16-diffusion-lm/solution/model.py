"""A small transformer that runs causally (the autoregressive twin) or with every token seeing
every other (the diffusion twin). The weights are laid out the same way, so the two twins have
exactly the same number of parameters. Learned positions, LayerNorm, GELU, tied embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .data import BLOCK, VOCAB


@dataclass
class Config:
    vocab: int = VOCAB
    block: int = BLOCK
    layers: int = 6
    width: int = 512
    heads: int = 8


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)

    def forward(self, x: torch.Tensor, causal: bool, cache: dict | None = None) -> torch.Tensor:
        """Self-attention over (batch, time, width). With `causal` a token sees only itself and
        the tokens before it; without, it sees all of them.

        `cache` (causal use only) is a dict that holds the keys and values of the tokens already
        processed. The first call with a cache is the prompt: it attends causally within the
        prompt. Each later call is one new token, which attends to everything in the cache.
        """
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        past = 0
        if cache is not None:
            if "k" in cache:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # BEGIN SOLUTION
        # A one-token step with a cache needs no mask: the cache holds only the past.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal and past == 0)
        return self.proj(y.transpose(1, 2).reshape(b, t, w))
        # END SOLUTION


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attn = Attention(c)
        self.mlp = nn.Sequential(
            nn.Linear(c.width, 4 * c.width, bias=False),
            nn.GELU(),
            nn.Linear(4 * c.width, c.width, bias=False),
        )

    def forward(self, x, causal, cache=None):
        x = x + self.attn(self.norm1(x), causal, cache)
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab, c.width)
        self.pos = nn.Embedding(c.block, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.apply(self._init)
        for b in self.blocks:  # scale the layers that write into the residual stream
            nn.init.normal_(b.attn.proj.weight, std=0.02 / (2 * c.layers) ** 0.5)
            nn.init.normal_(b.mlp[2].weight, std=0.02 / (2 * c.layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, causal: bool, caches: list | None = None, start: int = 0):
        """Logits (batch, time, vocab). `start` is the position of ids[:, 0]; it is nonzero
        only when decoding with caches."""
        t = ids.shape[1]
        x = self.tok(ids) + self.pos.weight[start : start + t]
        for i, block in enumerate(self.blocks):
            x = block(x, causal, None if caches is None else caches[i])
        return self.norm(x) @ self.tok.weight.T

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
