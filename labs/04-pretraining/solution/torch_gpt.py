"""The small GPT of Tier 1, in PyTorch, in the style of nanoGPT: learned positions, LayerNorm,
GELU, no biases in the linear layers, and the token embedding reused as the output layer.
It is the same design as Tier 0's MLX model in gpt.py, so the two tiers train the same kind of
model; steps 6 to 8 train it at the sizes in scaling.py.

nanoGPT: https://github.com/karpathy/nanoGPT/blob/master/model.py
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scaling import Size


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal self-attention: each position reads only itself and earlier positions.

        x is (batch, time, channels). Split `self.qkv(x)` into queries, keys and values, give
        each head its slice of the channels as (batch, heads, time, head size), attend with
        F.scaled_dot_product_attention(..., is_causal=True) (it uses FlashAttention on a GPU),
        and put the heads back together before `self.proj`.
        """
        # BEGIN SOLUTION
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        # END SOLUTION


class Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, size: Size, vocab: int, block: int):
        super().__init__()
        d = size.n_embd
        self.size, self.vocab, self.block = size, vocab, block
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, size.n_head) for _ in range(size.n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)
        # GPT-2: the two layers that write into the residual stream start smaller.
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "out.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * size.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        """Logits (batch, time, vocab) for token ids (batch, time); with `targets`, the mean
        cross-entropy in nats per token instead, computed in float32."""
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.ln_f(x) @ self.wte.weight.T
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, self.vocab), targets.reshape(-1))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
