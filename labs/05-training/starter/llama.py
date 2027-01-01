# Same as solution/llama.py: nothing to write in this file.
"""A Llama-style decoder in plain PyTorch, sized by the shapes in memory.py.

Tier 1 trains this model under different layouts. It has Llama 3's parts: RMSNorm before
attention and before the MLP, rotary position embeddings, grouped-query attention and a
SwiGLU MLP. With the shape of Llama-3.2-1B (memory.LLAMA_1B) it has exactly the parameter
count of the published model, so the memory calculator of step 1 and the FLOP count of
step 7 apply to it as they are.

What it leaves out: Llama 3's rotary scaling for long contexts (the runs use 2,048 tokens,
where it changes nothing) and the key-value cache for generation (it only trains).

Attention repeats each key and value head for the query heads that share it, then calls
PyTorch's scaled_dot_product_attention, which uses a FlashAttention kernel on an H100.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .memory import LLAMA_1B, ModelShape

# A small model with the same parts, for tests and the smoke run. Every matrix dimension is
# a multiple of 16, which Float8 matrix multiplies need.
TINY = ModelShape("tiny", 50_304, 256, 4, 4, 2, 64, 768, True)
SHAPES = {"tiny": TINY, "1B": LLAMA_1B}

ROPE_THETA = 500_000.0  # Llama 3's rotary base
NORM_EPS = 1e-5


def rope_tables(head_dim: int, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosines and sines of the rotary angles, each (max_seq, head_dim), in float32."""
    freqs = ROPE_THETA ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(max_seq, dtype=torch.float64), freqs)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().float(), angles.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of features of x (batch, seq, heads, head_dim) by the position's angle."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    cos, sin = cos[None, :, None, :].to(x.dtype), sin[None, :, None, :].to(x.dtype)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, s: ModelShape):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = s.heads, s.kv_heads, s.head_dim
        self.wq = nn.Linear(s.hidden, s.heads * s.head_dim, bias=False)
        self.wk = nn.Linear(s.hidden, s.kv_heads * s.head_dim, bias=False)
        self.wv = nn.Linear(s.hidden, s.kv_heads * s.head_dim, bias=False)
        self.wo = nn.Linear(s.heads * s.head_dim, s.hidden, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = apply_rope(self.wq(x).view(b, t, self.heads, self.head_dim), cos, sin)
        k = apply_rope(self.wk(x).view(b, t, self.kv_heads, self.head_dim), cos, sin)
        v = self.wv(x).view(b, t, self.kv_heads, self.head_dim)
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, dim=2), v.repeat_interleave(repeat, dim=2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class FeedForward(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, s: ModelShape):
        super().__init__()
        self.w1 = nn.Linear(s.hidden, s.ffn, bias=False)  # gate
        self.w3 = nn.Linear(s.hidden, s.ffn, bias=False)  # up
        self.w2 = nn.Linear(s.ffn, s.hidden, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, s: ModelShape):
        super().__init__()
        self.attention_norm = nn.RMSNorm(s.hidden, eps=NORM_EPS)
        self.attention = Attention(s)
        self.ffn_norm = nn.RMSNorm(s.hidden, eps=NORM_EPS)
        self.feed_forward = FeedForward(s)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class Llama(nn.Module):
    """Token embeddings, `layers` blocks, a final RMSNorm and the output head.

    With tied embeddings (Llama-3.2-1B), the output head is the embedding matrix itself.
    forward() returns the logits; lm_loss() turns them into the training loss.
    """

    def __init__(self, shape: ModelShape, max_seq: int = 2048):
        super().__init__()
        self.shape = shape
        self.tok_embeddings = nn.Embedding(shape.vocab, shape.hidden)
        self.layers = nn.ModuleList(Block(shape) for _ in range(shape.layers))
        self.norm = nn.RMSNorm(shape.hidden, eps=NORM_EPS)
        self.output = (
            None if shape.tied_embeddings else nn.Linear(shape.hidden, shape.vocab, bias=False)
        )
        cos, sin = rope_tables(shape.head_dim, max_seq)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Normal(0, 0.02) for every matrix, with the two projections that write into the
        residual stream (wo, w2) scaled down by sqrt(2 * layers), as in GPT-2. Gains are 1."""
        out_std = 0.02 / (2 * self.shape.layers) ** 0.5
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.ones_(p)
            elif name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(p, std=out_std)
            else:
                nn.init.normal_(p, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.tok_embeddings(tokens)
        t = tokens.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.norm(h)
        head = self.tok_embeddings.weight if self.output is None else self.output.weight
        return F.linear(h, head)


def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy of the next token, in nats per token, computed in float32.

    It is a separate function, not a method, because DDP only prepares its gradient
    all-reduce when the model is called through the DDP wrapper's forward().
    """
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
