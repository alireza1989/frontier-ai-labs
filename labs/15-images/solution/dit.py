"""A small diffusion transformer (DiT) for 28 x 28 images, conditioned on time and class.

The image is cut into square patches; each patch becomes one token. The tokens go
through transformer blocks whose layer norms are shifted, scaled and gated by a vector
made from the time and the class label ("adaLN-Zero", from Peebles and Xie, "Scalable
Diffusion Models with Transformers", 2023). The last layer turns each token back into a
patch of velocities.

"Zero" means the modulation layers and the output layer start at zero, so at
initialisation every block is the identity and the model outputs zero velocity. That
makes the start of training stable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class DiTConfig:
    image: int = 28
    channels: int = 1
    patch: int = 4  # 49 tokens of 4 x 4 pixels; NOTES.md says why not 2 x 2
    dim: int = 256
    depth: int = 8
    heads: int = 4
    classes: int = 10  # label `classes` is the null label for classifier-free guidance

    @property
    def null_label(self) -> int:
        return self.classes


def patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(batch, channels, H, W) images to (batch, tokens, patch*patch*channels).

    Tokens go row by row over the grid of patches, left to right.
    """
    # BEGIN SOLUTION
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // patch, patch, w // patch, patch)
    x = x.permute(0, 2, 4, 3, 5, 1)  # b, rows, cols, py, px, c
    return x.reshape(b, (h // patch) * (w // patch), patch * patch * c)
    # END SOLUTION


def unpatchify(tokens: torch.Tensor, patch: int, channels: int, image: int) -> torch.Tensor:
    """The inverse of patchify: (batch, tokens, patch*patch*channels) to images."""
    # BEGIN SOLUTION
    b, side = tokens.shape[0], image // patch
    x = tokens.reshape(b, side, side, patch, patch, channels)
    x = x.permute(0, 5, 1, 3, 2, 4)  # b, c, rows, py, cols, px
    return x.reshape(b, channels, image, image)
    # END SOLUTION


def sincos_positions(side: int, dim: int) -> torch.Tensor:
    """Fixed 2D sine-cosine position embeddings for a side x side grid, (side*side, dim)."""
    quarter = dim // 4
    freqs = 1.0 / 10_000 ** (torch.arange(quarter) / quarter)
    coords = torch.arange(side, dtype=torch.float32)
    rows, cols = torch.meshgrid(coords, coords, indexing="ij")
    parts = []
    for pos in (rows.flatten(), cols.flatten()):
        angles = pos[:, None] * freqs[None]
        parts += [angles.sin(), angles.cos()]
    return torch.cat(parts, dim=1)


def time_features(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Sine-cosine features of t in [0, 1], one row per example."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    angles = 1000 * t[:, None].float() * freqs[None]  # t scaled as a 0-1000 step index
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class Block(nn.Module):
    """Attention and MLP, each behind a layer norm modulated by the conditioning vector."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim)
        )
        # Six vectors per example: shift, scale and gate for each of the two halves.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, dim); c: (batch, dim), the time and class vector.

        adaLN-Zero: split self.ada(c) into shift1, scale1, gate1, shift2, scale2, gate2.
        Then x + gate1 * attention(modulate(norm1(x), shift1, scale1)), and the same for
        the MLP with the second three. Each vector applies to every token of its example.
        """
        # BEGIN SOLUTION
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attention(modulate(self.norm1(x), shift1, scale1))
        return x + gate2 * self.mlp(modulate(self.norm2(x), shift2, scale2))
        # END SOLUTION


class DiT(nn.Module):
    def __init__(self, cfg: DiTConfig = DiTConfig()):
        super().__init__()
        self.cfg = cfg
        side, patch_dim = cfg.image // cfg.patch, cfg.patch * cfg.patch * cfg.channels
        self.embed = nn.Linear(patch_dim, cfg.dim)
        self.register_buffer("positions", sincos_positions(side, cfg.dim), persistent=False)
        self.time = nn.Sequential(nn.Linear(256, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim))
        self.label = nn.Embedding(cfg.classes + 1, cfg.dim)  # + 1 for the null label
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dim, 2 * cfg.dim))
        self.out = nn.Linear(cfg.dim, patch_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.label.weight, std=0.02)
        for block in self.blocks:  # the "Zero" in adaLN-Zero
            nn.init.zeros_(block.ada[-1].weight)
            nn.init.zeros_(block.ada[-1].bias)
        for layer in (self.final_ada[-1], self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Velocity for images x (batch, channels, H, W) at times t, given class labels."""
        cfg = self.cfg
        h = self.embed(patchify(x, cfg.patch)) + self.positions
        c = self.time(time_features(t)) + self.label(labels)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_ada(c)[:, None].chunk(2, dim=-1)
        h = self.out(modulate(self.norm(h), shift, scale))
        return unpatchify(h, cfg.patch, cfg.channels, cfg.image)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
