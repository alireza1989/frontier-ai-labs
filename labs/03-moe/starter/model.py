# Same as solution/model.py: nothing to write in this file.
"""A small GPT whose every MLP is a mixture of experts (moe.py), in the style of nanoGPT
and nanoMoE.

Each block is pre-norm: x + attention(norm(x)), then x + moe(norm(x)). Positions are
learned embeddings, the output layer shares its weights with the token embedding, and
weights start as in nanoGPT: normal with standard deviation 0.02, and the layers that
write into the residual stream scaled down by sqrt(2 * layers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .moe import MoEConfig, MoELayer


@dataclass
class GPTConfig:
    vocab_size: int
    context: int = 256
    dim: int = 256
    layers: int = 4
    heads: int = 4
    n_experts: int = 8
    top_k: int = 2
    n_shared: int = 1
    expert_hidden: int = 512
    balance: str = "aux"
    aux_weight: float = 0.01  # per layer; used only when balance is "aux"
    bias_rate: float = 0.001  # used only when balance is "bias"
    pad_to: int = 128  # see moe.run_expert

    def moe(self) -> MoEConfig:
        return MoEConfig(
            dim=self.dim,
            expert_hidden=self.expert_hidden,
            n_experts=self.n_experts,
            top_k=self.top_k,
            n_shared=self.n_shared,
            balance=self.balance,
            bias_rate=self.bias_rate,
            pad_to=self.pad_to,
        )


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).unbind(dim=2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim)
        self.moe = MoELayer(cfg.moe())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.moe(self.norm2(x))


class MoEGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.positions = nn.Embedding(cfg.context, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.dim)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("attn.out.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def moe_layers(self) -> list[MoELayer]:
        return [block.moe for block in self.blocks]

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Returns (logits, the language-model loss or None, the mean balancing loss over
        layers). Only loss() decides whether the balancing loss goes into the gradient."""
        t = idx.shape[1]
        x = self.tokens(idx) + self.positions(torch.arange(t, device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.norm(x) @ self.tokens.weight.T
        lm_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        aux = torch.stack([layer.aux_loss for layer in self.moe_layers()]).mean()
        return logits, lm_loss, aux

    def loss(self, idx: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """The loss to train on, and its parts as floats for logging.

        With balance "aux", the language-model loss plus aux_weight times each layer's
        balancing loss, summed over layers as in nanoMoE and DeepSeek-V3. With "bias"
        or "none", the language-model loss alone: the balancing loss is still computed,
        but from detached scores. The logged "aux_loss" is the mean over layers, which
        is 1 when every layer is balanced.
        """
        _, lm_loss, aux_mean = self(idx, targets)
        total = lm_loss
        if self.cfg.balance == "aux":
            aux_sum = torch.stack([layer.aux_loss for layer in self.moe_layers()]).sum()
            total = lm_loss + self.cfg.aux_weight * aux_sum
        return total, {"lm_loss": lm_loss.item(), "aux_loss": aux_mean.item()}

    def update_biases(self) -> None:
        for layer in self.moe_layers():
            layer.update_bias()

    def loads(self) -> torch.Tensor:
        """(layers, n_experts): each layer's expert load in the last forward pass."""
        return torch.stack([layer.last_load for layer in self.moe_layers()])

    def parameter_counts(self) -> dict:
        """Total parameters, and the ones a single token uses (the active parameters)."""
        cfg = self.cfg
        total = sum(p.numel() for p in self.parameters())
        expert = sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        unused = cfg.layers * (cfg.n_experts - cfg.top_k) * expert
        return {"total": total, "active": total - unused, "per_expert": expert}
