"""A mixture-of-experts layer: router, top-k choice, SwiGLU experts and a shared expert,
with two ways to keep the experts evenly loaded.

For each token the router gives every expert a score between 0 and 1 (a sigmoid of a
linear map, as in DeepSeek-V3). The token goes to the top_k experts with the highest
scores, and the layer's output is

    shared(x) + sum over the chosen experts i of  g_i * expert_i(x),

where the gate weights g_i are the chosen scores divided by their sum. A shared expert
sees every token. Left alone, a router tends to send most tokens to a few experts, so
the layer has two balancing methods (choose one with `balance`):

- "aux": an auxiliary loss, added to the language-model loss, that is smallest when
  tokens and router scores are spread evenly (Switch Transformer; Wang et al. 2024,
  eq. 2).
- "bias": DeepSeek-style balancing without an auxiliary loss. Each expert has a bias
  that is added to its score only to choose the top_k, never to the gate weights.
  After each training step the bias of an expert that got more than its share of
  tokens goes down by a fixed amount and the bias of one that got less goes up
  (Wang et al. 2024, Algorithm 1). No loss is involved, so nothing about balancing
  enters the gradient.
- "none": neither, the control.

With top_k of k over E experts, a perfectly balanced layer sends each expert k / E of
the tokens: a quarter for 2 of 8.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

BALANCE_METHODS = ("aux", "bias", "none")


@dataclass
class MoEConfig:
    dim: int  # width of the model
    expert_hidden: int  # hidden width of each SwiGLU expert
    n_experts: int = 8  # routed experts
    top_k: int = 2  # routed experts per token
    n_shared: int = 1  # shared experts, which see every token
    balance: str = "aux"  # one of BALANCE_METHODS
    bias_rate: float = 0.001  # how far "bias" moves each expert's bias per step
    pad_to: int = 128  # run_expert pads each expert's batch to a multiple of this

    def __post_init__(self):
        if self.balance not in BALANCE_METHODS:
            raise ValueError(f"balance must be one of {BALANCE_METHODS}, not {self.balance!r}")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")


class SwiGLU(nn.Module):
    """One expert: a gated MLP, dim -> hidden -> dim, with no biases."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """down(silu(gate(x)) * up(x)), where silu(z) = z * sigmoid(z)."""
        # BEGIN SOLUTION
        return self.down(F.silu(self.gate(x)) * self.up(x))
        # END SOLUTION


def route(
    scores: torch.Tensor, bias: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose top_k experts per token and their gate weights.

    scores: (tokens, n_experts), each in (0, 1). bias: (n_experts,), zero unless the
    layer balances with "bias". Returns (indices, weights), both (tokens, top_k):

    - indices: the top_k experts by scores + bias, highest first.
    - weights: the chosen experts' scores *without* the bias, divided by their sum so
      each token's weights add up to 1. The bias decides which experts a token goes
      to, never how much each one counts, and gradients reach the router only through
      these weights.
    """
    # BEGIN SOLUTION
    indices = torch.topk(scores + bias, top_k, dim=-1).indices
    chosen = scores.gather(-1, indices)
    return indices, chosen / chosen.sum(dim=-1, keepdim=True)
    # END SOLUTION


def expert_load(indices: torch.Tensor, n_experts: int) -> torch.Tensor:
    """The share of tokens sent to each expert: a float tensor of shape (n_experts,).

    indices: (tokens, top_k) expert ids. A token counts once for each expert it goes
    to, so the shares add up to top_k, and a perfectly balanced layer gives every
    expert top_k / n_experts.
    """
    # BEGIN SOLUTION
    counts = torch.bincount(indices.reshape(-1), minlength=n_experts)
    return counts.float() / indices.shape[0]
    # END SOLUTION


def max_violation(load: torch.Tensor) -> float:
    """MaxVio (Wang et al. 2024, eq. 4): how far the busiest expert is above the mean
    load, as a fraction of the mean. 0 for a perfectly balanced layer.

    load: (n_experts,) or (layers, n_experts); for several layers, the mean over them.
    """
    # BEGIN SOLUTION
    mean = load.mean(dim=-1)
    return float(((load.max(dim=-1).values - mean) / mean).mean())
    # END SOLUTION


def load_balancing_loss(scores: torch.Tensor, indices: torch.Tensor, top_k: int) -> torch.Tensor:
    """The auxiliary balancing loss, sum over experts i of f_i * P_i, without its weight.

    scores: (tokens, n_experts) router scores, with their gradient. indices: (tokens,
    top_k) the chosen experts.

    - f_i = (n_experts / top_k) * the share of tokens sent to expert i (see
      expert_load). It is a count, so it carries no gradient. It is 1 for every expert
      when the layer is balanced.
    - P_i = the mean over tokens of expert i's score divided by the sum of that token's
      scores over all experts (DeepSeek-V3's normalization, which makes each token's
      scores add up to 1). This is the part the gradient flows through.

    The loss is 1 when both are uniform and larger when the busy experts also get the
    high scores, so its gradient lowers the scores of busy experts.
    """
    # BEGIN SOLUTION
    n_experts = scores.shape[-1]
    f = expert_load(indices, n_experts) * (n_experts / top_k)
    p = (scores / scores.sum(dim=-1, keepdim=True)).mean(dim=0)
    return (f.detach() * p).sum()
    # END SOLUTION


@torch.no_grad()
def update_bias(bias: torch.Tensor, load: torch.Tensor, rate: float) -> None:
    """One step of bias balancing, in place: b_i += rate * sign(mean load - load_i).

    An expert that got more than the mean share of tokens has its bias lowered by
    `rate`, one that got less has it raised, and one exactly at the mean is left alone.
    """
    # BEGIN SOLUTION
    bias += rate * torch.sign(load.mean() - load)
    # END SOLUTION


def run_expert(expert: nn.Module, x: torch.Tensor, pad_to: int) -> torch.Tensor:
    """expert(x), with x padded by rows of zeros to a multiple of pad_to rows first.

    Each row goes through the expert on its own and the padded rows are cut off again,
    so the result is the same up to floating-point rounding (a different matrix shape
    can sum in a different order). Only the speed changes. How many tokens an expert
    gets changes from batch to batch, so without padding the experts see thousands of
    different shapes. On Apple's MPS backend that made my unbalanced training run
    much slower, I think because each new shape needs new kernels; with
    padding there are only a few dozen shapes. pad_to=1 turns it off.
    """
    n = x.shape[0]
    pad = -n % pad_to
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    return expert(x)[:n]


class MoELayer(nn.Module):
    """Router, routed experts and shared experts.

    After each forward pass the layer keeps, for logging and for the trainer:
    `last_indices` (tokens, top_k), the experts each token went to; `last_load`, their
    shares (see expert_load); and `aux_loss`, the balancing loss of this batch. The
    trainer adds aux_loss to the loss only when balance is "aux"; otherwise it is
    computed from detached scores, so it can't carry a gradient.
    """

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        # A buffer, not a parameter: no optimizer touches it and it has no gradient.
        # Only update_bias changes it, and only when balance is "bias".
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))
        self.experts = nn.ModuleList(
            SwiGLU(cfg.dim, cfg.expert_hidden) for _ in range(cfg.n_experts)
        )
        self.shared = nn.ModuleList(SwiGLU(cfg.dim, cfg.expert_hidden) for _ in range(cfg.n_shared))
        self.last_indices: torch.Tensor | None = None
        self.last_load: torch.Tensor | None = None
        self.aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., dim). Returns the same shape.

        Flatten the tokens; score them with sigmoid(router(x)) in float32; choose
        experts with route() (pass expert_bias when balance is "bias", zeros
        otherwise); send each expert only the tokens that chose it and add its output,
        times the gate weight, to those tokens; add every shared expert's output for
        all tokens. Run an expert with run_expert(expert, tokens, cfg.pad_to) rather
        than expert(tokens): same result, faster on MPS. Store last_indices, last_load
        and aux_loss as the class docstring says.
        """
        # BEGIN SOLUTION
        cfg = self.cfg
        flat = x.reshape(-1, cfg.dim)
        scores = torch.sigmoid(self.router(flat).float())
        bias = self.expert_bias if cfg.balance == "bias" else torch.zeros_like(self.expert_bias)
        indices, weights = route(scores, bias, cfg.top_k)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(indices == e)
            if token.numel() == 0:
                continue
            gate = weights[token, slot].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, token, gate * run_expert(expert, flat[token], cfg.pad_to))
        for expert in self.shared:
            out = out + expert(flat)

        self.last_indices = indices.detach()
        self.last_load = expert_load(self.last_indices, cfg.n_experts)
        aux_scores = scores if cfg.balance == "aux" else scores.detach()
        self.aux_loss = load_balancing_loss(aux_scores, indices, cfg.top_k)
        return out.reshape(x.shape)
        # END SOLUTION

    def update_bias(self) -> None:
        """After an optimizer step: move expert_bias towards balance, if balance is "bias"."""
        if self.cfg.balance == "bias" and self.last_load is not None:
            update_bias(self.expert_bias, self.last_load, self.cfg.bias_rate)
