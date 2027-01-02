"""Tier 2's three language models: full attention, a 3:1 Gated DeltaNet hybrid, and full
attention with an output gate. They share everything but the token mixer of each layer.

Each layer is pre-norm: x + mixer(norm(x)), then x + mlp(norm(x)), with RMSNorm, a SwiGLU MLP,
rotary position embeddings (RoPE) in the attention layers and the token embedding reused as the
output layer, as in Llama.

The Gated DeltaNet layer on a GPU is flash-linear-attention's `fla.layers.GatedDeltaNet`, with
its Triton kernels. `GatedDeltaNetRef` below is the same layer in plain PyTorch, with the same
parameter names, so the two load each other's weights. It computes the recurrence one token at
a time, which is far too slow to train on but runs anywhere: the CPU tests and the FLAB_SMALL
smoke run use it, and the timed run on the GPU checks that it gives the same output as
flash-linear-attention's layer.

Gated DeltaNet: Yang, Kautz and Hatamizadeh, https://arxiv.org/abs/2412.06464
Gated attention: Qiu et al., https://arxiv.org/abs/2505.06708
flash-linear-attention's layer (0.6.2):
https://github.com/fla-org/flash-linear-attention/blob/v0.6.2/fla/layers/gated_deltanet.py
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tier2 import ModelConfig, layer_types


def rope_tables(T: int, head_dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of shape (T, head_dim / 2): position t times each frequency."""
    freqs = theta ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.arange(T, device=device, dtype=torch.float32)[:, None] * freqs
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate queries or keys x of shape (batch, heads, T, head_dim) by their position.

    Split the last dimension into its first and second halves (x1, x2) and rotate each pair
    (x1[i], x2[i]) by the angle in cos[t, i], sin[t, i]: (x1 cos - x2 sin, x1 sin + x2 cos).
    Compute in float32 and return x's dtype. After this, the dot product of a query at
    position m and a key at position n depends on m - n only.
    """
    # BEGIN SOLUTION
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(x.dtype)
    # END SOLUTION


class Attention(nn.Module):
    """Causal multi-head attention with RoPE, optionally with the gated-attention output gate."""

    def __init__(self, d: int, n_head: int, theta: float, gated: bool = False):
        super().__init__()
        self.n_head, self.head_dim, self.theta, self.gated = n_head, d // n_head, theta, gated
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        # One gate value per head and per dimension: n_head * head_dim = d outputs.
        self.g_proj = nn.Linear(d, d, bias=False) if gated else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is (batch, T, d). Project to queries, keys and values, split them into heads of
        shape (batch, heads, T, head_dim), rotate queries and keys with apply_rope, and attend
        with F.scaled_dot_product_attention(..., is_causal=True).

        With the gate (self.gated), multiply the attention output, element by element, by
        sigmoid(self.g_proj(x)) (reshaped to the same heads) before putting the heads back
        together. Either way, finish with self.o_proj.
        """
        # BEGIN SOLUTION
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = rope_tables(T, self.head_dim, self.theta, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, heads, T, head_dim)
        y = y.transpose(1, 2).reshape(B, T, d)
        if self.gated:
            y = y * torch.sigmoid(self.g_proj(x))
        return self.o_proj(y)
        # END SOLUTION


def gated_delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """The gated delta rule, one token at a time. Returns the outputs, shape (B, T, H, V).

    q, k: (B, T, H, K), already L2-normalised. v: (B, T, H, V). g: (B, T, H), the log of the
    decay (g <= 0, so exp(g) is in (0, 1]). beta: (B, T, H), the write strength in (0, 1).

    Each head keeps a state S of shape (K, V), zero at the start. At each token t:
      1. decay the state: S = exp(g_t) * S
      2. read what the state holds for this key: v_old = k_t @ S          (shape V)
      3. write the difference, scaled by beta: S = S + beta_t * outer(k_t, v_t - v_old)
      4. output: o_t = (q_t / sqrt(K)) @ S
    With beta = 1 and no decay, step 3 overwrites whatever the state stored for key k_t with
    v_t; that is the "delta rule", and why the layer can recall a value given its key.
    Compute in float32 and return v's dtype.
    """
    # BEGIN SOLUTION
    B, T, H, K = q.shape
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q / math.sqrt(K)
    S = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        v_old = torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        S = S + beta[:, t, :, None, None] * k[:, t, :, :, None] * (v[:, t] - v_old)[:, :, None]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, dim=1).to(v.dtype)
    # END SOLUTION


class ShortConv(nn.Module):
    """A causal depthwise convolution over time with SiLU, like flash-linear-attention's
    ShortConvolution (its weight has the same name and shape, (channels, 1, kernel))."""

    def __init__(self, channels: int, kernel: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))  # nn.Conv1d's default

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, C)
        kernel = self.weight.shape[-1]
        y = F.conv1d(x.transpose(1, 2), self.weight, padding=kernel - 1, groups=x.shape[-1])
        return F.silu(y[..., : x.shape[1]].transpose(1, 2))


class GatedDeltaNetRef(nn.Module):
    """flash-linear-attention's GatedDeltaNet layer (use_gate=True, use_short_conv=True,
    conv_size=4), written out in plain PyTorch with the same parameter names.

    Per head: keys and queries go through a short convolution and SiLU, then L2 normalisation;
    values through a short convolution and SiLU. beta = sigmoid(b_proj(x)); the log decay is
    g = -exp(A_log) * softplus(a_proj(x) + dt_bias). The gated delta rule mixes them, and the
    output goes through an RMSNorm per head, times SiLU of g_proj(x), then o_proj.
    """

    def __init__(self, d: int, n_heads: int, head_dim: int, eps: float = 1e-5):
        super().__init__()
        self.n_heads, self.head_dim, self.eps = n_heads, head_dim, eps
        inner = n_heads * head_dim  # expand_v = 1: values as wide as keys
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.a_proj = nn.Linear(d, n_heads, bias=False)
        self.b_proj = nn.Linear(d, n_heads, bias=False)
        self.g_proj = nn.Linear(d, inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)
        self.q_conv1d, self.k_conv1d, self.v_conv1d = (ShortConv(inner) for _ in range(3))
        self.o_norm = nn.Module()
        self.o_norm.weight = nn.Parameter(torch.ones(head_dim))
        # flash-linear-attention's initialisation of the decay parameters.
        self.A_log = nn.Parameter(torch.log(torch.empty(n_heads).uniform_(0, 16)))
        dt = torch.exp(torch.rand(n_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        dt = dt.clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse of softplus

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, K = self.n_heads, self.head_dim
        q = F.normalize(self.q_conv1d(self.q_proj(x)).view(B, T, H, K).float(), dim=-1)
        k = F.normalize(self.k_conv1d(self.k_proj(x)).view(B, T, H, K).float(), dim=-1)
        v = self.v_conv1d(self.v_proj(x)).view(B, T, H, K)
        beta = torch.sigmoid(self.b_proj(x).float())
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        o = gated_delta_rule(q, k, v.float(), g, beta)  # (B, T, H, K), float32
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps) * self.o_norm.weight
        o = o * F.silu(self.g_proj(x).view(B, T, H, K).float())
        return self.o_proj(o.reshape(B, T, H * K).to(x.dtype))


class GatedDeltaNetFLA(nn.Module):
    """flash-linear-attention's layer, with the forward returning only the output."""

    def __init__(self, d: int, n_heads: int, head_dim: int, layer_idx: int):
        super().__init__()
        from fla.layers import GatedDeltaNet  # needs Triton and a GPU

        self.layer = GatedDeltaNet(
            hidden_size=d,
            expand_v=1,
            head_dim=head_dim,
            num_heads=n_heads,
            mode="chunk",
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            layer_idx=layer_idx,
        )

    # torch.compile leaves this layer alone: its Triton kernels are already fused, and tracing
    # into them made compiling the hybrid take many minutes on the first try.
    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)[0]


class MLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, kind: str, gated: bool, backend: str, idx: int):
        super().__init__()
        d = cfg.d_model
        self.kind = kind
        self.norm1, self.norm2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        if kind == "attn":
            self.mixer = Attention(d, cfg.n_head, cfg.rope_theta, gated)
        elif backend == "fla":
            self.mixer = GatedDeltaNetFLA(d, cfg.gdn_heads, cfg.gdn_head_dim, idx)
        else:
            self.mixer = GatedDeltaNetRef(d, cfg.gdn_heads, cfg.gdn_head_dim)
        self.mlp = MLP(d, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class LM(nn.Module):
    """One arm. backend "fla" uses flash-linear-attention's Gated DeltaNet (GPU only), "torch"
    the reference; it matters only for the hybrid."""

    def __init__(self, cfg: ModelConfig, arm: str, backend: str = "torch"):
        super().__init__()
        self.cfg, self.arm, self.backend = cfg, arm, backend
        self.kinds = layer_types(arm, cfg.n_layer, cfg.attn_every)
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(
            Block(cfg, kind, arm == "gated", backend, i) for i, kind in enumerate(self.kinds)
        )
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.init_weights()

    def init_weights(self) -> None:
        """Normal(0, 0.02) for every linear and embedding weight, and 0.02 / sqrt(2 x layers)
        for the projections that write into the residual stream (GPT-2's rule, which
        flash-linear-attention's models also use). The decay parameters and convolutions keep
        flash-linear-attention's own initialisation."""
        for m in self.modules():
            if isinstance(m, nn.Linear | nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * self.cfg.n_layer))

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """The final normalised hidden states, (batch, T, d), for token ids (batch, T)."""
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.embed.weight.T

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy in nats per token, computed in float32."""
        logits = self.logits(self.hidden(idx))
        return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.reshape(-1))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self, T: int) -> float:
        """Training FLOPs per token, forward and backward: 6 per weight in the matrix multiplies
        (every parameter but the norms, the decay parameters and the embedding lookup; the
        output layer counts, since it is a matrix multiply), plus attention's scores and
        weighted sum, 6 * 2 * d * T / 2 per attention layer on average under the causal mask.
        Gated DeltaNet's recurrence itself is left out, so the hybrid's count is too low: a rough
        hand count puts the recurrence at about 4% of the hybrid's total at this width and
        context. The README compares the measured speeds instead."""
        matmul = sum(p.numel() for n, p in self.named_parameters() if p.dim() == 2)
        attn_layers = self.kinds.count("attn")
        return 6 * matmul + attn_layers * 6 * self.cfg.d_model * T
