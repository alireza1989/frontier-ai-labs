# Starter version of solution/attention.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 3: four attention variants with a KV cache, built from scratch in PyTorch.

Every variant takes x of shape (batch, tokens, d_model) and a Cache (or None), and
returns the output and the updated cache. Feeding a sequence in one call, in chunks or
one token at a time gives the same output; keeping that true is the cache's whole job.

- MHA: every head has its own keys and values. Caches 2 x n_heads x head_dim numbers
  per token.
- GQA: groups of query heads share one key/value head. Caches 2 x n_kv_heads x head_dim.
- MLA: caches one small latent vector per token, plus a small rotary key, and rebuilds
  each head's key and value from them. With weight absorption it never rebuilds them:
  the up-projections are folded into the query and output weights.
- Sliding window: MHA that looks back at most `window` tokens, so its cache stops
  growing at `window` tokens.

Each module also has `mha_weights()`, which returns per-head weights for plain MHA that
compute exactly the same function. `mha_reference()` runs those through the simplest
attention there is, with no cache, so every variant is checked against one reference.

Layout: per-head tensors are (batch, heads, tokens, features).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn


def rope(x: Tensor, pos: Tensor, base: float = 10000.0) -> Tensor:
    """Rotary position embedding: rotate pairs of features by angles that grow with position.

    x: (..., tokens, d) with d even; pos: (tokens,) absolute positions. Feature i is
    paired with feature i + d/2 (the "rotate half" layout Llama and Qwen use). After
    rotation, q . k depends only on how far apart the two tokens are.
    """
    d = x.shape[-1]
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = pos.to(torch.float32)[:, None] * inv_freq[None, :]  # (tokens, d/2)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def partial_rope(x: Tensor, pos: Tensor, rope_dim: int) -> Tensor:
    """Apply RoPE to the last `rope_dim` features of x and leave the rest alone."""
    if rope_dim == 0:
        return x
    if rope_dim == x.shape[-1]:
        return rope(x, pos)
    return torch.cat([x[..., :-rope_dim], rope(x[..., -rope_dim:], pos)], dim=-1)


def attention_mask(q_pos: Tensor, k_pos: Tensor, window: int | None = None) -> Tensor:
    """Boolean (queries, keys) mask, True where the query may look at the key.

    A query may look at keys at its own position or earlier (causal). With a window, it
    may also look back at most `window - 1` positions, so it sees `window` keys
    including itself.
    """
    raise NotImplementedError("TODO: write attention_mask, see its docstring")


def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    """Scaled dot-product attention: softmax(q k^T / sqrt(d) + mask) v.

    q: (B, H, Tq, d), k: (B, H, Tk, d), v: (B, H, Tk, dv), mask: (Tq, Tk), True = allowed.
    Masked-out scores become -inf, so they get zero weight after the softmax.
    """
    raise NotImplementedError("TODO: write attend, see its docstring")


@dataclass
class MHAWeights:
    """Per-head weights of plain multi-head attention.

    wq, wk: (heads, d_model, qk_dim). wv: (heads, d_model, v_dim). wo: (heads, v_dim,
    d_model). RoPE is applied to the last `rope_dim` features of every query and key head.
    """

    wq: Tensor
    wk: Tensor
    wv: Tensor
    wo: Tensor
    rope_dim: int


def mha_reference(x: Tensor, w: MHAWeights, window: int | None = None) -> Tensor:
    """Plain causal multi-head attention over a whole sequence, with no cache.

    For each head h: q = x wq[h], k = x wk[h], v = x wv[h]; apply RoPE to q and k; attend
    with the causal (and optional window) mask; then sum the heads' outputs through wo[h].
    x: (B, T, d_model). Returns (B, T, d_model).
    """
    raise NotImplementedError("TODO: write mha_reference, see its docstring")


@dataclass
class Cache:
    """What one attention layer keeps between calls.

    `tensors` holds the cached tensors by name, `pos` the number of tokens seen so far
    (which is also the position of the next token).
    """

    tensors: dict[str, Tensor] = field(default_factory=dict)
    pos: int = 0

    def append(self, name: str, new: Tensor, dim: int) -> Tensor:
        """Add `new` to the end of the named tensor along `dim`, and return the result."""
        old = self.tensors.get(name)
        self.tensors[name] = new if old is None else torch.cat([old, new], dim=dim)
        return self.tensors[name]

    def nbytes(self) -> int:
        """Bytes held by the cached tensors."""
        return sum(t.numel() * t.element_size() for t in self.tensors.values())

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: tuple(t.shape) for name, t in self.tensors.items()}


def _per_head(weight: Tensor, heads: int) -> Tensor:
    """Turn an nn.Linear weight (heads * d, d_model) into per-head (heads, d_model, d)."""
    return weight.view(heads, -1, weight.shape[1]).transpose(1, 2)


def _per_head_out(weight: Tensor, heads: int) -> Tensor:
    """Turn an output nn.Linear weight (d_model, heads * d) into per-head (heads, d, d_model)."""
    return weight.view(weight.shape[0], heads, -1).permute(1, 2, 0)


class GQA(nn.Module):
    """Grouped-query attention with a KV cache.

    `n_heads` query heads share `n_kv_heads` key/value heads: query head h uses KV head
    h // (n_heads // n_kv_heads). With n_kv_heads == n_heads this is plain MHA. With a
    `window`, each token attends only to the last `window` tokens and the cache keeps only
    those.

    The cache holds keys after RoPE: "k" and "v", each (B, n_kv_heads, tokens, head_dim).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        window: int | None = None,
    ):
        super().__init__()
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        self.n_heads, self.n_kv_heads, self.head_dim, self.window = (
            n_heads,
            n_kv_heads,
            head_dim,
            window,
        )
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def forward(self, x: Tensor, cache: Cache | None = None) -> tuple[Tensor, Cache]:
        """Attend from the new tokens in x to every cached token and to each other.

        Steps: project x to q, k, v; apply RoPE at the new tokens' absolute positions;
        append k and v to the cache; repeat each KV head for its group of query heads;
        attend with the causal (and window) mask; project the heads back to d_model. With
        a window, trim the cache to its last `window` tokens afterwards.
        """
        cache = cache if cache is not None else Cache()
        raise NotImplementedError("TODO: write GQA.forward, see its docstring")

    def mha_weights(self) -> MHAWeights:
        """Per-head MHA weights that compute the same function.

        Each query head gets its own copy of the key and value weights of the KV head its
        group shares.
        """
        raise NotImplementedError("TODO: write GQA.mha_weights, see its docstring")


class MHA(GQA):
    """Multi-head attention: every query head has its own key and value head."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__(d_model, n_heads, n_heads, head_dim)


class SlidingWindow(GQA):
    """MHA where each token attends only to the last `window` tokens, itself included.

    Mistral and gpt-oss use this in some or all of their layers. The cache never holds
    more than `window` tokens.
    """

    def __init__(self, d_model: int, n_heads: int, head_dim: int, window: int):
        super().__init__(d_model, n_heads, n_heads, head_dim, window=window)


class MLA(nn.Module):
    """Multi-head latent attention (DeepSeek-V2 and V3) with decoupled RoPE.

    Per token, the cache holds:
    - "c_kv" = x W_DKV, a latent of `kv_rank` numbers, and
    - "k_rope" = RoPE(x W_KR), a rotary key of `rope_dim` numbers,
    both shared by every head. Head h's key is [c_kv W_UK[h], k_rope] and its value is
    c_kv W_UV[h].

    Weight absorption. The score of head h is q_nope . (W_UK[h] c) = (W_UK[h]^T q_nope) . c,
    and its output W_O[h] (sum_s a_s W_UV[h] c_s) = (W_O[h] W_UV[h]) (sum_s a_s c_s). So
    the query can be mapped into latent space once, attention can run directly over the
    cached latents, and the result can leave through W_O[h] W_UV[h]. Per-head keys and
    values are never built. RoPE can't be folded in this way, because its rotation
    depends on the position, which is why the rotary part is a separate, small key.

    DeepSeek also passes the queries through a low-rank bottleneck (q_lora_rank). That
    saves memory in training and doesn't change the cache, so it is left out here.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        nope_dim: int,
        rope_dim: int,
        v_dim: int,
        kv_rank: int,
    ):
        super().__init__()
        self.n_heads, self.nope_dim, self.rope_dim, self.v_dim, self.kv_rank = (
            n_heads,
            nope_dim,
            rope_dim,
            v_dim,
            kv_rank,
        )
        self.wq = nn.Linear(d_model, n_heads * (nope_dim + rope_dim), bias=False)
        self.w_dkv = nn.Linear(d_model, kv_rank, bias=False)  # down to the latent
        self.w_kr = nn.Linear(d_model, rope_dim, bias=False)  # the shared rotary key
        scale = 1 / math.sqrt(kv_rank)
        self.w_uk = nn.Parameter(torch.randn(n_heads, nope_dim, kv_rank) * scale)  # latent -> key
        self.w_uv = nn.Parameter(torch.randn(n_heads, v_dim, kv_rank) * scale)  # latent -> value
        self.wo = nn.Linear(n_heads * v_dim, d_model, bias=False)

    def absorbed_weights(self) -> tuple[Tensor, Tensor]:
        """(q_to_latent, latent_to_out): W_UK folded into the query weights, W_UV into W_O.

        q_to_latent[h] = W_UK[h]^T Wq_nope[h], shape (heads, kv_rank, d_model).
        latent_to_out[h] = W_O[h] W_UV[h], shape (heads, d_model, kv_rank).
        A server computes these once, when it loads the model.
        """
        raise NotImplementedError("TODO: write MLA.absorbed_weights, see its docstring")

    def forward(
        self, x: Tensor, cache: Cache | None = None, absorb: bool = True
    ) -> tuple[Tensor, Cache]:
        """Cache the new tokens' latents and rotary keys, then attend.

        In the einsum strings: d = d_model, r = kv_rank (latent), n = nope features,
        e = rotary features, v = value features, h = heads, t = new tokens, s = cached tokens.

        With absorb=True, score the latents directly with absorbed queries and map the
        attended latent out through the absorbed output weights. With absorb=False, rebuild
        every head's keys and values from the cached latents and run ordinary attention.
        Both give the same output. The scale is 1/sqrt(nope_dim + rope_dim) either way.
        """
        cache = cache if cache is not None else Cache()
        raise NotImplementedError("TODO: write MLA.forward, see its docstring")

    def mha_weights(self) -> MHAWeights:
        """Per-head MHA weights that compute the same function.

        Head h's key weights are [W_DKV W_UK[h]^T, W_KR] (the rotary part is the same for
        every head), its value weights W_DKV W_UV[h]^T, and RoPE applies only to the last
        rope_dim features.
        """
        raise NotImplementedError("TODO: write MLA.mha_weights, see its docstring")
