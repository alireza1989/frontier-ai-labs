"""Three ways to compute causal attention, and what each must hold in memory (steps 8 and 9).

Shapes follow Qwen3-8B's attention: 32 query heads and 8 key/value heads (grouped-query
attention: each K/V head serves 4 query heads), head_dim 128, bf16.

- naive: compute the full score matrix S = Q K^T / sqrt(d) for every head, mask the upper
  triangle, softmax it, multiply by V. S and softmax(S) each hold heads x T x T numbers,
  so memory grows with the square of the length T.
- PyTorch SDPA: torch.nn.functional.scaled_dot_product_attention, which picks a fused kernel.
  In torch 2.16 on an H100 with cuDNN newer than 9.15 the first choice is cuDNN's attention,
  then FlashAttention-2 (built into PyTorch), then memory-efficient, then plain math
  (priority_order in aten/src/ATen/native/transformers/cuda/sdp_utils.cpp at v2.16.0:
  https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp).
  Step 8 times the default choice and, separately, the FlashAttention-2 backend forced with
  torch.nn.attention.sdpa_kernel.
- FlashAttention from Dao-AILab: flash-attn-4 (`flash_attn.cute.flash_attn_func`), written in
  CuTe DSL, with kernels for SM 8.x, 9.x (H100) and 10.x
  (flash_attn/cute/interface.py in the 4.0.0b45 wheel). It takes (batch, T, heads, d) tensors
  and returns (out, lse).

The fused kernels never build S in GPU memory: they keep a tile of it in on-chip memory,
so the extra memory they need is the output and one number per row (the log-sum-exp).
"""

from __future__ import annotations

import math

import torch

HEADS, KV_HEADS, HEAD_DIM = 32, 8, 128


def make_qkv(
    batch: int,
    length: int,
    device,
    heads=HEADS,
    kv_heads=KV_HEADS,
    dim=HEAD_DIM,
    dtype=torch.bfloat16,
    seed: int = 0,
):
    """q (batch, heads, T, d), k and v (batch, kv_heads, T, d), normal random numbers."""
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(batch, heads, length, dim, generator=g, device=device, dtype=dtype)
    k = torch.randn(batch, kv_heads, length, dim, generator=g, device=device, dtype=dtype)
    v = torch.randn(batch, kv_heads, length, dim, generator=g, device=device, dtype=dtype)
    return q, k, v


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention that materialises the full (batch, heads, T, T) score matrix.

    q is (batch, heads, T, d); k and v (batch, kv_heads, T, d). Query head h uses K/V head
    h // (heads / kv_heads): view q as (batch, kv_heads, group, T, d) so the matmul
    broadcasts over the group without copying k. Scale by 1/sqrt(d), set scores above the
    diagonal to -inf, softmax over the last dimension (in q's dtype; PyTorch accumulates in
    float32 inside the kernel), multiply by v.
    """
    # BEGIN SOLUTION
    b, h, t, d = q.shape
    kv = k.shape[1]
    qg = q.view(b, kv, h // kv, t, d)
    scores = qg @ k[:, :, None].transpose(-1, -2)  # (b, kv, group, t, t)
    scores.mul_(1.0 / math.sqrt(d))
    mask = torch.ones(t, t, dtype=torch.bool, device=q.device).triu_(1)
    scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    del scores
    out = probs @ v[:, :, None]
    return out.view(b, h, t, d)
    # END SOLUTION


def sdpa(q, k, v) -> torch.Tensor:
    """PyTorch's fused attention, whichever backend it picks."""
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True
    )


def sdpa_flash(q, k, v) -> torch.Tensor:
    """PyTorch's built-in FlashAttention-2 backend, forced. Raises if it can't run."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return sdpa(q, k, v)


def flash_attn4(q, k, v) -> torch.Tensor:
    """Dao-AILab's FlashAttention (flash-attn-4, CuTe DSL). It wants (batch, T, heads, d)."""
    from flash_attn.cute import flash_attn_func

    out, _ = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
    return out.transpose(1, 2)


def causal_flops(batch: int, heads: int, length: int, dim: int) -> float:
    """FLOPs of causal attention's two matmuls: 4 x d per (query, key) pair, and a causal
    mask leaves T (T + 1) / 2 pairs per head."""
    return 4.0 * batch * heads * dim * length * (length + 1) / 2


def naive_score_bytes(batch: int, heads: int, length: int, bytes_per_number: int = 2) -> int:
    """Bytes of one full score matrix: batch x heads x T x T numbers. The naive version holds
    two at once (the scores and their softmax) at its peak."""
    return batch * heads * length * length * bytes_per_number


def close_enough(got: torch.Tensor, want32: torch.Tensor, baseline32: torch.Tensor) -> dict:
    """The check FlashAttention's own tests use (tests/test_flash_attn.py at v2.8.3.post2,
    https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/tests/test_flash_attn.py):
    a kernel's largest error against a float32
    reference may be at most twice the error of plain PyTorch math in bf16 on the same inputs
    (plus 1e-4); `baseline32` is that bf16 result (naive_attention's output). PyTorch's own
    math backend can't be the baseline, because it does its arithmetic in float32 even for
    bf16 inputs (_scaled_dot_product_attention_math in
    https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/transformers/attention.cpp).
    A fixed tolerance doesn't work for attention: outputs of rows that average many keys are
    close to zero, where any rounding is large relative to the value.
    """
    error = (got.float() - want32).abs().max().item()
    allowed = 2 * (baseline32.float() - want32).abs().max().item() + 1e-4
    return {"max_abs_error": error, "allowed": allowed, "ok": error <= allowed}


def is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()
