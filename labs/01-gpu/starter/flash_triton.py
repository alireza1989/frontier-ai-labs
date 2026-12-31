# Starter version of solution/flash_triton.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""FlashAttention-2's forward pass in Triton, with a backward pass in PyTorch (step 9).

This is the part of Stanford CS336's assignment 2 that writes FlashAttention-2 in Triton
(https://github.com/stanford-cs336/assignment2-systems). The code is mine, not the
assignment's.

The forward kernel: each program owns BLOCK_Q query rows of one head. It walks over the
keys BLOCK_K at a time, computes that tile of scores in registers, and keeps for each row
the running maximum m_i, the running sum of exponentials l_i and the running output acc.
When a new tile raises the maximum, the old sum and output are rescaled by
exp(old m_i - new m_i)
("online softmax"). At the end, out = acc / l_i, and it stores L = m_i + log(l_i), the log of the
softmax's denominator, for the backward pass. The score matrix never goes to GPU memory.

With a causal mask, a program stops at its own diagonal: keys past its last query row are
masked for every row, so they are not loaded at all.

The backward pass recomputes the probabilities from L, P = exp(S - L), and applies the
FlashAttention-2 paper's formulas with plain PyTorch matmuls. It builds the full T x T
matrices per head, so unlike the forward pass it needs memory that grows with T^2.

Shapes: q (batch, heads, T, d); k and v (batch, kv_heads, T, d) with heads a multiple of
kv_heads (grouped-query attention). Triton has no macOS wheels, so this file imports only on
Linux; the tests run the kernel in interpreter mode on a CPU.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def flash_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    l_ptr,
    sqb,
    sqh,
    sqt,
    skb,
    skh,
    skt,
    svb,
    svh,
    svt,
    sob,
    soh,
    sot,
    heads,
    length,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """Program (query block, batch * heads + head): rows of out and L for one head.

    Load the Q block once. For each K/V block up to the end (or the diagonal, if CAUSAL):
    s = q k^T * scale in float32, mask keys past `length` (and above the diagonal) with
    -inf, update m_i, l_i and acc with the online softmax, and add p @ v (p cast to v's dtype,
    as FlashAttention does, so the matmul runs on tensor cores). Store acc / l_i and m_i + log(l_i).
    K/V head = head // GROUP.
    """
    raise NotImplementedError("TODO: write flash_fwd_kernel, see its docstring")


def flash_forward(
    q,
    k,
    v,
    causal: bool,
    block_q: int = 128,
    block_k: int = 64,
    num_warps: int = 8,
    num_stages: int = 3,
):
    """Run the kernel. Returns out (like q) and L (batch, heads, T) in float32.

    The defaults (blocks of 128 query rows by 64 keys, 8 warps, 3 stages) are my own pick,
    not tuned. Triton's fused attention tutorial autotunes over 64 or 128 by 32, 64 or 128,
    2 to 4 stages and 4 or 8 warps, and its filter for SM 9.x (H100) drops every block
    smaller than 128 x 128 with 8 warps, so it never runs this one; its fixed test config is
    128 x 64 with 2 stages and 4 warps (python/tutorials/06-fused-attention.py, lines 132 to
    151, https://github.com/triton-lang/triton/blob/v3.9.0/python/tutorials/06-fused-attention.py).
    """
    batch, heads, length, d = q.shape
    kv_heads = k.shape[1]
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    lse = torch.empty(batch, heads, length, device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(length, block_q), batch * heads)
    flash_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *out.stride()[:3],
        heads,
        length,
        1.0 / math.sqrt(d),
        GROUP=heads // kv_heads,
        D=d,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def flash_backward(q, k, v, out, lse, grad_out, causal: bool):
    """Gradients of q, k and v from the saved output and L, in float32 PyTorch.

    With S = q k^T * scale and P = exp(S - L) (the softmax, recomputed from L):
    dV = P^T dO;  dP = dO V^T;  D = rowsum(dO * O);  dS = P * (dP - D);
    dQ = dS K * scale;  dK = dS^T Q * scale. For grouped-query attention, K and V are
    repeated for each query head and their gradients summed back over the group.
    """
    raise NotImplementedError("TODO: write flash_backward, see its docstring")


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=False):
        out, lse = flash_forward(q, k, v, causal)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = flash_backward(q, k, v, out, lse, grad_out, ctx.causal)
        return dq, dk, dv, None


def flash_attention(q, k, v, causal: bool = True):
    """FlashAttention-2 with autograd: the Triton forward, the PyTorch backward."""
    return FlashAttention.apply(q, k, v, causal)
