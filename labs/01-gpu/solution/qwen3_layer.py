"""One Qwen3 decoder layer in plain PyTorch, with random weights, for step 6 to measure.

The layer follows Qwen3's modeling code in transformers (RMSNorm before attention and before
the MLP, RMSNorm on each head of Q and K before RoPE, grouped-query attention, a SwiGLU MLP,
two residual adds). Two things differ, both the way serving engines such as vLLM do it:
Q, K and V come from one fused matrix multiply, and so do the MLP's gate and up. Timing does
not depend on the weights' values, so the weights are random and nothing is downloaded.

Each op runs inside `region(name)` with the names in roofline.OPS, so a profiler can put
its kernels next to the op's roofline prediction. `region` does nothing unless tracing is
on (TRACE), so plain timing runs without the extra calls.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .roofline import Case, Shape

# "record": label regions for torch.profiler. "nvtx": push NVTX ranges for Nsight Systems.
TRACE: set[str] = set()


@contextmanager
def region(name: str):
    nvtx = "nvtx" in TRACE
    if nvtx:
        torch.cuda.nvtx.range_push(name)
    try:
        if "record" in TRACE:
            with torch.profiler.record_function(name):
                yield
        else:
            yield
    finally:
        if nvtx:
            torch.cuda.nvtx.range_pop()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3's RMSNorm: in float32, x / sqrt(mean(x^2) + eps), back to x's dtype, times weight.

    Written as plain PyTorch ops, the way transformers writes it, so eager mode runs it as
    several kernels.
    """
    # BEGIN SOLUTION
    xf = x.float()
    variance = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(variance + eps)).to(x.dtype)
    # END SOLUTION


def rope_tables(shape: Shape, positions: torch.Tensor, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin for RoPE at `positions`, each (len(positions), head_dim), in `dtype`.

    The model computes these once per forward pass and shares them across its 36 layers, so
    step 6 makes them outside the timed layer.
    """
    d = shape.head_dim
    inv_freq = 1.0 / (
        shape.rope_theta ** (torch.arange(0, d, 2, device=positions.device).float() / d)
    )
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of x's last dimension: x * cos + rotate_half(x) * sin.

    x is (batch, seq, heads, head_dim); cos and sin are (seq, head_dim). rotate_half swaps
    the two halves of the last dimension and negates the new first half.
    """
    # BEGIN SOLUTION
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]
    # END SOLUTION


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    """Grouped-query attention with PyTorch's scaled_dot_product_attention.

    q is (batch, heads, new, head_dim); k and v are (batch, kv_heads, context, head_dim)
    with fewer heads, each shared by heads / kv_heads query heads (enable_gqa).
    """
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)


class Qwen3Layer:
    """Random bf16 weights for one layer, and its forward pass with a KV cache."""

    def __init__(self, shape: Shape, device, dtype=torch.bfloat16, seed: int = 0):
        self.shape, self.device, self.dtype = shape, torch.device(device), dtype
        g = torch.Generator(device=self.device).manual_seed(seed)

        def weight(*size, std=0.02):
            return torch.randn(*size, generator=g, device=self.device, dtype=dtype) * std

        def norm_weight(n):
            return 1.0 + weight(n, std=0.1)

        s = shape
        self.input_norm = norm_weight(s.hidden)
        self.w_qkv = weight(s.q_dim + 2 * s.kv_dim, s.hidden)  # (out, in), as nn.Linear stores it
        self.q_norm = norm_weight(s.head_dim)
        self.k_norm = norm_weight(s.head_dim)
        self.w_o = weight(s.hidden, s.q_dim)
        self.post_norm = norm_weight(s.hidden)
        self.w_gate_up = weight(2 * s.intermediate, s.hidden)
        self.w_down = weight(s.hidden, s.intermediate)

    def empty_cache(self, batch: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        size = (batch, self.shape.kv_heads, length, self.shape.head_dim)
        return (
            torch.zeros(size, device=self.device, dtype=self.dtype),
            torch.zeros(size, device=self.device, dtype=self.dtype),
        )

    def forward(self, x, k_cache, v_cache, start: int, cos, sin) -> torch.Tensor:
        """One layer over x (batch, new, hidden), new tokens at positions start..start+new-1.

        The new K and V go into k_cache and v_cache (batch, kv_heads, length, head_dim) at
        those positions, and attention reads positions 0..start+new-1. Either start is 0
        (prefill, causal) or new is 1 (decode: the one query sees every cached token).
        cos and sin are rope_tables() for the new positions. Returns the layer's output,
        the same shape as x.
        """
        s = self.shape
        batch, new, _ = x.shape
        if start != 0 and new != 1:
            raise ValueError("either prefill from position 0 or decode one token at a time")
        with region("layer"):
            # BEGIN SOLUTION
            with region("input_norm"):
                h = rms_norm(x, self.input_norm, s.eps)
            with region("qkv_proj"):
                qkv = F.linear(h, self.w_qkv)
            q, k, v = qkv.split([s.q_dim, s.kv_dim, s.kv_dim], dim=-1)
            q = q.view(batch, new, s.heads, s.head_dim)
            k = k.view(batch, new, s.kv_heads, s.head_dim)
            v = v.view(batch, new, s.kv_heads, s.head_dim)
            with region("qk_norm"):
                q = rms_norm(q, self.q_norm, s.eps)
                k = rms_norm(k, self.k_norm, s.eps)
            with region("rope"):
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            end = start + new
            with region("kv_write"):
                k_cache[:, :, start:end] = k.transpose(1, 2)
                v_cache[:, :, start:end] = v.transpose(1, 2)
            with region("attention"):
                o = attention(
                    q.transpose(1, 2), k_cache[:, :, :end], v_cache[:, :, :end], causal=new > 1
                )
            o = o.transpose(1, 2).reshape(batch, new, s.q_dim)
            with region("o_proj"):
                o = F.linear(o, self.w_o)
            with region("residual_add"):
                x = x + o
            with region("post_norm"):
                h = rms_norm(x, self.post_norm, s.eps)
            with region("gate_up_proj"):
                gate_up = F.linear(h, self.w_gate_up)
            with region("silu_mul"):
                gate, up = gate_up.chunk(2, dim=-1)
                a = F.silu(gate) * up
            with region("down_proj"):
                d = F.linear(a, self.w_down)
            with region("residual_add_2"):
                out = x + d
            return out
            # END SOLUTION


def case_inputs(layer: Qwen3Layer, case: Case, seed: int = 1) -> dict:
    """Inputs for one forward pass of `case`: x, a KV cache already holding `cached` random
    tokens per sequence, and the RoPE tables. Pass them as layer.forward(**inputs)."""
    s, dev, dt = layer.shape, layer.device, layer.dtype
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(case.batch, case.new, s.hidden, generator=g, device=dev, dtype=dt)
    k_cache, v_cache = layer.empty_cache(case.batch, case.context)
    if case.cached:
        k_cache[:, :, : case.cached].normal_(generator=g)
        v_cache[:, :, : case.cached].normal_(generator=g)
    positions = torch.arange(case.cached, case.context, device=dev)
    cos, sin = rope_tables(s, positions, dt)
    return {
        "x": x,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "start": case.cached,
        "cos": cos,
        "sin": sin,
    }
