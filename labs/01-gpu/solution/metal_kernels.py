"""Fused RMSNorm and SwiGLU as custom Metal kernels, written through `mx.fast.metal_kernel`.

RMSNorm turns a row x of D numbers into  x / sqrt(mean(x^2) + eps) * w.  SwiGLU turns
two vectors into  silu(gate) * up,  with silu(g) = g / (1 + exp(-g)).  Both are cheap
in arithmetic and expensive in memory traffic, which is why fusing them matters: done as
separate operations, every intermediate result is written to memory and read back.
Fused, each input is read once and the output is written once, so the least memory
traffic possible is

    RMSNorm   read x, write out          2 * n * 2 bytes for n bf16 values
    SwiGLU    read gate and up, write    3 * n * 2 bytes for n bf16 values

and the time is that many bytes divided by the memory bandwidth, however fast the
arithmetic is.

`mx.fast.metal_kernel` takes the body of a Metal function as a string and generates the
signature from the names you give. In the body, the inputs and outputs are pointers
named as in `input_names` and `output_names`; the template values (`T`, `D`, ...) are
compile-time constants; and the thread's position comes from names such as
`thread_position_in_grid` that you only have to use. MLX is lazy: nothing runs until
`mx.eval`.
"""

from __future__ import annotations

import functools

import mlx.core as mx
from mlx import nn

# Helpers for loading V values (1, 2 or 4) from memory in one go. A 16-byte load moves 8
# bf16 values at once, so a thread that reads 4 of them (8 bytes) needs fewer memory
# instructions than one that reads them one by one.
HEADER = """
template <typename T, int V> struct VecOf { using type = vec<T, V>; };
template <typename T> struct VecOf<T, 1> { using type = T; };
template <int V> struct FloatVec { using type = vec<float, V>; };
template <> struct FloatVec<1> { using type = float; };
inline float sum_of_squares(float v) { return v * v; }
inline float sum_of_squares(float2 v) { return dot(v, v); }
inline float sum_of_squares(float4 v) { return dot(v, v); }
"""


def rmsnorm_kernel_source() -> str:
    """The Metal body of the fused RMSNorm kernel.

    Names it can use: inputs `x` (rows x D), `w` (D) and `eps` (one float32); output
    `out` (rows x D). Template values: `T` (the dtype), `D` (row length), `TG` (threads
    per threadgroup) and `V` (values each thread loads at once). The grid has one
    threadgroup per row, so `threadgroup_position_in_grid.x` is the row.

    The plan: each thread loads `D / (TG * V)` pieces of its row into registers (thread
    t takes piece t, then t + TG, and so on, so neighbouring threads read neighbouring
    memory) and adds up their squares. `simd_sum` adds those sums across the 32 threads
    of a SIMD group; the SIMD groups write theirs to `threadgroup` memory and every
    thread adds the few partial sums up after a `threadgroup_barrier`. Then each thread
    scales the values it still holds in registers and writes them. So x is read once.

    To match `mx.fast.rms_norm` to the last bit, round `x * rsqrt(mean + eps)` to `T`
    first and only then multiply by the weight, as MLX's own kernel does. Work in float32
    in between, and round to `T` only when you store.
    """
    # BEGIN SOLUTION
    return """
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd = simdgroup_index_in_threadgroup;
        using VT = typename VecOf<T, V>::type;
        using FT = typename FloatVec<V>::type;
        constexpr int PER = D / (TG * V);

        device const VT* x_row = (device const VT*)(x + row * D);
        device const VT* w_row = (device const VT*)w;
        device VT* out_row = (device VT*)(out + row * D);

        FT held[PER];
        float sum_sq = 0.0f;
        for (int i = 0; i < PER; i++) {
            FT value = static_cast<FT>(x_row[i * TG + lid]);
            held[i] = value;
            sum_sq += sum_of_squares(value);
        }

        threadgroup float partial[32];
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) {
            partial[simd] = sum_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            total += partial[s];
        }
        float scale = metal::rsqrt(total / D + eps[0]);

        for (int i = 0; i < PER; i++) {
            VT normed = static_cast<VT>(held[i] * scale);
            FT weight = static_cast<FT>(w_row[i * TG + lid]);
            out_row[i * TG + lid] = static_cast<VT>(static_cast<FT>(normed) * weight);
        }
    """
    # END SOLUTION


def swiglu_kernel_source() -> str:
    """The Metal body of the fused SwiGLU kernel: out = silu(gate) * up, elementwise.

    Names: inputs `gate` and `up`, output `out`, all the same length. Template values:
    `T` (the dtype) and `V` (values each thread handles). Thread `i` handles values
    `i * V` to `i * V + V - 1`, so load them as `device const VT*` with
    `using VT = typename VecOf<T, V>::type;`, compute in float32, and round to `T` only
    when storing.
    """
    # BEGIN SOLUTION
    return """
        using VT = typename VecOf<T, V>::type;
        using FT = typename FloatVec<V>::type;
        uint i = thread_position_in_grid.x;
        FT g = static_cast<FT>(((device const VT*)gate)[i]);
        FT u = static_cast<FT>(((device const VT*)up)[i]);
        ((device VT*)out)[i] = static_cast<VT>(g / (1.0f + metal::exp(-g)) * u);
    """
    # END SOLUTION


@functools.cache
def _rmsnorm_kernel():
    return mx.fast.metal_kernel(
        name="fused_rmsnorm",
        input_names=["x", "w", "eps"],
        output_names=["out"],
        source=rmsnorm_kernel_source(),
        header=HEADER,
    )


@functools.cache
def _swiglu_kernel():
    return mx.fast.metal_kernel(
        name="fused_swiglu",
        input_names=["gate", "up"],
        output_names=["out"],
        source=swiglu_kernel_source(),
        header=HEADER,
    )


@functools.cache
def _copy_kernel():
    """A plain copy, 16 bytes per thread: the least a kernel can do with memory.

    Step 4 uses it as a ceiling. Its bandwidth is what reading and writing the same number
    of bytes costs when there is no arithmetic and nothing else to wait for. Not part of
    the lab to write.
    """
    return mx.fast.metal_kernel(
        name="plain_copy",
        input_names=["x"],
        output_names=["out"],
        source="uint i = thread_position_in_grid.x;"
        " ((device uint4*)out)[i] = ((device const uint4*)x)[i];",
    )


@functools.cache
def _eps_array(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


def threads_for(d: int, vec: int) -> int:
    """The largest threadgroup size (a multiple of 32, at most 256) that splits a row of
    `d` values evenly into pieces of `vec`."""
    for threads in (256, 128, 64, 32):
        if d % (threads * vec) == 0:
            return threads
    raise ValueError(f"a row of {d} values can't be split into pieces of {vec} per thread")


def rmsnorm(x: mx.array, weight: mx.array, eps: float = 1e-5, vec: int = 4) -> mx.array:
    """Fused RMSNorm over the last axis of a 2D array, one threadgroup per row.

    `vec` is how many values each thread loads at once (1, 2 or 4).
    """
    rows, d = x.shape
    threads = threads_for(d, vec)
    (out,) = _rmsnorm_kernel()(
        inputs=[x, weight, _eps_array(eps)],
        template=[("T", x.dtype), ("D", d), ("TG", threads), ("V", vec)],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


def swiglu(gate: mx.array, up: mx.array, vec: int = 4) -> mx.array:
    """Fused SwiGLU, silu(gate) * up, for two arrays of the same shape."""
    n = gate.size
    if n % vec:
        raise ValueError(f"{n} values can't be split into pieces of {vec} per thread")
    (out,) = _swiglu_kernel()(
        inputs=[gate, up],
        template=[("T", gate.dtype), ("V", vec)],
        grid=(n // vec, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )
    return out


def copy(x: mx.array) -> mx.array:
    """Copy `x` (any dtype, a whole number of 16-byte pieces) with the plain copy kernel."""
    nbytes = x.size * x.itemsize
    if nbytes % 16:
        raise ValueError(
            "copy moves 16 bytes per thread; the array's size must be a multiple of 16"
        )
    (out,) = _copy_kernel()(
        inputs=[x],
        grid=(nbytes // 16, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


def rmsnorm_unfused(x: mx.array, weight: mx.array, eps: float = 1e-5) -> mx.array:
    """RMSNorm written as separate MLX operations, with float32 inside.

    Run one after another, each is its own kernel: the cast, the square, the mean, the
    add, the rsqrt, the multiplies and the cast back each read and write a whole array.
    """
    x32 = x.astype(mx.float32)
    scale = mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + eps)
    return ((x32 * scale).astype(x.dtype) * weight).astype(x.dtype)


def swiglu_unfused(gate: mx.array, up: mx.array) -> mx.array:
    """silu(gate) * up as two MLX operations: the silu is written to memory, then read back."""
    return nn.silu(gate) * up


def ulp_bf16(reference: mx.array) -> mx.array:
    """The size of one bfloat16 step at each value of `reference` (a float32 array).

    bfloat16 keeps 8 significant bits, so for a value in [2^e, 2^(e+1)) neighbouring
    bfloat16 numbers are 2^(e-7) apart. A magnitude below 2^-100 is treated as 2^-100
    (step 2^-107), so that an exact zero in both arrays is an error of 0, not 0/0 (a much
    smaller step would underflow float32).
    """
    magnitude = mx.maximum(mx.abs(reference), mx.array(2.0**-100, dtype=mx.float32))
    return mx.power(2.0, mx.floor(mx.log2(magnitude)) - 7)


def max_ulp_error(result: mx.array, reference: mx.array) -> float:
    """The largest |result - reference|, in bfloat16 steps at the reference value.

    Round-to-nearest is within half a step of the exact value. Two different ways of
    computing the same thing, each rounded to bfloat16 at a different point, can differ
    by a step or two.
    """
    result, reference = result.astype(mx.float32), reference.astype(mx.float32)
    return float(mx.max(mx.abs(result - reference) / ulp_bf16(reference)).item())
