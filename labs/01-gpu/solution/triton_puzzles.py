"""The 12 Triton Puzzles: kernels, reference functions and sizes.

Triton Puzzles (https://github.com/srush/Triton-Puzzles, by Sasha Rush, Apache-2.0) is a
notebook. Each puzzle gives a kernel with a TODO, a reference function ("spec") written
in PyTorch, and a call to the notebook's `test()` helper that makes random inputs, runs
the kernel over a grid and compares. The reference functions and the sizes below are the
notebook's (commit 4d794ab). The kernels are mine. The notebook's helper draws the
memory accesses with triton-viz, which this lab doesn't install, so `step2.py` has its
own few lines that do the same checking.

Triton runs these in interpreter mode (TRITON_INTERPRET=1): the kernel body is plain
Python on CPU tensors, one program at a time, so `print` works and nothing needs a GPU.
Triton ships no macOS wheels, so on a Mac this file can't be imported.

How to read a kernel: it runs once per program, and `tl.program_id(axis)` says which
block of the output this program owns. `tl.arange(0, B)` is the block's own positions,
and a mask turns off the positions past the end of the data.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

# Interpreter mode has to be on before triton is imported. step2.py also sets it.
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


# --- Puzzle 1: Constant Add ---------------------------------------------------------
def add_spec(x):
    return x + 10.0


@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    """z = x + 10. One program covers the whole vector: B0 is the same as N0."""
    # BEGIN SOLUTION
    offs = tl.arange(0, B0)
    mask = offs < N0
    x = tl.load(x_ptr + offs, mask)
    tl.store(z_ptr + offs, x + 10.0, mask)
    # END SOLUTION


# --- Puzzle 2: Constant Add Block ---------------------------------------------------
@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    """z = x + 10 again, but B0 is smaller than N0: each program owns one block."""
    pid = tl.program_id(0)
    # BEGIN SOLUTION
    offs = pid * B0 + tl.arange(0, B0)
    mask = offs < N0
    x = tl.load(x_ptr + offs, mask)
    tl.store(z_ptr + offs, x + 10.0, mask)
    # END SOLUTION


# --- Puzzle 3: Outer Vector Add -----------------------------------------------------
def add_vec_spec(x, y):
    return x[None, :] + y[:, None]


@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    """z[j, i] = x[i] + y[j]. One program, B0 = N0 and B1 = N1. z is N1 rows by N0 columns."""
    # BEGIN SOLUTION
    cols = tl.arange(0, B0)
    rows = tl.arange(0, B1)
    x = tl.load(x_ptr + cols, cols < N0)
    y = tl.load(y_ptr + rows, rows < N1)
    mask = (rows[:, None] < N1) & (cols[None, :] < N0)
    tl.store(z_ptr + rows[:, None] * N0 + cols[None, :], y[:, None] + x[None, :], mask)
    # END SOLUTION


# --- Puzzle 4: Outer Vector Add Block -----------------------------------------------
def add_vec_block_spec(x, y):
    return x[None, :] + y[:, None]


@triton.jit
def add_vec_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    """The same as puzzle 3 with blocks smaller than the vectors: a grid of programs."""
    pid_0 = tl.program_id(0)  # noqa: F841
    pid_1 = tl.program_id(1)  # noqa: F841
    # BEGIN SOLUTION
    cols = pid_0 * B0 + tl.arange(0, B0)
    rows = pid_1 * B1 + tl.arange(0, B1)
    x = tl.load(x_ptr + cols, cols < N0)
    y = tl.load(y_ptr + rows, rows < N1)
    mask = (rows[:, None] < N1) & (cols[None, :] < N0)
    tl.store(z_ptr + rows[:, None] * N0 + cols[None, :], y[:, None] + x[None, :], mask)
    # END SOLUTION


# --- Puzzle 5: Fused Outer Multiplication -------------------------------------------
def mul_relu_block_spec(x, y):
    return torch.relu(x[None, :] * y[:, None])


@triton.jit
def mul_relu_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    """z[j, i] = relu(x[i] * y[j]), multiply and relu in one pass over the memory."""
    pid_0 = tl.program_id(0)  # noqa: F841
    pid_1 = tl.program_id(1)  # noqa: F841
    # BEGIN SOLUTION
    cols = pid_0 * B0 + tl.arange(0, B0)
    rows = pid_1 * B1 + tl.arange(0, B1)
    x = tl.load(x_ptr + cols, cols < N0)
    y = tl.load(y_ptr + rows, rows < N1)
    mask = (rows[:, None] < N1) & (cols[None, :] < N0)
    z = tl.maximum(x[None, :] * y[:, None], 0.0)
    tl.store(z_ptr + rows[:, None] * N0 + cols[None, :], z, mask)
    # END SOLUTION


# --- Puzzle 6: Fused Outer Multiplication - Backwards -------------------------------
def mul_relu_block_back_spec(x, y, dz):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    z = torch.relu(x * y[:, None])
    z.backward(dz)
    return x.grad


@triton.jit
def mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    """dx for z = relu(x * y[:, None]): the gradient passes only where the relu was open.

    x and dz are N1 rows by N0 columns, y has one entry per row.
    """
    pid_0 = tl.program_id(0)  # noqa: F841
    pid_1 = tl.program_id(1)  # noqa: F841
    # BEGIN SOLUTION
    cols = pid_0 * B0 + tl.arange(0, B0)
    rows = pid_1 * B1 + tl.arange(0, B1)
    mask = (rows[:, None] < N1) & (cols[None, :] < N0)
    offs = rows[:, None] * N0 + cols[None, :]
    x = tl.load(x_ptr + offs, mask, other=0.0)
    y = tl.load(y_ptr + rows, rows < N1, other=0.0)
    dz = tl.load(dz_ptr + offs, mask, other=0.0)
    dx = tl.where(x * y[:, None] > 0, dz * y[:, None], 0.0)
    tl.store(dx_ptr + offs, dx, mask)
    # END SOLUTION


# --- Puzzle 7: Long Sum -------------------------------------------------------------
def sum_spec(x):
    return x.sum(1)


@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    """z[i] = sum over j of x[i, j]. Each row has T entries, read B1 at a time in a loop."""
    # BEGIN SOLUTION
    pid = tl.program_id(0)
    rows = pid * B0 + tl.arange(0, B0)
    total = tl.zeros([B0], dtype=tl.float32)
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        mask = (rows[:, None] < N0) & (cols[None, :] < T)
        x = tl.load(x_ptr + rows[:, None] * T + cols[None, :], mask, other=0.0)
        total += tl.sum(x, axis=1)
    tl.store(z_ptr + rows, total, rows < N0)
    # END SOLUTION


# --- Puzzle 8: Long Softmax ---------------------------------------------------------
def softmax_spec(x):
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    return x_exp / x_exp.sum(1, keepdim=True)


@triton.jit
def softmax_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    """Softmax of each length-T row of x, in numerically stable form, with exp2.

    Two loops over the row. The first keeps a running maximum m and a running sum l of
    exp(x - m); when the maximum grows, the old sum is scaled down by exp(old m - new m).
    The second loop writes exp(x - m) / l.
    """
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504
    # BEGIN SOLUTION
    rows = pid_0 * B0 + tl.arange(0, B0)
    m = tl.full([B0], float("-inf"), dtype=tl.float32)
    total = tl.zeros([B0], dtype=tl.float32)
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        mask = (rows[:, None] < N0) & (cols[None, :] < T)
        x = tl.load(x_ptr + rows[:, None] * T + cols[None, :], mask, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(x, axis=1))
        total = total * tl.exp2((m - m_new) * log2_e)
        total += tl.sum(tl.exp2((x - m_new[:, None]) * log2_e), axis=1)
        m = m_new
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        mask = (rows[:, None] < N0) & (cols[None, :] < T)
        x = tl.load(x_ptr + rows[:, None] * T + cols[None, :], mask, other=float("-inf"))
        z = tl.exp2((x - m[:, None]) * log2_e) / total[:, None]
        tl.store(z_ptr + rows[:, None] * T + cols[None, :], z, mask)
    # END SOLUTION


# --- Puzzle 9: Simple FlashAttention ------------------------------------------------
def flashatt_spec(q, k, v):
    x = q[:, None] * k[None, :]
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    soft = x_exp / x_exp.sum(1, keepdim=True)
    return (v[None, :] * soft).sum(1)


@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    """z[i] = sum over j of softmax_j(q[i] * k[j]) * v[j], without building the T x T matrix.

    This is FlashAttention with a head size of one. A program owns B0 queries and walks
    over the keys B0 at a time, keeping for each query a running maximum m, a running
    sum l of exp(score - m) and a running weighted sum acc of v. When a block raises the
    maximum, l and acc are scaled down by exp(old m - new m), as in puzzle 8.
    """
    # BEGIN SOLUTION
    log2_e = 1.44269504
    pid = tl.program_id(0)
    q_offs = pid * B0 + tl.arange(0, B0)
    q = tl.load(q_ptr + q_offs, q_offs < N0, other=0.0)
    m = tl.full([B0], float("-inf"), dtype=tl.float32)
    total = tl.zeros([B0], dtype=tl.float32)
    acc = tl.zeros([B0], dtype=tl.float32)
    for start in range(0, T, B0):
        k_offs = start + tl.arange(0, B0)
        k_mask = k_offs < T
        k = tl.load(k_ptr + k_offs, k_mask, other=0.0)
        v = tl.load(v_ptr + k_offs, k_mask, other=0.0)
        score = tl.where(k_mask[None, :], q[:, None] * k[None, :], float("-inf"))
        m_new = tl.maximum(m, tl.max(score, axis=1))
        scale = tl.exp2((m - m_new) * log2_e)
        p = tl.exp2((score - m_new[:, None]) * log2_e)
        total = total * scale + tl.sum(p, axis=1)
        acc = acc * scale + tl.sum(p * v[None, :], axis=1)
        m = m_new
    tl.store(z_ptr + q_offs, acc / total, q_offs < N0)
    # END SOLUTION


# --- Puzzle 10: Two Dimensional Convolution -----------------------------------------
def conv2d_spec(x, k):
    z = torch.zeros(4, 8, 8)
    x = torch.nn.functional.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)
    for i in range(8):
        for j in range(8):
            z[:, i, j] = (k[None, :, :] * x[:, i : i + 4, j : j + 4]).sum(1).sum(1)
    return z


@triton.jit
def conv2d_kernel(
    x_ptr, k_ptr, z_ptr, N0, H, W, KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr
):
    """z[b, i, j] = sum over (u, v) of k[u, v] * x[b, i + u, j + v], zero past the edges.

    B0 images per program. The image is at most 16 x 16 here (the puzzle uses 8 x 8),
    because `tl.arange` needs a size known when the kernel is compiled.
    """
    pid_0 = tl.program_id(0)  # noqa: F841
    # BEGIN SOLUTION
    batch = pid_0 * B0 + tl.arange(0, B0)[:, None, None]
    i = tl.arange(0, 16)[None, :, None]
    j = tl.arange(0, 16)[None, None, :]
    total = tl.zeros([B0, 16, 16], dtype=tl.float32)
    for u in range(KH):
        for v in range(KW):
            weight = tl.load(k_ptr + u * KW + v)
            inside = (batch < N0) & (i + u < H) & (j + v < W)
            x = tl.load(x_ptr + batch * H * W + (i + u) * W + (j + v), inside, other=0.0)
            total += weight * x
    tl.store(z_ptr + batch * H * W + i * W + j, total, (batch < N0) & (i < H) & (j < W))
    # END SOLUTION


# --- Puzzle 11: Matrix Multiplication -----------------------------------------------
def dot_spec(x, y):
    return x @ y


@triton.jit
def dot_kernel(
    x_ptr,
    y_ptr,
    z_ptr,
    N0,
    N1,
    N2,
    MID,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B_MID: tl.constexpr,
):
    """z[b] = x[b] @ y[b] for N2 matrices, in tiles. x[b] is N0 by MID, y[b] is MID by N1.

    A program makes a B0 by B1 tile of z for one matrix, b = program id 2 (B2 is 1 in the
    puzzle, so the grid has N2 programs along that axis). It walks along the MID axis
    B_MID at a time and adds up `tl.dot` of the two small tiles it loaded.
    """
    pid_0 = tl.program_id(0)  # noqa: F841
    pid_1 = tl.program_id(1)  # noqa: F841
    pid_2 = tl.program_id(2)  # noqa: F841
    # BEGIN SOLUTION
    rows = pid_0 * B0 + tl.arange(0, B0)
    cols = pid_1 * B1 + tl.arange(0, B1)
    total = tl.zeros([B0, B1], dtype=tl.float32)
    for start in range(0, MID, B_MID):
        mid = start + tl.arange(0, B_MID)
        x_mask = (rows[:, None] < N0) & (mid[None, :] < MID)
        y_mask = (mid[:, None] < MID) & (cols[None, :] < N1)
        x = tl.load(
            x_ptr + pid_2 * N0 * MID + rows[:, None] * MID + mid[None, :], x_mask, other=0.0
        )
        y = tl.load(y_ptr + pid_2 * MID * N1 + mid[:, None] * N1 + cols[None, :], y_mask, other=0.0)
        total += tl.dot(x, y, input_precision="ieee")
    z_mask = (rows[:, None] < N0) & (cols[None, :] < N1)
    tl.store(z_ptr + pid_2 * N0 * N1 + rows[:, None] * N1 + cols[None, :], total, z_mask)
    # END SOLUTION


# --- Puzzle 12: Quantized Matrix Mult -----------------------------------------------
FPINT = 32 // 4  # 4-bit weights per 32-bit integer
GROUP = 8  # weights that share one scale and one shift


def quant_dot_spec(scale, offset, weight, activation):
    offset = offset.view(32, 1)

    def extract(x):
        over = torch.arange(8) * 4
        mask = 2**4 - 1
        return (x[..., None] >> over) & mask

    scale = scale[..., None].expand(-1, 8, GROUP).contiguous().view(-1, 64)
    offset = extract(offset)[..., None].expand(-1, 1, 8, GROUP).contiguous().view(-1, 64)
    return (scale * (extract(weight).view(-1, 64) - offset)) @ activation


@triton.jit
def quant_dot_kernel(
    scale_ptr,
    offset_ptr,
    weight_ptr,
    activation_ptr,
    z_ptr,
    N0,
    N1,
    MID,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B_MID: tl.constexpr,
):
    """z = (scale * (weight - offset)) @ activation, with weight and offset unpacked from 4 bits.

    Row j of the weights is MID // FPINT integers; weight l is nibble l % FPINT of
    integer l // FPINT. Every GROUP weights share scale[j, l // GROUP] and the shift in
    nibble l // GROUP of offset[j]. Load whole integers, shift and mask to get the
    nibbles, rebuild the float weights, then multiply with `tl.dot`. B_MID is MID: one
    32-bit offset only holds the shifts for 8 groups, so MID can't be more than 64.
    """
    pid_0 = tl.program_id(0)  # noqa: F841
    pid_1 = tl.program_id(1)  # noqa: F841
    # BEGIN SOLUTION
    rows = pid_0 * B0 + tl.arange(0, B0)
    cols = pid_1 * B1 + tl.arange(0, B1)
    mid = tl.arange(0, B_MID)
    row_ok = rows < N0
    packed = tl.load(
        weight_ptr + rows[:, None] * (MID // FPINT) + (mid // FPINT)[None, :],
        row_ok[:, None],
        other=0,
    )
    weight = (packed >> ((mid % FPINT) * 4)[None, :]) & 15
    packed_shift = tl.load(offset_ptr + rows, row_ok, other=0)
    shift = (packed_shift[:, None] >> ((mid // GROUP) * 4)[None, :]) & 15
    scale = tl.load(
        scale_ptr + rows[:, None] * (MID // GROUP) + (mid // GROUP)[None, :],
        row_ok[:, None],
        other=0.0,
    )
    dequantised = scale * (weight - shift).to(tl.float32)
    activation = tl.load(
        activation_ptr + mid[:, None] * N1 + cols[None, :], (cols < N1)[None, :], other=0.0
    )
    total = tl.dot(dequantised, activation, input_precision="ieee")
    mask = row_ok[:, None] & (cols < N1)[None, :]
    tl.store(z_ptr + rows[:, None] * N1 + cols[None, :], total, mask)
    # END SOLUTION


@dataclass(frozen=True)
class Puzzle:
    """One puzzle as the notebook's `test(kernel, spec, B=..., nelem=...)` call has it."""

    number: int
    title: str
    kernel: Callable
    spec: Callable
    inputs: tuple[tuple[int, ...], ...]  # shapes of the input tensors, in argument order
    output: tuple[int, ...]  # shape of the output tensor, the kernel's last pointer
    nelem: dict[str, int]  # sizes passed to the kernel (N0, N1, T, ...)
    blocks: dict[str, int] = field(default_factory=lambda: {"B0": 32})
    int_inputs: tuple[int, ...] = ()  # positions of inputs the notebook fills with integers


PUZZLES = [
    Puzzle(1, "Constant Add", add_kernel, add_spec, ((32,),), (32,), {"N0": 32}),
    Puzzle(2, "Constant Add Block", add_mask2_kernel, add_spec, ((200,),), (200,), {"N0": 200}),
    Puzzle(
        3,
        "Outer Vector Add",
        add_vec_kernel,
        add_vec_spec,
        ((32,), (32,)),
        (32, 32),
        {"N0": 32, "N1": 32},
    ),
    Puzzle(
        4,
        "Outer Vector Add Block",
        add_vec_block_kernel,
        add_vec_block_spec,
        ((100,), (90,)),
        (90, 100),
        {"N0": 100, "N1": 90},
    ),
    Puzzle(
        5,
        "Fused Outer Multiplication",
        mul_relu_block_kernel,
        mul_relu_block_spec,
        ((100,), (90,)),
        (90, 100),
        {"N0": 100, "N1": 90},
    ),
    Puzzle(
        6,
        "Fused Outer Multiplication - Backwards",
        mul_relu_block_back_kernel,
        mul_relu_block_back_spec,
        ((90, 100), (90,), (90, 100)),
        (90, 100),
        {"N0": 100, "N1": 90},
    ),
    Puzzle(
        7,
        "Long Sum",
        sum_kernel,
        sum_spec,
        ((4, 200),),
        (4,),
        {"N0": 4, "N1": 32, "T": 200},
        {"B0": 1, "B1": 32},
    ),
    Puzzle(
        8,
        "Long Softmax",
        softmax_kernel,
        softmax_spec,
        ((4, 200),),
        (4, 200),
        {"N0": 4, "N1": 32, "T": 200},
        {"B0": 1, "B1": 32},
    ),
    Puzzle(
        9,
        "Simple FlashAttention",
        flashatt_kernel,
        flashatt_spec,
        ((200,), (200,), (200,)),
        (200,),
        {"N0": 200, "T": 200},
        {"B0": 64},
    ),
    Puzzle(
        10,
        "Two Dimensional Convolution",
        conv2d_kernel,
        conv2d_spec,
        ((4, 8, 8), (4, 4)),
        (4, 8, 8),
        {"N0": 4, "H": 8, "W": 8, "KH": 4, "KW": 4},
        {"B0": 1},
    ),
    Puzzle(
        11,
        "Matrix Multiplication",
        dot_kernel,
        dot_spec,
        ((4, 32, 32), (4, 32, 32)),
        (4, 32, 32),
        {"N0": 32, "N1": 32, "N2": 4, "MID": 32},
        {"B0": 16, "B1": 16, "B2": 1, "B_MID": 16},
    ),
    Puzzle(
        12,
        "Quantized Matrix Mult",
        quant_dot_kernel,
        quant_dot_spec,
        ((32, 8), (32,), (32, 8), (64, 32)),
        (32, 32),
        {"N0": 32, "N1": 32, "MID": 64},
        {"B0": 16, "B1": 16, "B_MID": 64},
        int_inputs=(1, 2),
    ),
]
