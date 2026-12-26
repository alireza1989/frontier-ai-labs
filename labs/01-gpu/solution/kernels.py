"""The 14 GPU Puzzles kernels, written for numba's CUDA simulator (or a real GPU).

GPU Puzzles (https://github.com/srush/GPU-Puzzles, by Sasha Rush) gives you a
function `call(out, a, ...)` for each puzzle. It runs once for every thread, and
`cuda.threadIdx`, `cuda.blockIdx` and `cuda.blockDim` say which thread it is. Here each
kernel is a top-level function with the same arguments; `cuda_problem.py` plugs them
into the puzzles.

The shared-memory arrays and the index lines at the top of each kernel are the
puzzle's own scaffold. Only the lines between the markers are mine.

Rules that kept biting while writing these:
- A kernel can't ask an array for its shape. The size is passed in as an argument.
- `cuda.syncthreads()` is a barrier for the whole block, so every thread must reach it.
  Never put it inside an `if` that some threads skip.
- Shared memory starts out with whatever was in it before. A thread that has no data
  must still write a zero if another thread is going to read that slot.

One exception: puzzle 8's own scaffold calls `cuda.syncthreads()` inside `if i < size`. It
is safe there only because the puzzle's size is a multiple of the block size, so no thread
skips it. I left the scaffold as the puzzle has it.
"""

from __future__ import annotations

import os

# The simulator runs the kernels on the CPU, one Python thread per GPU thread. It has to be
# switched on before numba.cuda is imported. Set NUMBA_ENABLE_CUDASIM=0 on a machine with
# an NVIDIA GPU to run on the GPU instead.
os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")

import numba  # noqa: E402
from numba import cuda  # noqa: E402

# Threads per block in the puzzles that use shared memory. Each must equal the value the
# puzzle's own scaffold uses (cuda_problem.py checks this).
TPB_SHARED = 4  # puzzle 8
TPB_POOL = 8  # puzzle 9
TPB_DOT = 8  # puzzle 10
TPB_CONV = 8  # puzzle 11
MAX_CONV = 4
TPB_SUM = 8  # puzzles 12 and 13
TPB_MATMUL = 3  # puzzle 14


def map_kernel(out, a):
    """Puzzle 1, Map: out[i] = a[i] + 10, one thread per position."""
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    out[local_i] = a[local_i] + 10
    # END SOLUTION


def zip_kernel(out, a, b):
    """Puzzle 2, Zip: out[i] = a[i] + b[i], one thread per position."""
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    out[local_i] = a[local_i] + b[local_i]
    # END SOLUTION


def guard_kernel(out, a, size):
    """Puzzle 3, Guards: out[i] = a[i] + 10, with more threads than positions."""
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    if local_i < size:
        out[local_i] = a[local_i] + 10
    # END SOLUTION


def map_2d_kernel(out, a, size):
    """Puzzle 4, Map 2D: out[i, j] = a[i, j] + 10 on a square, with spare threads."""
    local_i = cuda.threadIdx.x
    local_j = cuda.threadIdx.y
    # BEGIN SOLUTION
    if local_i < size and local_j < size:
        out[local_i, local_j] = a[local_i, local_j] + 10
    # END SOLUTION


def broadcast_kernel(out, a, b, size):
    """Puzzle 5, Broadcast: out[i, j] = a[i, 0] + b[0, j]. `a` is a column, `b` a row."""
    local_i = cuda.threadIdx.x
    local_j = cuda.threadIdx.y
    # BEGIN SOLUTION
    if local_i < size and local_j < size:
        out[local_i, local_j] = a[local_i, 0] + b[0, local_j]
    # END SOLUTION


def blocks_kernel(out, a, size):
    """Puzzle 6, Blocks: out[i] = a[i] + 10 with several blocks of threads."""
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    # BEGIN SOLUTION
    if i < size:
        out[i] = a[i] + 10
    # END SOLUTION


def blocks_2d_kernel(out, a, size):
    """Puzzle 7, Blocks 2D: the same in 2D, with a grid of blocks in both directions."""
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    # BEGIN SOLUTION
    if i < size and j < size:
        out[i, j] = a[i, j] + 10
    # END SOLUTION


def shared_kernel(out, a, size):
    """Puzzle 8, Shared: out[i] = a[i] + 10, reading `a` through shared memory."""
    shared = cuda.shared.array(TPB_SHARED, numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    if i < size:
        shared[local_i] = a[i]
        cuda.syncthreads()
    # BEGIN SOLUTION
    if i < size:
        out[i] = shared[local_i] + 10
    # END SOLUTION


def pooling_kernel(out, a, size):
    """Puzzle 9, Pooling: out[i] = a[i-2] + a[i-1] + a[i], with a[k] = 0 for k < 0.

    One block. One global read and one global write per thread: read `a` into shared
    memory once, then let each thread add up its neighbours from there.
    """
    shared = cuda.shared.array(TPB_POOL, numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    if i < size:
        shared[local_i] = a[i]
    cuda.syncthreads()
    if i < size:
        total = shared[local_i]
        if local_i >= 1:
            total += shared[local_i - 1]
        if local_i >= 2:
            total += shared[local_i - 2]
        out[i] = total
    # END SOLUTION


def dot_kernel(out, a, b, size):
    """Puzzle 10, Dot Product: out[0] = sum of a[i] * b[i].

    One block. Two global reads and one global write per thread.
    """
    shared = cuda.shared.array(TPB_DOT, numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    if i < size:
        shared[local_i] = a[i] * b[i]
    cuda.syncthreads()
    if local_i == 0:
        total = 0.0
        for k in range(size):
            total += shared[k]
        out[0] = total
    # END SOLUTION


def conv_kernel(out, a, b, a_size, b_size):
    """Puzzle 11, 1D Convolution: out[i] = sum over j of a[i + j] * b[j], where i + j < a_size.

    `b` has at most MAX_CONV entries and the input may span several blocks of TPB_CONV
    threads, so a block needs the first MAX_CONV entries of the next block as well. At
    most two global reads per thread: threads 0 to MAX_CONV-1 read that overlap and
    the last MAX_CONV threads read `b`, so no thread does both.
    """
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    a_shared = cuda.shared.array(TPB_CONV + MAX_CONV, numba.float32)
    b_shared = cuda.shared.array(MAX_CONV, numba.float32)
    # Each thread zeroes only the slots it also fills. Slot b_shared[k] belongs to thread
    # TPB_CONV - MAX_CONV + k, so no thread clears a slot another thread is loading.
    a_shared[local_i] = 0.0
    if i < a_size:
        a_shared[local_i] = a[i]
    if local_i < MAX_CONV:
        a_shared[TPB_CONV + local_i] = 0.0
        if i + TPB_CONV < a_size:
            a_shared[TPB_CONV + local_i] = a[i + TPB_CONV]
    first_b_thread = TPB_CONV - MAX_CONV
    if local_i >= first_b_thread:
        k = local_i - first_b_thread
        b_shared[k] = 0.0
        if k < b_size:
            b_shared[k] = b[k]
    cuda.syncthreads()
    if i < a_size:
        total = 0.0
        for k in range(MAX_CONV):
            if k < b_size:
                total += a_shared[local_i + k] * b_shared[k]
        out[i] = total
    # END SOLUTION


def prefix_sum_kernel(out, a, size):
    """Puzzle 12, Prefix Sum: out[b] = the sum of block b's slice of `a`.

    Each step adds the top half of the block's partial sums onto the bottom half, so
    TPB_SUM numbers take log2(TPB_SUM) steps instead of TPB_SUM.
    """
    cache = cuda.shared.array(TPB_SUM, numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    # BEGIN SOLUTION
    cache[local_i] = 0.0
    if i < size:
        cache[local_i] = a[i]
    cuda.syncthreads()
    half = TPB_SUM // 2
    while half > 0:
        if local_i < half:
            cache[local_i] += cache[local_i + half]
        cuda.syncthreads()
        half //= 2
    if local_i == 0:
        out[cuda.blockIdx.x] = cache[0]
    # END SOLUTION


def axis_sum_kernel(out, a, size):
    """Puzzle 13, Axis Sum: out[r, b] = the sum of block b's slice of row r of `a`.

    The same reduction as puzzle 12, with one row of `a` per block row (blockIdx.y).
    """
    cache = cuda.shared.array(TPB_SUM, numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    local_i = cuda.threadIdx.x
    batch = cuda.blockIdx.y
    # BEGIN SOLUTION
    cache[local_i] = 0.0
    if i < size:
        cache[local_i] = a[batch, i]
    cuda.syncthreads()
    half = TPB_SUM // 2
    while half > 0:
        if local_i < half:
            cache[local_i] += cache[local_i + half]
        cuda.syncthreads()
        half //= 2
    if local_i == 0:
        out[batch, cuda.blockIdx.x] = cache[0]
    # END SOLUTION


def matmul_kernel(out, a, b, size):
    """Puzzle 14, Matrix Multiply: out = a @ b for square matrices of any size.

    A block of TPB_MATMUL x TPB_MATMUL threads makes one tile of `out`. It walks along
    the shared dimension one tile at a time: copy a tile of `a` and a tile of `b` into
    shared memory (one global read each per thread), add their partial products to a
    running total, and move on. Positions outside the matrix are filled with zeros so
    the last, partial tile adds nothing. For SIZE = 8 that is 3 tiles, so 6 global reads
    per thread.
    """
    a_shared = cuda.shared.array((TPB_MATMUL, TPB_MATMUL), numba.float32)
    b_shared = cuda.shared.array((TPB_MATMUL, TPB_MATMUL), numba.float32)
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    local_i = cuda.threadIdx.x
    local_j = cuda.threadIdx.y
    # BEGIN SOLUTION
    total = 0.0
    for tile in range(0, size, TPB_MATMUL):
        a_shared[local_i, local_j] = 0.0
        b_shared[local_i, local_j] = 0.0
        if i < size and tile + local_j < size:
            a_shared[local_i, local_j] = a[i, tile + local_j]
        if tile + local_i < size and j < size:
            b_shared[local_i, local_j] = b[tile + local_i, j]
        cuda.syncthreads()
        for k in range(TPB_MATMUL):
            total += a_shared[local_i, k] * b_shared[k, local_j]
        cuda.syncthreads()
    if i < size and j < size:
        out[i, j] = total
    # END SOLUTION


# Which kernel solves the problem built by each function of the puzzle file. Keys are the
# names of the puzzle file's own `*_test` functions; values are (puzzle number, kernel,
# threads per block the puzzle's scaffold uses, or None if the kernel doesn't depend on it).
KERNELS = {
    "map_test": (1, map_kernel, None),
    "zip_test": (2, zip_kernel, None),
    "map_guard_test": (3, guard_kernel, None),
    "map_2D_test": (4, map_2d_kernel, None),
    "broadcast_test": (5, broadcast_kernel, None),
    "map_block_test": (6, blocks_kernel, None),
    "map_block2D_test": (7, blocks_2d_kernel, None),
    "shared_test": (8, shared_kernel, TPB_SHARED),
    "pool_test": (9, pooling_kernel, TPB_POOL),
    "dot_test": (10, dot_kernel, TPB_DOT),
    "conv_test": (11, conv_kernel, TPB_CONV),
    "sum_test": (12, prefix_sum_kernel, TPB_SUM),
    "axis_sum_test": (13, axis_sum_kernel, TPB_SUM),
    "mm_oneblock_test": (14, matmul_kernel, TPB_MATMUL),
}
