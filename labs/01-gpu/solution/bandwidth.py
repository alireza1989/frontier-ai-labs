"""Memory bandwidth arithmetic for step 4: bytes a kernel must move, and the share of peak reached.

Achieved bandwidth is bytes moved divided by time. The bytes to use are the least the
operation can get away with: every input read once, every output written once. A kernel
that moves more than that (an unfused chain that writes its intermediate results) gets
no credit for it. That is the point: the percentage says how much of the chip's memory
speed turned into useful work.

Two checks from the brief live here. The byte count for an RMSNorm over n bf16 values is
at least 2n x 2 bytes (n read, n written, 2 bytes each). And a result above 100% of peak
means the byte count or the timer is wrong, so `percent_of_peak` refuses to return one.
"""

from __future__ import annotations

# Apple's figure for the M1 Pro: "up to 200GB/s of memory bandwidth", from
# https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/
# (checked on 26 December 2026). Both the 14-core and the 16-core GPU versions have it.
# GB here is 10^9 bytes, as in Apple's number.
M1_PRO_PEAK_GBS = 200.0

BF16_BYTES = 2


def min_bytes_rmsnorm(n: int, itemsize: int = BF16_BYTES) -> int:
    """The least memory traffic of an RMSNorm over n values: read the input, write the output.

    The weight vector is read too, but it has one entry per row length and stays in cache,
    so it is left out. That makes this a lower bound, which can only understate the
    bandwidth a kernel reached.
    """
    # BEGIN SOLUTION
    return 2 * n * itemsize
    # END SOLUTION


# What `metal_kernels.rmsnorm_unfused` moves, counted from its code, per bf16 input value n
# (bytes in the order the operations run): cast to float32 (read 2, write 4), square (read 4,
# write 4), mean over the row (read 4), multiply by the scale (read 4, write 4), cast back
# (read 4, write 2), multiply by the weight (read 2, write 2). The scale and the weight
# are tiny. This is a count, not a measurement: MLX may fuse or reorder some of these.
UNFUSED_RMSNORM_BYTES_PER_VALUE = 6 + 8 + 4 + 8 + 6 + 4


def unfused_rmsnorm_bytes(n: int) -> int:
    """The memory traffic of the unfused RMSNorm over n bf16 values, by the count above."""
    return UNFUSED_RMSNORM_BYTES_PER_VALUE * n


def min_bytes_swiglu(n: int, itemsize: int = BF16_BYTES) -> int:
    """The least memory traffic of silu(gate) * up over n values: read two inputs, write one."""
    # BEGIN SOLUTION
    return 3 * n * itemsize
    # END SOLUTION


def min_bytes_copy(n: int, itemsize: int = BF16_BYTES) -> int:
    """Copying n values reads them once and writes them once."""
    # BEGIN SOLUTION
    return 2 * n * itemsize
    # END SOLUTION


def achieved_gbs(bytes_moved: int, seconds: float) -> float:
    """Bytes moved per second, in GB/s (10^9 bytes)."""
    # BEGIN SOLUTION
    return bytes_moved / seconds / 1e9
    # END SOLUTION


def percent_of_peak(gbs: float, peak_gbs: float = M1_PRO_PEAK_GBS) -> float:
    """Achieved bandwidth as a percentage of the chip's published peak.

    Raises ValueError above 100%: no kernel can read memory faster than the memory can
    deliver, so such a number means the byte count is too high or the timer stopped
    before the work finished (MLX is lazy: stop the clock after `mx.eval`).
    """
    # BEGIN SOLUTION
    percent = 100.0 * gbs / peak_gbs
    if percent > 100.0:
        raise ValueError(
            f"{gbs:.1f} GB/s is {percent:.0f}% of the {peak_gbs:.0f} GB/s peak: "
            "the byte count or the timer is wrong"
        )
    return percent
    # END SOLUTION
