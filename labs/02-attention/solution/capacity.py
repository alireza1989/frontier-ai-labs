"""Step 2: how much memory one long session needs, and how many fit on one GPU.

A GPU's memory holds the model's weights once, and the rest is shared by the sessions:
each session needs its KV cache (grows with its length) plus, in a hybrid model, a fixed
linear-attention state. This ignores everything else a server keeps (activations,
CUDA graphs, fragmentation), so real servers fit fewer sessions.
"""

from __future__ import annotations

from .kv_calc import KVSpec

GB = 10**9  # decimal gigabytes: "80 GB" is taken to mean 80 x 10^9 bytes
GiB = 2**30


def kv_bytes(spec: KVSpec, tokens: int, cache_bytes: int = 2) -> int:
    """Bytes one sequence of `tokens` tokens keeps: its KV cache plus any fixed state.

    `cache_bytes` is the size of one cached number: 2 for BF16, 1 for FP8. An FP8 cache
    in a server applies to the attention KV cache only, so the linear-attention state
    keeps its own dtype (KVSpec.state_bytes).
    """
    # BEGIN SOLUTION
    return tokens * spec.bytes_per_token(cache_bytes) + spec.state_bytes()
    # END SOLUTION


def sessions_per_gpu(
    spec: KVSpec,
    params: int,
    tokens: int,
    gpu_bytes: int = 80 * GB,
    cache_bytes: int = 2,
    weight_bytes: int = 2,
) -> int:
    """How many sessions of `tokens` tokens fit next to the weights on one GPU.

    The weights take params x weight_bytes (2 for BF16, 1 for FP8). Only whole sessions
    count, and if the weights alone don't fit, the answer is 0.
    """
    # BEGIN SOLUTION
    free = gpu_bytes - params * weight_bytes
    if free <= 0:
        return 0
    return free // kv_bytes(spec, tokens, cache_bytes)
    # END SOLUTION
