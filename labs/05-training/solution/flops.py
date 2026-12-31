"""Model FLOPs per token, MFU, and the bytes each layout sends per step.

MFU (model FLOPs utilisation) is the share of the GPU's peak that goes into the model's
own arithmetic:

    MFU = tokens per second per GPU x model FLOPs per token / peak FLOPs per second

Model FLOPs per token follow PaLM's appendix B (Chowdhery et al., 2022,
https://arxiv.org/abs/2204.02311): 6 FLOPs per weight that takes part in a matrix
multiply (2 in the forward pass, 4 in the backward pass), plus 12 x layers x attention
width x sequence length for the attention scores and their weighted sum. The embedding
lookup is not a matrix multiply and does not count; the output head does, and in
Llama-3.2-1B the head is the embedding matrix.

Activation checkpointing runs each block's forward pass twice. Those extra FLOPs are not
model FLOPs, so MFU does not count them; hardware FLOPs utilisation (HFU) does. The gap
between the two is the price of checkpointing.

Peak FLOPs are the dense numbers on NVIDIA's datasheets (the sheets print the numbers
"with sparsity", which are twice these).
"""

from __future__ import annotations

from dataclasses import dataclass

from .memory import ModelShape


@dataclass(frozen=True)
class Peak:
    name: str
    bf16: float  # dense FLOP/s
    fp8: float | None
    source: str


PEAKS = (
    # 1,979 TFLOPS BF16 and 3,958 FP8 with sparsity on the sheet. Google Cloud's a3 machines
    # have the SXM version, which nvidia-smi calls "NVIDIA H100 80GB HBM3".
    Peak("H100 SXM", 989e12, 1979e12, "https://www.nvidia.com/en-us/data-center/h100/"),
    # 242 TFLOPS BF16 and 485 FP8 with sparsity.
    Peak("L4", 121e12, 242.5e12, "https://www.nvidia.com/en-us/data-center/l4/"),
    # 312 TFLOPS BF16 dense; no FP8.
    Peak("A100", 312e12, None, "https://www.nvidia.com/en-us/data-center/a100/"),
)


def peak_for(gpu_name: str) -> Peak | None:
    """Datasheet peaks for a GPU name as torch prints it, or None if this file doesn't know it.

    Only the H100 with HBM3 counts as the SXM version: the PCIe and NVL versions have
    lower peaks, so they get None rather than the wrong numbers.
    """
    if "H100" in gpu_name:
        return PEAKS[0] if "HBM3" in gpu_name else None
    if "L4" in gpu_name.split():
        return PEAKS[1]
    if "A100" in gpu_name:
        return PEAKS[2]
    return None


def block_matmul_params(m: ModelShape) -> int:
    """Weights of the matrix multiplies inside one block: Q, K, V, O and the 3 MLP matrices."""
    attention = m.hidden * m.heads * m.head_dim * 2 + m.hidden * m.kv_heads * m.head_dim * 2
    return attention + 3 * m.hidden * m.ffn


def flops_per_token(m: ModelShape, seq: int) -> float:
    """Model FLOPs to train on one token: forward and backward, PaLM's count.

    6 x (every block's matmul weights + the output head's vocab x hidden) for the weights,
    plus 12 x layers x (heads x head_dim) x seq for attention.
    """
    # BEGIN SOLUTION
    matmul_params = m.layers * block_matmul_params(m) + m.vocab * m.hidden
    attention = 12 * m.layers * m.heads * m.head_dim * seq
    return 6 * matmul_params + attention
    # END SOLUTION


def hardware_flops_per_token(m: ModelShape, seq: int, full_ac: bool) -> float:
    """What the GPU computes per token. Full activation checkpointing adds one more forward
    pass of every block: 2 FLOPs per block weight plus a third of the attention FLOPs."""
    extra = 0.0
    if full_ac:
        extra = 2 * m.layers * block_matmul_params(m) + 4 * m.layers * m.heads * m.head_dim * seq
    return flops_per_token(m, seq) + extra


def mfu(tokens_per_s_per_gpu: float, flops_token: float, peak_flops: float) -> float:
    """Achieved FLOPs per second per GPU as a share of the peak (0 to 1)."""
    # BEGIN SOLUTION
    return tokens_per_s_per_gpu * flops_token / peak_flops
    # END SOLUTION


def bytes_on_the_wire(m: ModelShape, layout: str, gpus: int, float8: bool = False) -> dict:
    """Bytes each GPU sends per training step, by collective, for a ring algorithm.

    With n GPUs, a ring all-gather or reduce-scatter of S bytes sends (n-1)/n x S from each
    GPU, and an all-reduce, which is both, 2 x (n-1)/n x S. These are the factors NCCL's
    own benchmarks use to turn a time into "bus bandwidth", so dividing these bytes by the
    measured bus bandwidth gives the time each collective needs.

    - ddp and replicate: one all-reduce of the float32 gradients (4 bytes per weight).
    - fsdp: an all-gather of the bfloat16 weights (2 bytes) before each block's forward
      pass and again before its backward pass, and a reduce-scatter of the float32
      gradients. The root unit (embedding, which is also the head, and final norm) is not
      freed after the forward pass (FSDP2's default for the root), so it is gathered once.
      With Float8 the blocks' linear weights are gathered in FP8 (1 byte).
    """
    n = gpus
    params = m.layers * (block_matmul_params(m) + 2 * m.hidden) + m.vocab * m.hidden + m.hidden
    if not m.tied_embeddings:
        params += m.vocab * m.hidden
    ring = (n - 1) / n
    if layout in ("ddp", "replicate"):
        return {"all_reduce": 2 * ring * 4 * params}
    if layout != "fsdp":
        raise ValueError(f"unknown layout {layout!r}")
    block_linear = m.layers * block_matmul_params(m)
    block_other = m.layers * 2 * m.hidden  # the two norm gains per block
    root = params - block_linear - block_other
    linear_bytes = 1 if float8 else 2
    gathered = 2 * (block_linear * linear_bytes + block_other * 2) + root * 2
    return {"all_gather": ring * gathered, "reduce_scatter": ring * 4 * params}
