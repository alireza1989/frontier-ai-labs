"""A roofline model of one forward pass of a transformer on one accelerator.

A step of a serving engine runs one forward pass over a batch: some sequences decode one
token each, and some prefill a chunk of their prompt. The pass needs a number of FLOPs and
reads a number of bytes from memory. The roofline says it takes as long as the slower of the two:

    time = max(flops / (peak_flops * mfu), bytes / (bandwidth * mbu)) + overhead

`mfu` and `mbu` (the shares of peak FLOP/s and of peak bandwidth that real kernels reach) and
`overhead` (CPU and launch time per step) are assumptions. Nothing in this file is measured
on an H100. Lab 06's Tier 1 step 8 is where they get fitted to a real engine.

What a step reads and computes:

- Matmul weights are read once per step, however many tokens share the step. At small batch
  that is the whole cost of a step, which is why decode is memory-bound.
- Each sequence's KV cache is read once per step by its attention layers. Decode reads the
  whole context for one token; a prefill chunk reads the context before it plus itself.
- Matmul FLOPs are 2 x parameters per token. Attention adds 4 x layers x heads x head_dim
  per (token, context token) pair: QK^T and the weighted sum of V, 2 FLOPs per multiply-add.
- The output head (lm_head) runs only for the tokens that emit something: one per decoding
  sequence, and one for a prefill chunk that finishes its prompt.
- The input embedding is a table lookup. It costs no FLOPs and reads only the rows it uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """Shape of a decoder-only transformer with grouped-query attention.

    `weight_bytes` is the bytes per weight (2 for bf16, 1 for fp8, 0.5625 for 4-bit with
    16-bit scale and bias per group of 64). `kv_bytes` is the bytes per cached number.
    """

    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied_embeddings: bool
    weight_bytes: float = 2.0
    kv_bytes: float = 2.0

    @property
    def layer_params(self) -> int:
        """Matmul weights in one layer: q, k, v, o projections and the gated MLP."""
        attn = self.hidden * self.head_dim * (2 * self.heads + 2 * self.kv_heads)
        mlp = 3 * self.hidden * self.intermediate
        return attn + mlp

    @property
    def body_params(self) -> int:
        """Weights of all layers (everything but the embedding table and the output head)."""
        return self.layers * self.layer_params

    @property
    def head_params(self) -> int:
        """The output head. With tied embeddings it is the embedding table, read again."""
        return self.vocab * self.hidden

    @property
    def total_params(self) -> int:
        embedding = self.vocab * self.hidden
        return self.body_params + embedding + (0 if self.tied_embeddings else self.head_params)

    @property
    def weight_bytes_total(self) -> float:
        """Bytes of weights held in memory (the embedding table is held even if barely read)."""
        return self.total_params * self.weight_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        """Bytes of KV cache per token, over all layers: 2 (K and V) x kv_heads x head_dim."""
        return self.layers * 2 * self.kv_heads * self.head_dim * self.kv_bytes


@dataclass(frozen=True)
class Hardware:
    """One accelerator: peak numbers from a datasheet, and the shares real kernels reach."""

    name: str
    peak_flops: float  # FLOP/s for the dtype in use, dense
    bandwidth: float  # bytes/s from main memory
    memory_bytes: float
    mfu: float = 0.5  # share of peak_flops a real matmul reaches (an assumption)
    mbu: float = 0.8  # share of bandwidth a real kernel reaches (an assumption)
    # Share reached by a step with more than one row (batch above 1). None means the same as
    # `mbu`. Some kernels switch from a matrix-vector to a matrix-matrix path at the second row
    # and read weights more slowly (see step 4: 4-bit matmuls on the M1 Pro). Not used for H100.
    mbu_batched: float | None = None
    overhead_s: float = 0.0005  # fixed seconds per step: scheduling, launches (an assumption)
    reserve_bytes: float = 2 * 2**30  # activations and the engine's own buffers
    gpu_memory_utilization: float = 0.9

    def mbu_for(self, tokens: int) -> float:
        """The bandwidth share for a step that runs `tokens` rows through the weights."""
        if tokens > 1 and self.mbu_batched is not None:
            return self.mbu_batched
        return self.mbu


@dataclass
class StepWork:
    """What one forward pass does.

    `prefill` holds one (new_tokens, tokens_already_cached, emits) tuple per sequence that
    prefills a chunk: `emits` is true when the chunk reaches the end of the prompt, so the
    output head runs for it. `decode` holds one context length per decoding sequence: how
    many tokens its KV cache holds after this step's token is added.
    """

    prefill: list[tuple[int, int, bool]] = field(default_factory=list)
    decode: list[int] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(n for n, _, _ in self.prefill) + len(self.decode)


def step_flops(model: ModelSpec, work: StepWork) -> float:
    """FLOPs of one forward pass."""
    # BEGIN SOLUTION
    new_tokens = work.tokens
    outputs = len(work.decode) + sum(1 for _, _, emits in work.prefill if emits)
    flops = 2.0 * model.body_params * new_tokens + 2.0 * model.head_params * outputs
    attn_per_pair = 4.0 * model.layers * model.heads * model.head_dim
    for n, cached, _ in work.prefill:
        # Token j of the chunk attends to cached + j + 1 tokens, so the chunk has
        # n * cached + n * (n + 1) / 2 (token, context token) pairs.
        flops += attn_per_pair * (n * cached + n * (n + 1) / 2)
    flops += attn_per_pair * sum(work.decode)
    return flops
    # END SOLUTION


def step_bytes(model: ModelSpec, work: StepWork) -> float:
    """Bytes read from (and written to) main memory by one forward pass."""
    # BEGIN SOLUTION
    if work.tokens == 0:
        return 0.0
    weights = (model.body_params + model.head_params) * model.weight_bytes
    # Embedding rows: one row per new token. Small, but a prefill of thousands of tokens reads
    # thousands of rows.
    weights += work.tokens * model.hidden * model.weight_bytes
    kv_token = model.kv_bytes_per_token
    kv = 0.0
    for n, cached, _ in work.prefill:
        kv += (cached + n) * kv_token  # read the context once; the n new entries are written
    kv += sum(work.decode) * kv_token  # decode reads the whole context
    return weights + kv
    # END SOLUTION


def step_time(model: ModelSpec, hw: Hardware, work: StepWork) -> float:
    """Seconds one forward pass takes: the slower of compute and memory, plus overhead."""
    if work.tokens == 0:
        return 0.0
    compute = step_flops(model, work) / (hw.peak_flops * hw.mfu)
    memory = step_bytes(model, work) / (hw.bandwidth * hw.mbu_for(work.tokens))
    return max(compute, memory) + hw.overhead_s


def kv_capacity_tokens(model: ModelSpec, hw: Hardware) -> int:
    """How many tokens of KV cache fit next to the weights, the way vLLM sizes its pool:
    a share of memory (`gpu_memory_utilization`), minus the weights and a reserve."""
    free = hw.memory_bytes * hw.gpu_memory_utilization - model.weight_bytes_total - hw.reserve_bytes
    return max(0, int(free // model.kv_bytes_per_token))


# Qwen3-8B, from its config.json at Hugging Face commit b968826d9c46dd6066d109eabc6255188de91218
# (https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json).
QWEN3_8B = ModelSpec(
    name="Qwen3-8B",
    layers=36,
    hidden=4096,
    heads=32,
    kv_heads=8,
    head_dim=128,
    intermediate=12288,
    vocab=151936,
    tied_embeddings=False,
)

# Qwen3-1.7B as mlx-community/Qwen3-1.7B-4bit holds it (config.json at commit
# 3b1b1768f8f8cf8351c712464f906e86c2b8269e): 4-bit weights with a 16-bit scale and bias per
# group of 64, which is 4.5 bits or 0.5625 bytes per weight. The KV cache stays 16-bit.
QWEN3_1_7B_4BIT = ModelSpec(
    name="Qwen3-1.7B-4bit",
    layers=28,
    hidden=2048,
    heads=16,
    kv_heads=8,
    head_dim=128,
    intermediate=6144,
    vocab=151936,
    tied_embeddings=True,
    weight_bytes=0.5625,
)

# H100 SXM from NVIDIA's datasheet: 989 TFLOP/s dense BF16 (the 1,979 on the sheet is with
# sparsity), 3.35 TB/s, 80 GB. https://www.nvidia.com/en-us/data-center/h100/
H100 = Hardware(
    name="H100 SXM 80GB",
    peak_flops=989e12,
    bandwidth=3.35e12,
    memory_bytes=80e9,
)

# NVIDIA L4 from its datasheet: 121 TFLOP/s dense BF16 (the 242 on the sheet is with sparsity),
# 300 GB/s, 24 GB. https://www.nvidia.com/en-us/data-center/l4/
# Only for a cheap dry run of Tier 1 on one L4; the lab's predictions are for the H100.
L4 = Hardware(
    name="L4 24GB",
    peak_flops=121e12,
    bandwidth=300e9,
    memory_bytes=24e9,
)
