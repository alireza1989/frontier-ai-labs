"""How much memory one GPU needs to train a Llama-style model, by layout.

Training keeps four things in memory:

- weights: the parameters the forward and backward passes use (BF16 here),
- gradients: one per parameter (BF16),
- optimizer state: for mixed-precision AdamW, an FP32 master copy of every weight
  plus two FP32 moments, 12 bytes per parameter,
- activations: what the forward pass saves for the backward pass. This part grows
  with the sequence length and the micro-batch size.

A layout decides how these are split across GPUs:

- DDP keeps a full copy of everything on every GPU.
- ZeRO-1 shards the optimizer state across the data-parallel GPUs, ZeRO-2 also
  shards the gradients, and ZeRO-3 also shards the weights.
- Tensor parallelism (TP) splits every weight matrix across GPUs, so all three
  static parts shrink, and some activations too. Sequence parallelism (SP) splits
  the activations TP leaves whole.

The activation formulas are from Korthikanti et al., "Reducing Activation
Recomputation in Large Transformer Models" (https://arxiv.org/abs/2205.05198),
which the Ultra-Scale Playbook uses too. They count a GPT-3-style layer in 16-bit
precision (a 4h MLP, LayerNorm, dropout), so for a Llama layer they are an estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 10**9  # decimal gigabytes, as in "8B parameters x 16 bytes = 128 GB"
GiB = 2**30  # what the playbook's charts call "GB"


@dataclass(frozen=True)
class ModelShape:
    """The sizes that decide a Llama-style model's parameter count."""

    name: str
    vocab: int
    hidden: int  # h
    layers: int  # L
    heads: int  # a, query heads
    kv_heads: int
    head_dim: int
    ffn: int  # the SwiGLU MLP's inner size
    tied_embeddings: bool  # True if the output head reuses the input embedding


# From Meta's llama-models repo (models/sku_list.py); the MLP size follows from its
# ffn_dim_multiplier and multiple_of. Each gives exactly the parameter count the
# Hugging Face Hub lists for the model. See NOTES.md.
LLAMA_1B = ModelShape("Llama-3.2-1B", 128_256, 2048, 16, 32, 8, 64, 8192, True)
LLAMA_8B = ModelShape("Llama-3.1-8B", 128_256, 4096, 32, 32, 8, 128, 14_336, False)
LLAMA_70B = ModelShape("Llama-3.1-70B", 128_256, 8192, 80, 64, 8, 128, 28_672, False)
MODELS = (LLAMA_1B, LLAMA_8B, LLAMA_70B)


def matrix_params(m: ModelShape) -> int:
    """Parameters in weight matrices: embeddings, attention, MLP and the output head.

    Tensor parallelism splits all of these across GPUs.
    """
    # BEGIN SOLUTION
    attention = m.hidden * m.heads * m.head_dim  # W_Q
    attention += 2 * m.hidden * m.kv_heads * m.head_dim  # W_K and W_V
    attention += m.heads * m.head_dim * m.hidden  # W_O
    mlp = 3 * m.hidden * m.ffn  # gate, up and down projections
    embeddings = m.vocab * m.hidden * (1 if m.tied_embeddings else 2)
    return embeddings + m.layers * (attention + mlp)
    # END SOLUTION


def norm_params(m: ModelShape) -> int:
    """Parameters in RMSNorm gains: two per layer and one at the end.

    They are tiny, and tensor parallelism keeps a full copy on every GPU.
    """
    # BEGIN SOLUTION
    return (2 * m.layers + 1) * m.hidden
    # END SOLUTION


def param_count(m: ModelShape) -> int:
    return matrix_params(m) + norm_params(m)


@dataclass(frozen=True)
class Recipe:
    """Bytes per parameter for each static part of training.

    The default is mixed-precision AdamW: BF16 weights and gradients, and an FP32 master
    copy plus two FP32 moments in the optimizer, 2 + 2 + 12 = 16 bytes per parameter.
    """

    weight_bytes: int = 2
    grad_bytes: int = 2
    master_bytes: int = 4  # FP32 copy of the weights the optimizer updates; 0 if none
    moment_bytes: int = 8  # AdamW's two moments, FP32 each

    @property
    def optimizer_bytes(self) -> int:
        return self.master_bytes + self.moment_bytes

    @property
    def bytes_per_param(self) -> int:
        return self.weight_bytes + self.grad_bytes + self.optimizer_bytes


MIXED_ADAMW = Recipe()


@dataclass(frozen=True)
class Layout:
    """How training is split across GPUs. dp x tp GPUs in all."""

    name: str
    dp: int = 1  # data-parallel GPUs
    zero: int = 0  # ZeRO stage: 0 (plain DDP), 1, 2 or 3
    tp: int = 1  # tensor-parallel GPUs
    sp: bool = False  # sequence parallelism, used with TP

    @property
    def gpus(self) -> int:
        return self.dp * self.tp


# The layouts the course asks for, each on 8 GPUs.
LAYOUTS = (
    Layout("DDP", dp=8),
    Layout("ZeRO-1", dp=8, zero=1),
    Layout("ZeRO-2", dp=8, zero=2),
    Layout("ZeRO-3", dp=8, zero=3),
    Layout("TP=8", tp=8),
    Layout("TP=8 + SP", tp=8, sp=True),
)


def params_per_gpu(m: ModelShape, tp: int = 1) -> float:
    """Parameters one GPU holds under tensor parallelism of degree `tp` (before ZeRO).

    TP splits every weight matrix into `tp` pieces and keeps the norms whole.
    """
    # BEGIN SOLUTION
    return matrix_params(m) / tp + norm_params(m)
    # END SOLUTION


def static_bytes(m: ModelShape, layout: Layout, recipe: Recipe = MIXED_ADAMW) -> dict[str, float]:
    """Bytes of weights, gradients and optimizer state on one GPU.

    Start from the parameters this GPU holds after tensor parallelism. ZeRO then divides
    the optimizer state (stage 1 and up), the gradients (stage 2 and up) and the weights
    (stage 3) by the number of data-parallel GPUs.
    """
    # BEGIN SOLUTION
    n = params_per_gpu(m, layout.tp)
    dp = layout.dp
    return {
        "weights": n * recipe.weight_bytes / (dp if layout.zero >= 3 else 1),
        "gradients": n * recipe.grad_bytes / (dp if layout.zero >= 2 else 1),
        "optimizer": n * recipe.optimizer_bytes / (dp if layout.zero >= 1 else 1),
    }
    # END SOLUTION


RECOMPUTE = ("none", "selective", "full")


def activation_bytes(
    m: ModelShape,
    seq: int,
    micro_batch: int = 1,
    tp: int = 1,
    sp: bool = False,
    recompute: str = "none",
) -> float:
    """Bytes of activations one GPU saves for the backward pass (Korthikanti et al.).

    Per layer, with s = seq, b = micro_batch, h = hidden, a = heads and t = tp:

    - none (keep everything): s*b*h*(34 + 5*a*s/h). The 34 covers the matmul inputs,
      the LayerNorm and GELU inputs and the dropout masks; the 5*a*s/h term is the
      attention scores, the softmax output and its dropout mask.
    - selective (recompute the attention scores in the backward pass): s*b*h*34.
    - full (keep only each layer's input and recompute the rest): s*b*h*2.

    TP splits the parts inside attention and the MLP: 34 becomes 10 + 24/t, and the
    attention term is divided by t. SP also splits the remaining 10, so everything
    is divided by t. Full recomputation keeps the layer input, which only SP splits.
    The embedding, output head and loss are left out, as in the playbook's charts.
    """
    if recompute not in RECOMPUTE:
        raise ValueError(f"recompute must be one of {RECOMPUTE}, not {recompute!r}")
    # BEGIN SOLUTION
    sbh = seq * micro_batch * m.hidden
    if recompute == "full":
        per_layer = 2 * sbh / (tp if sp else 1)
    else:
        linear = 34 / tp if sp else 10 + 24 / tp
        scores = 5 * m.heads * seq / (m.hidden * tp) if recompute == "none" else 0
        per_layer = sbh * (linear + scores)
    return m.layers * per_layer
    # END SOLUTION


@dataclass(frozen=True)
class Memory:
    """Bytes on one GPU, by part."""

    weights: float
    gradients: float
    optimizer: float
    activations: float

    @property
    def static(self) -> float:
        return self.weights + self.gradients + self.optimizer

    @property
    def total(self) -> float:
        return self.static + self.activations


def memory_per_gpu(
    m: ModelShape,
    layout: Layout,
    seq: int,
    micro_batch: int = 1,
    recompute: str = "selective",
    recipe: Recipe = MIXED_ADAMW,
) -> Memory:
    """Everything one GPU holds for this model, layout and batch shape."""
    static = static_bytes(m, layout, recipe)
    acts = activation_bytes(m, seq, micro_batch, layout.tp, layout.sp, recompute)
    return Memory(static["weights"], static["gradients"], static["optimizer"], acts)
