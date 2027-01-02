"""Tier 2's settings: the three models, the training run and the evaluations.

Three models of about 150 M parameters train on the same FineWeb-Edu tokens in the same order:

- `full`: a Llama-style transformer with full (causal softmax) attention in all 16 layers.
- `hybrid`: the same transformer with 12 of its 16 attention layers replaced by Gated DeltaNet
  layers, in groups of three Gated DeltaNet layers and then one attention layer (3:1), as in
  Qwen3-Next. The Gated DeltaNet layer is flash-linear-attention's.
- `gated`: `full` with the gated-attention output gate (Qiu et al., 2025): the attention output
  of each head is multiplied, element by element, by a sigmoid of a projection of the layer's
  input, before the output projection.

Everything else is the same in all three: width, depth, MLP, vocabulary, data, order, optimiser
and schedule. FLAB_SMALL=1 shrinks every size so the whole run finishes on a laptop CPU in a
few minutes; those numbers mean nothing and go to outputs/.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

SMALL = os.environ.get("FLAB_SMALL") == "1"

EOS = 50256  # GPT-2's <|endoftext|>, put between documents
VOCAB = 50304  # GPT-2's 50,257 tokens, padded to a multiple of 64 for faster matrix multiplies
ARMS = ("full", "hybrid", "gated")


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 768
    n_layer: int = 16
    n_head: int = 12  # attention heads of 64 dimensions
    mlp_hidden: int = 2048  # SwiGLU, about 8/3 of d_model
    # Gated DeltaNet: 6 heads with keys and values of 128 dimensions each, so its query, key,
    # value and output projections have the same shapes as an attention layer's (768 x 768).
    # It adds flash-linear-attention's output gate (another 768 x 768) and a few small pieces.
    gdn_heads: int = 6
    gdn_head_dim: int = 128
    vocab: int = VOCAB
    context: int = 2048
    rope_theta: float = 10_000.0
    attn_every: int = 4  # hybrid: every 4th layer is attention, the other three Gated DeltaNet


@dataclass(frozen=True)
class TrainConfig:
    tokens: int = 2_000_000_000  # per model; chosen from the timed run (see README)
    batch_seqs: int = 256  # 256 x 2,048 = 524,288 tokens per optimiser step
    micro_batch: int = 16  # sequences per forward pass; lowered on a smaller GPU
    peak_lr: float = 1e-3
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.1  # cosine decay to a tenth of the peak
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    checkpoints: int = 40  # a checkpoint (and a validation loss) every 2.5% of the steps
    val_tokens_during: int = 1_048_576  # tokens of the validation curve during training


@dataclass(frozen=True)
class EvalConfig:
    val_tokens: int = 4_194_304  # final validation loss at the training length
    long_context: int = 8192  # loss by position in long held-out documents
    long_docs: int = 200
    mqar_pairs: tuple[int, ...] = (16, 64, 256, 512, 1024)
    mqar_examples: int = 100
    needle_lengths: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)
    needle_depths: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    needle_keys: int = 20  # pass keys per (length, depth)


MODEL = ModelConfig()
TRAIN = TrainConfig()
EVAL = EvalConfig()

if SMALL:
    MODEL = replace(
        MODEL,
        d_model=64,
        n_layer=4,
        n_head=4,
        mlp_hidden=128,
        gdn_heads=2,
        gdn_head_dim=32,
        context=128,
    )
    TRAIN = replace(
        TRAIN,
        tokens=128 * 8 * 30,
        batch_seqs=8,
        micro_batch=4,
        peak_lr=3e-3,
        checkpoints=3,
        val_tokens_during=128 * 8,
    )
    EVAL = replace(
        EVAL,
        val_tokens=128 * 16,
        long_context=256,
        long_docs=4,
        mqar_pairs=(4, 16),
        mqar_examples=4,
        needle_lengths=(128, 256),
        needle_depths=(0.5,),
        needle_keys=2,
    )


def layer_types(arm: str, n_layer: int, attn_every: int = 4) -> list[str]:
    """The mixer of each layer, "attn" or "gdn", for one arm.

    `full` and `gated` use attention in every layer. `hybrid` uses Gated DeltaNet in three
    layers out of four and attention in the fourth: layers 0, 1, 2 are "gdn", layer 3 is
    "attn", and so on, so the last layer is attention. Raise ValueError for an unknown arm or
    for a depth that is not a multiple of `attn_every` in the hybrid.
    """
    # BEGIN SOLUTION
    if arm in ("full", "gated"):
        return ["attn"] * n_layer
    if arm != "hybrid":
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if n_layer % attn_every:
        raise ValueError(f"{n_layer} layers don't split into groups of {attn_every}")
    return ["attn" if (i + 1) % attn_every == 0 else "gdn" for i in range(n_layer)]
    # END SOLUTION
