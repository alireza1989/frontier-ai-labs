"""Step 1: how many bytes of KV cache a model needs per token, read from its config.json.

Three kinds of attention layer appear in the five models of this lab:

- Standard softmax attention (MHA or GQA). Each layer caches one key vector and one
  value vector per KV head for every token: 2 x kv_heads x head_dim numbers.
- Multi-head latent attention (MLA), in DeepSeek-V3 and in Kimi-Linear's full-attention
  layers. Each layer caches one compressed latent of `kv_lora_rank` numbers plus one
  rotary key of `qk_rope_head_dim` numbers per token, shared by all heads.
- Linear attention: Gated DeltaNet in Qwen3-Next, Kimi Delta Attention (KDA) in
  Kimi-Linear. These layers cache nothing per token. Each keeps a fixed-size state per
  sequence instead: a recurrent matrix per head and a short convolution buffer.

A hybrid model mixes linear-attention layers with a few full-attention layers, so only
its full-attention layers add bytes per token, and its linear layers add a fixed amount
per sequence.

The config is read as plain JSON. DeepSeek-V3 and Kimi-Linear ship their own Python
code for their configs; reading the JSON means none of it runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Config = dict[str, Any]


@dataclass(frozen=True)
class KVSpec:
    """What one sequence of a model keeps in memory while it generates.

    Element counts are numbers, not bytes; the byte methods multiply by a dtype size.
    """

    model: str
    kind: str  # "standard", "mla", "hybrid (linear + standard)" or "hybrid (linear + mla)"
    layers: int  # decoder layers in the model
    cache_layers: int  # layers that cache something for every token
    elems_per_token_per_layer: int  # numbers each of those layers caches per token
    conv_state_elems: int = 0  # fixed per sequence, summed over the linear-attention layers
    recurrent_state_elems: int = 0  # fixed per sequence, summed over the linear-attention layers
    recurrent_state_bytes: int = 2  # bytes per recurrent-state number (see linear_state_elems)
    max_context: int | None = None  # the longest context the config says the model handles

    @property
    def elems_per_token(self) -> int:
        """Numbers cached per token, summed over all layers."""
        return self.cache_layers * self.elems_per_token_per_layer

    def bytes_per_token(self, cache_bytes: int = 2) -> int:
        """KV cache bytes per token: 2 for a BF16 cache, 1 for an FP8 cache."""
        return self.elems_per_token * cache_bytes

    def state_bytes(self, model_bytes: int = 2) -> int:
        """Bytes of fixed linear-attention state per sequence. Zero for non-hybrid models.

        The convolution buffer is kept in the model's dtype (`model_bytes`); the recurrent
        state uses `recurrent_state_bytes`.
        """
        return self.conv_state_elems * model_bytes + (
            self.recurrent_state_elems * self.recurrent_state_bytes
        )


def head_dim(cfg: Config) -> int:
    """Size of one attention head. Some configs leave `head_dim` out; then it is
    hidden_size // num_attention_heads, as in transformers' LlamaConfig."""
    return cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]


def full_attention_layers(cfg: Config) -> list[int]:
    """0-based indices of the layers that use softmax attention (standard or MLA).

    Every model marks its layers in its own way, so read the config:
    - `layer_types`: a list with one entry per layer, "full_attention" or
      "linear_attention" (the newer transformers convention).
    - `full_attention_interval` (Qwen3-Next): every n-th layer is full attention, the
      others are linear. transformers 5.27.1 builds the list as layer i is full when
      (i + 1) % n == 0 (configuration_qwen3_next.py).
    - `linear_attn_config["full_attn_layers"]` (Kimi-Linear): a list of layer numbers
      that start at 1, not 0 (`is_kda_layer` in the model's configuration_kimi.py
      checks `layer_idx + 1`).
    - None of these: every layer is full attention.

    Raise ValueError for a layer type this calculator doesn't know, such as
    "sliding_attention", rather than guess.
    """
    # BEGIN SOLUTION
    n = cfg["num_hidden_layers"]
    if "layer_types" in cfg:
        unknown = set(cfg["layer_types"]) - {"full_attention", "linear_attention"}
        if unknown:
            raise ValueError(f"layer types not handled by this calculator: {sorted(unknown)}")
        return [i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention"]
    if "full_attention_interval" in cfg:
        every = cfg["full_attention_interval"]
        return [i for i in range(n) if (i + 1) % every == 0]
    if "linear_attn_config" in cfg:
        return sorted(layer - 1 for layer in cfg["linear_attn_config"]["full_attn_layers"])
    return list(range(n))
    # END SOLUTION


def standard_elems_per_layer(cfg: Config) -> int:
    """Numbers one standard (MHA or GQA) layer caches per token: a key and a value
    vector for each KV head. MHA configs set num_key_value_heads equal to
    num_attention_heads, or leave it out."""
    # BEGIN SOLUTION
    kv_heads = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    return 2 * kv_heads * head_dim(cfg)
    # END SOLUTION


def mla_elems_per_layer(cfg: Config) -> int:
    """Numbers one MLA layer caches per token: the compressed latent (`kv_lora_rank`)
    and the rotary key (`qk_rope_head_dim`), one copy for all heads.

    This is what a server that caches the latent stores; vLLM 0.35.0 does
    (vllm/models/kimi_k3/nvidia/mla.py: one KV head of kv_lora_rank + qk_rope_head_dim).
    A plain transformers run expands and caches full keys and values per head instead.
    num_key_value_heads in an MLA config doesn't change the latent cache. Kimi-Linear sets
    `mla_use_nope`: its rotary-key numbers are not rotated, but they are still computed
    and cached.
    """
    # BEGIN SOLUTION
    return cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]
    # END SOLUTION


def mla_as_mha_elems_per_layer(cfg: Config) -> int:
    """What an MLA layer would cache per token if it stored every head's full key and
    value, like MHA. Only for comparison: it shows how much the latent saves."""
    k_dim = cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]
    return cfg["num_attention_heads"] * (k_dim + cfg["v_head_dim"])


def linear_state_elems_per_layer(cfg: Config) -> tuple[int, int, int]:
    """(conv state numbers, recurrent state numbers, bytes per recurrent-state number)
    for one linear-attention layer, for one sequence.

    These follow the state shapes vLLM 0.35.0 allocates, in
    vllm/model_executor/layers/mamba/mamba_utils.py:

    - Gated DeltaNet (Qwen3-Next, keys `linear_num_value_heads` and so on). The short
      convolution runs over q, k and v, so it covers
      2 x key_heads x key_head_dim + value_heads x value_head_dim channels and keeps the
      last (kernel - 1) inputs of each. The recurrent state is one
      value_head_dim x key_head_dim matrix per value head. Both default to the model's
      dtype, BF16: 2 bytes.
    - Kimi Delta Attention (Kimi-Linear, key `linear_attn_config`). Same idea, with
      `num_heads` heads of `head_dim` for q, k and v alike: 3 x num_heads x head_dim conv
      channels and one head_dim x head_dim matrix per head. vLLM keeps this recurrent
      state in float32 by default: 4 bytes.
    """
    # BEGIN SOLUTION
    if "linear_num_value_heads" in cfg:  # Gated DeltaNet
        k_heads, k_dim = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
        v_heads, v_dim = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
        conv_channels = 2 * k_heads * k_dim + v_heads * v_dim
        conv = conv_channels * (cfg["linear_conv_kernel_dim"] - 1)
        return conv, v_heads * v_dim * k_dim, 2
    if "linear_attn_config" in cfg:  # Kimi Delta Attention
        lin = cfg["linear_attn_config"]
        heads, dim = lin["num_heads"], lin["head_dim"]
        conv = 3 * heads * dim * (lin["short_conv_kernel_size"] - 1)
        return conv, heads * dim * dim, 4
    raise ValueError("config has linear-attention layers of a kind this calculator doesn't know")
    # END SOLUTION


def kv_spec(cfg: Config, model: str) -> KVSpec:
    """Read a config and return what one sequence of the model caches."""
    layers = cfg["num_hidden_layers"]
    full = full_attention_layers(cfg)
    n_linear = layers - len(full)
    mla = cfg.get("kv_lora_rank") is not None
    per_layer = mla_elems_per_layer(cfg) if mla else standard_elems_per_layer(cfg)
    conv = recurrent = 0
    recurrent_bytes = 2
    if n_linear:
        conv, recurrent, recurrent_bytes = linear_state_elems_per_layer(cfg)
    kind = "mla" if mla else "standard"
    return KVSpec(
        model=model,
        kind=f"hybrid (linear + {kind})" if n_linear else kind,
        layers=layers,
        cache_layers=len(full),
        elems_per_token_per_layer=per_layer,
        conv_state_elems=n_linear * conv,
        recurrent_state_elems=n_linear * recurrent,
        recurrent_state_bytes=recurrent_bytes,
        max_context=cfg.get("max_position_embeddings") or cfg.get("model_max_length"),
    )
