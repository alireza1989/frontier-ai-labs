"""Step 1 checks: KV bytes per token from config.json, for each kind of attention.

The configs below hold only the fields the calculator reads, copied from each model's
config.json at the commit pinned in solution/hub.py:
https://huggingface.co/<repo>/blob/<commit>/config.json
"""

import pytest

QWEN3_8B = {
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 40960,
}

DEEPSEEK_V3 = {
    "hidden_size": 7168,
    "num_attention_heads": 128,
    "num_hidden_layers": 61,
    "num_key_value_heads": 128,
    "kv_lora_rank": 512,
    "q_lora_rank": 1536,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "num_nextn_predict_layers": 1,
    "max_position_embeddings": 163840,
}

QWEN3_NEXT = {
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_hidden_layers": 48,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
}

KIMI_LINEAR = {
    "hidden_size": 2304,
    "num_attention_heads": 32,
    "num_hidden_layers": 27,
    "num_key_value_heads": 32,
    "head_dim": 72,
    "kv_lora_rank": 512,
    "q_lora_rank": None,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "mla_use_nope": True,
    "linear_attn_config": {
        "full_attn_layers": [4, 8, 12, 16, 20, 24, 27],
        "kda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26],
        "head_dim": 128,
        "num_heads": 32,
        "short_conv_kernel_size": 4,
    },
    "model_max_length": 1048576,
}

pytestmark = pytest.mark.cpu


def test_qwen3_8b_matches_the_course(kv_calc):
    # The course: 2 x 36 layers x 8 KV heads x 128 x 2 bytes = 147,456 bytes = 144 KiB.
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    assert spec.kind == "standard"
    assert spec.cache_layers == 36
    assert spec.bytes_per_token(2) == 147_456
    assert spec.bytes_per_token(2) == 144 * 1024
    assert spec.state_bytes() == 0
    assert spec.max_context == 40960


def test_fp8_cache_halves_the_bytes(kv_calc):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    assert spec.bytes_per_token(1) * 2 == spec.bytes_per_token(2)


def test_head_dim_falls_back_to_hidden_size_over_heads(kv_calc):
    # Some configs leave head_dim out.
    cfg = {
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_hidden_layers": 32,
    }
    assert kv_calc.head_dim(cfg) == 128
    assert kv_calc.kv_spec(cfg, "no head_dim").bytes_per_token(2) == 2 * 32 * 8 * 128 * 2


def test_mha_config_without_kv_heads_uses_every_head(kv_calc):
    cfg = {"hidden_size": 512, "num_attention_heads": 8, "num_hidden_layers": 4}
    assert kv_calc.standard_elems_per_layer(cfg) == 2 * 8 * 64


def test_deepseek_v3_caches_the_latent_and_rotary_key(kv_calc):
    spec = kv_calc.kv_spec(DEEPSEEK_V3, "deepseek-ai/DeepSeek-V3")
    assert spec.kind == "mla"
    # 512 latent + 64 rotary numbers per layer, whatever num_key_value_heads says.
    assert spec.elems_per_token_per_layer == 576
    # The multi-token-prediction layer is not one of the 61.
    assert spec.cache_layers == 61
    assert spec.bytes_per_token(2) == 61 * 576 * 2
    # Caching full keys (192) and values (128) for all 128 heads would be ~71x more.
    as_mha = 61 * kv_calc.mla_as_mha_elems_per_layer(DEEPSEEK_V3) * 2
    assert as_mha == 61 * 128 * (192 + 128) * 2
    assert round(as_mha / spec.bytes_per_token(2)) == 71


def test_qwen3_next_counts_only_its_full_attention_layers(kv_calc):
    spec = kv_calc.kv_spec(QWEN3_NEXT, "Qwen/Qwen3-Next-80B-A3B-Instruct")
    assert spec.kind == "hybrid (linear + standard)"
    assert kv_calc.full_attention_layers(QWEN3_NEXT) == list(range(3, 48, 4))
    assert spec.cache_layers == 12
    assert spec.bytes_per_token(2) == 12 * 2 * 2 * 256 * 2
    # 36 Gated DeltaNet layers, each with a (2*16*128 + 32*128) x 3 conv state and a
    # 32 x 128 x 128 recurrent state, both BF16 by default in vLLM 0.35.0.
    assert spec.conv_state_elems == 36 * (2 * 16 * 128 + 32 * 128) * 3
    assert spec.recurrent_state_elems == 36 * 32 * 128 * 128
    assert spec.recurrent_state_bytes == 2
    assert spec.state_bytes() == (spec.conv_state_elems + spec.recurrent_state_elems) * 2


def test_kimi_linear_counts_layers_from_one(kv_calc):
    spec = kv_calc.kv_spec(KIMI_LINEAR, "moonshotai/Kimi-Linear-48B-A3B-Instruct")
    assert spec.kind == "hybrid (linear + mla)"
    assert kv_calc.full_attention_layers(KIMI_LINEAR) == [3, 7, 11, 15, 19, 23, 26]
    assert spec.bytes_per_token(2) == 7 * 576 * 2
    # 20 KDA layers: a 3 x 32 x 128 x 3 conv state in BF16 and a 32 x 128 x 128
    # recurrent state that vLLM 0.35.0 keeps in float32.
    assert spec.conv_state_elems == 20 * 3 * 32 * 128 * 3
    assert spec.recurrent_state_elems == 20 * 32 * 128 * 128
    assert spec.state_bytes() == spec.conv_state_elems * 2 + spec.recurrent_state_elems * 4
    assert spec.max_context == 1048576


def test_layer_types_list_is_read(kv_calc):
    cfg = dict(
        QWEN3_NEXT, num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2
    )
    del cfg["full_attention_interval"]
    assert kv_calc.full_attention_layers(cfg) == [1, 3]


def test_unknown_layer_type_is_an_error(kv_calc):
    cfg = dict(QWEN3_8B, num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"])
    with pytest.raises(ValueError):
        kv_calc.kv_spec(cfg, "sliding")
