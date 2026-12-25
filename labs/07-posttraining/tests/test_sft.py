"""Step 1: the data files mlx-lm reads, the instruction checks and the fixed prompts."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

RESULTS = sorted((Path(__file__).parent.parent / "results").glob("step1_sft_lora*.json"))


def row(*messages, category="Generation"):
    return {
        "prompt": messages[0][1],
        "prompt_id": "x",
        "category": category,
        "messages": [{"role": r, "content": c, "extra": 1} for r, c in messages],
    }


def test_record_keeps_only_role_and_content(sft_data):
    record = sft_data.to_record(
        row(("system", "Be brief."), ("user", "Hi?"), ("assistant", "Hello."))
    )
    assert record == {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi?"},
            {"role": "assistant", "content": "Hello."},
        ]
    }


def test_records_that_cannot_be_learned_from_are_dropped(sft_data):
    assert sft_data.to_record(row(("user", "Hi?"))) is None  # no answer
    assert (
        sft_data.to_record(row(("user", "Hi?"), ("assistant", "Hello."), ("user", "Bye?"))) is None
    )
    assert sft_data.to_record(row(("user", "Hi?"), ("tool", "{}"), ("assistant", "x"))) is None
    long = "x" * (sft_data.MAX_CHARS + 1)
    assert sft_data.to_record(row(("user", "Hi?"), ("assistant", long))) is None


def test_files_are_where_mlx_lm_looks(sft_data, tmp_path):
    train = [
        {
            "messages": [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": "a é"},
            ]
        }
        for i in range(3)
    ]
    valid = train[:1]
    paths = sft_data.write_dataset(tmp_path / "data", train, valid)
    assert sorted(p.name for p in paths) == ["train.jsonl", "valid.jsonl"]
    lines = (tmp_path / "data" / "train.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == train
    assert len((tmp_path / "data" / "valid.jsonl").read_text().splitlines()) == 1


def test_mlx_lm_reads_both_files(sft_data, tmp_path):
    """mlx-lm's own loader (0.32.2) finds train and valid and treats them as chat data."""
    pytest.importorskip("mlx_lm")
    from types import SimpleNamespace

    from mlx_lm.tuner.datasets import ChatDataset, load_local_dataset

    train = [
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    ] * 4
    sft_data.write_dataset(tmp_path, train, train[:2])
    config = SimpleNamespace(mask_prompt=True, chat_feature="messages")
    tr, va, te = load_local_dataset(tmp_path, tokenizer=None, config=config)
    assert (len(tr), len(va), len(te)) == (4, 2, 0)
    assert isinstance(tr, ChatDataset)


def test_sample_is_deterministic(sft_data):
    rows = [row(("user", f"q{i}"), ("assistant", "a")) for i in range(50)]
    assert sft_data.sample(rows, 10, seed=0) == sft_data.sample(rows, 10, seed=0)
    assert sft_data.sample(rows, 10, seed=0) != sft_data.sample(rows, 10, seed=1)


@pytest.mark.parametrize(
    "check,args,good,bad",
    [
        ("all_lowercase", {}, "red leaves fall down", "Red leaves fall"),
        ("all_uppercase", {}, "PARIS.", "Paris."),
        ("bullet_count", {"n": 3}, "- a\n- b\n\n- c", "Here:\n- a\n- b\n- c"),
        ("max_words", {"n": 5}, "one two three four", "one two three four five"),
        (
            "json_keys",
            {"keys": ["name", "age"]},
            '```json\n{"age": 3, "name": "A"}\n```',
            '{"name": "A"}',
        ),
        ("no_commas", {}, "Sun and sea.", "Sun, sea."),
        (
            "ends_with",
            {"phrase": "Keep going."},
            "You can do it. Keep going.  ",
            "Keep going. You can.",
        ),
        ("paragraph_count", {"n": 2}, "One.\n\nTwo.", "One.\nStill one."),
        ("angle_title", {}, "Try <<Crumb & Co>>!", "Try <Crumb>!"),
        (
            "keyword_count",
            {"word": "whistle", "n": 2},
            "Whistle, then whistle.",
            "whistles and a whistle",
        ),
    ],
)
def test_instruction_checks_on_hand_written_answers(instructions, check, args, good, bad):
    assert instructions.CHECKS[check](good, **args)
    assert not instructions.CHECKS[check](bad, **args)


def test_an_empty_think_block_is_ignored(instructions):
    prompt = {"check": "all_uppercase", "args": {}}
    assert instructions.score(prompt, "<think>\n\n</think>\n\nPARIS")


def test_every_prompt_names_a_known_check(instructions):
    prompts = instructions.load_prompts()
    assert len(prompts) == 10
    assert len({p["id"] for p in prompts}) == len(prompts)
    for p in prompts:
        instructions.CHECKS[p["check"]]("", **p["args"])  # the arguments fit the check


@pytest.mark.skipif(not RESULTS, reason="step 1 has no committed result yet")
@pytest.mark.parametrize("result", RESULTS, ids=lambda p: p.name)
def test_prompts_are_the_ones_used_in_the_committed_runs(instructions, result):
    """The course asks for prompts fixed before training, so prompts.json can't change later."""
    recorded = json.loads(result.read_text())["result"]["prompts_sha256"]
    assert instructions.prompts_sha256() == recorded


def tiny_qwen3():
    from mlx_lm.models import qwen3

    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=2,
        max_position_embeddings=64,
        head_dim=8,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    return qwen3.Model(args)


def lora_layer_names(model):
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

    kinds = (LoRALinear, LoRAEmbedding)
    return {name for name, m in model.named_modules() if isinstance(m, kinds)}


def test_lora_config_adds_only_the_embedding_to_mlx_lm_defaults(step1):
    """Step 1's config file must give the layers mlx-lm picks by default, plus the embedding."""
    pytest.importorskip("mlx_lm")
    from mlx_lm.lora import CONFIG_DEFAULTS
    from mlx_lm.tuner.utils import linear_to_lora_layers

    defaults = CONFIG_DEFAULTS["lora_parameters"]
    params = step1.lora_config(True)["lora_parameters"]
    assert {k: params[k] for k in defaults} == defaults  # same rank, scale and dropout
    assert step1.lora_config(False) is None

    plain, ours = tiny_qwen3(), tiny_qwen3()
    linear_to_lora_layers(plain, 2, defaults)
    linear_to_lora_layers(ours, 2, params)
    assert lora_layer_names(ours) == lora_layer_names(plain) | {"model.embed_tokens"}
