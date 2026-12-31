"""Tier 1's parts that need no GPU: the answer check, the decoding rules, the batched decoder with
a fake model, throughput and the crossover, and the pins the brief's checks name.

The decoder's agreement with Fast-dLLM's own code is not tested here (that needs Fast-dLLM's
model files and transformers 4.49.0): `./run.sh smoke` checks it on small random models, and
step 5 on the real ones.
"""

import json

import pytest
import torch

pytestmark = pytest.mark.cpu


# The answer check, the same for every model


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("16 - 3 - 4 = 9 eggs, 9 * 2 = 18.\nThe answer is 18", 18.0),
        ("The answer is: $1,250.", 1250.0),
        ("So the answer is **42**.", 42.0),
        ("First 3, then 7. The answer is -5 degrees.", -5.0),
        ("The answer is 2.50 and not 3", 2.5),
        ("No marker here, but 10 apples then 12 apples", 12.0),
        ("I don't know", None),
    ],
)
def test_extract_answer(gsm8k, reply, expected):
    assert gsm8k.extract_answer(reply) == expected


def test_gold_answer_and_is_correct(gsm8k):
    gold = gsm8k.gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 1,072")
    assert gold == 1072.0
    assert gsm8k.is_correct("The answer is 1072.", gold)
    assert gsm8k.is_correct("The answer is 1,072.00", gold)
    assert not gsm8k.is_correct("The answer is 1071", gold)


def test_every_model_gets_the_same_message(gsm8k):
    message = gsm8k.prompt("  How many legs do 3 cats have?\n")
    assert message.startswith("How many legs do 3 cats have?\n")
    assert "The answer is N" in message


def test_fingerprint_changes_with_the_problems_or_the_prompt(gsm8k, monkeypatch):
    a = [{"question": "q1"}, {"question": "q2"}]
    assert gsm8k.fingerprint(a) == gsm8k.fingerprint([dict(p) for p in a])
    assert gsm8k.fingerprint(a) != gsm8k.fingerprint(a[:1])
    before = gsm8k.fingerprint(a)
    monkeypatch.setattr(gsm8k, "PROMPT", gsm8k.PROMPT + " Be brief.")
    assert gsm8k.fingerprint(a) != before


# The decoding rules


def logits_from_probs(probs):
    return torch.log(torch.tensor(probs, dtype=torch.float64))


def test_threshold_picks_confident_masked_positions_and_at_least_one(decode):
    # 2 rows, 4 positions, 3 tokens. Row 0: positions 0 and 2 are confident; position 0 is not
    # masked. Row 1: nothing is confident, so only its most confident masked position.
    probs = [
        [[0.95, 0.03, 0.02], [0.4, 0.3, 0.3], [0.02, 0.96, 0.02], [0.5, 0.25, 0.25]],
        [[0.4, 0.3, 0.3], [0.5, 0.3, 0.2], [0.34, 0.33, 0.33], [0.6, 0.2, 0.2]],
    ]
    masked = torch.tensor([[False, True, True, True], [True, True, True, True]])
    tokens, chosen = decode.choose_tokens(logits_from_probs(probs), masked, 0.9)
    assert chosen.tolist() == [[False, False, True, False], [False, False, False, True]]
    assert tokens[0, 2] == 1 and tokens[1, 3] == 0


def test_a_row_with_no_mask_chooses_nothing(decode):
    probs = [[[0.99, 0.005, 0.005], [0.99, 0.005, 0.005]]]
    masked = torch.tensor([[False, False]])
    _, chosen = decode.choose_tokens(logits_from_probs(probs), masked, 0.9)
    assert not chosen.any()


def test_quota_picks_the_k_most_confident_masked(decode):
    probs = [[[0.5, 0.5, 0.0001], [0.9, 0.05, 0.05], [0.7, 0.2, 0.1], [0.99, 0.005, 0.005]]]
    masked = torch.tensor([[True, True, True, False]])
    _, chosen = decode.choose_tokens(logits_from_probs(probs), masked, None, torch.tensor([2]))
    assert chosen.tolist() == [[False, True, True, False]]


def test_num_transfer_tokens_splits_like_llada(decode):
    q = decode.num_transfer_tokens(torch.tensor([32, 10, 0]), 4)
    assert q.tolist() == [[8, 8, 8, 8], [3, 3, 2, 2], [0, 0, 0, 0]]


def test_block_logits_with_and_without_the_shift(decode):
    raw = torch.arange(10).view(1, 10, 1)  # the logits at index i are just i
    assert decode.block_logits(raw, 0, 4, 3, shift=False).flatten().tolist() == [4, 5, 6]
    assert decode.block_logits(raw, 0, 4, 3, shift=True).flatten().tolist() == [3, 4, 5]
    # a cached pass starts at the block: its first position falls back to index 0
    assert decode.block_logits(raw, 4, 4, 3, shift=True).flatten().tolist() == [0, 0, 1]


def test_settings_label_matches_measure(decode, measure):
    for setting in measure.grid():
        assert decode.Settings(gen_length=256, **setting).label == measure.label(setting)
    with pytest.raises(ValueError):
        decode.Settings(gen_length=100, block_length=32)


def test_cut_at_stop_counts_the_stop_token(decode):
    assert decode.cut_at_stop([5, 6, 2, 9, 2], [2]) == ([5, 6], 3, True)
    assert decode.cut_at_stop([5, 6, 7], [2]) == ([5, 6, 7], 3, False)


# The batched decoder, with a fake model whose prediction depends only on the position


class FakeModel:
    """Predicts token (position % 7) + 10 everywhere, with probability `confidence`. Position 0
    of the answer is a stop token when `stop_at` says so. It keeps track of the absolute position
    of what each call runs, so all three cache settings give the same answer."""

    VOCAB = 20
    mask_id, pad_id, stop_ids = 19, 0, [1]
    device = torch.device("cpu")
    conf_dtype = torch.float64

    def __init__(self, confidence=0.99, shift=False, stop_at=None):
        self.confidence, self.shift, self.first_token_only = confidence, shift, shift
        self.stop_at, self.key_masks, self.calls = stop_at, [], 0

    def target(self, pos):
        if self.stop_at is not None and pos >= self.stop_at:
            return 1
        return pos % 7 + 10

    def logits(self, positions):
        rest = (1 - self.confidence) / (self.VOCAB - 1)
        probs = torch.full((len(positions), self.VOCAB), rest, dtype=torch.float64)
        for i, p in enumerate(positions):
            probs[i, self.target(p + 1 if self.shift else p)] = self.confidence
        return probs.log()

    def run(self, x, past=None, replace=None, key_mask=None, use_cache=True):
        self.calls += 1
        self.key_masks.append(key_mask)
        if replace is not None:
            offset = int(replace[0].nonzero()[0])
        else:
            offset = past["len"] if past is not None else 0
        positions = list(range(offset, offset + x.shape[1]))
        raw = self.logits(positions).unsqueeze(0).expand(x.shape[0], -1, -1)
        return raw, ({"len": offset + x.shape[1]} if use_cache else None)

    def truncate(self, past, end):
        return {"len": end}

    def replace_mask(self, batch, length, start, end):
        mask = torch.zeros(batch, length, dtype=torch.bool)
        mask[:, start:end] = True
        return mask


def expected_answer(model, width, gen):
    return [model.target(width + i) for i in range(gen)]


@pytest.mark.parametrize("cache", ["none", "prefix", "dual"])
@pytest.mark.parametrize("shift", [False, True])
def test_confident_model_fills_a_block_per_pass(decode, cache, shift):
    model = FakeModel(confidence=0.99, shift=shift)
    s = decode.Settings(gen_length=16, block_length=4, threshold=0.9, cache=cache, stop_early=False)
    out = decode.generate(model, [[3, 4, 5]], s)
    assert out["tokens"][0] == expected_answer(model, 3, 16)
    # one pass a block; a shifted model fills only the first position on the block's first pass
    assert out["passes"] == (8 if shift else 4)
    assert model.calls == out["passes"]


@pytest.mark.parametrize("cache", ["none", "prefix", "dual"])
def test_unsure_model_fills_one_token_per_pass(decode, cache):
    model = FakeModel(confidence=0.5)
    s = decode.Settings(gen_length=8, block_length=4, threshold=0.9, cache=cache, stop_early=False)
    out = decode.generate(model, [[3, 4, 5]], s)
    assert out["tokens"][0] == expected_answer(model, 3, 8)
    assert out["passes"] == 8


def test_fixed_steps_fill_gen_length_over_steps_per_pass(decode):
    model = FakeModel(confidence=0.5)
    s = decode.Settings(
        gen_length=16, block_length=8, threshold=None, steps=8, cache="dual", stop_early=False
    )
    out = decode.generate(model, [[3, 4, 5]], s)
    assert out["tokens"][0] == expected_answer(model, 3, 16)
    assert out["passes"] == 8


def test_padding_is_masked_and_prompts_are_kept(decode):
    model = FakeModel()
    s = decode.Settings(gen_length=8, block_length=4, threshold=0.9, cache="dual", stop_early=False)
    out = decode.generate(model, [[3, 4, 5, 6], [7, 8]], s)
    mask = model.key_masks[0]
    assert mask[0].all()
    assert mask[1].tolist() == [False, False] + [True] * 10
    # both answers start after the longest prompt (width 4) in the padded batch
    assert out["tokens"][0] == out["tokens"][1] == expected_answer(model, 4, 8)


def test_no_key_mask_when_no_row_is_padded(decode):
    model = FakeModel()
    s = decode.Settings(gen_length=4, block_length=4, cache="dual")
    decode.generate(model, [[3, 4], [5, 6]], s)
    assert all(m is None for m in model.key_masks)


def test_stop_early_skips_the_blocks_after_every_stop(decode):
    model = FakeModel(stop_at=3 + 6)  # the 7th answer token is a stop token
    s = decode.Settings(gen_length=32, block_length=4, threshold=0.9, cache="dual", stop_early=True)
    out = decode.generate(model, [[3, 4, 5]], s)
    assert out["blocks"] == 2  # the stop is in the second block
    kept, n, stopped = decode.cut_at_stop(out["tokens"][0], model.stop_ids)
    assert stopped and n == 7 and kept == expected_answer(model, 3, 6)
    full = decode.generate(
        model, [[3, 4, 5]], decode.Settings(32, 4, 0.9, cache="dual", stop_early=False)
    )
    assert decode.cut_at_stop(full["tokens"][0], model.stop_ids)[0] == kept


# Throughput, units and the crossover


def test_summarize_and_throughput(measure):
    records = [
        {"correct": True, "stopped": True},
        {"correct": False, "stopped": False},
        {"correct": True, "stopped": True},
    ]
    waves = [{"size": 2, "seconds": 2.0, "tokens": 300}, {"size": 1, "seconds": 1.0, "tokens": 150}]
    s = measure.summarize(records, waves)
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["tokens_per_second"] == pytest.approx(150.0) == measure.throughput(waves)
    assert s["truncated"] == 1


def test_crossover(measure):
    ar = {1: 80, 2: 150, 4: 300, 8: 600}
    dllm = {1: 120, 2: 180, 4: 250, 8: 300}
    assert measure.crossover(ar, dllm) == {
        "batch_sizes": [1, 2, 4, 8],
        "dllm_ahead_at_smallest": True,
        "ar_overtakes_at": 4,
    }
    assert measure.crossover(ar, {b: 1000 for b in ar})["ar_overtakes_at"] is None
    ahead = measure.crossover(ar, {b: 10 for b in ar})
    assert ahead["ar_overtakes_at"] == 1 and not ahead["dllm_ahead_at_smallest"]


def test_grid_covers_the_brief_sweep(measure):
    grid = measure.grid()
    assert measure.DEFAULT in grid
    assert {g["threshold"] for g in grid if g["block_length"] == 32} == set(measure.THRESHOLDS)
    assert {g["block_length"] for g in grid if g["threshold"] == 0.9} == {8, 16, 32, 64}
    assert all(g["cache"] == "dual" for g in grid)
    assert all(measure.GEN_LENGTH % g["block_length"] == 0 for g in grid)


def test_units_are_skipped_unless_forced(measure, tmp_path, monkeypatch):
    path = measure.unit_path(tmp_path, "llada", "dual-b32-t0.9", 32)
    assert path.name == "llada_dual-b32-t0.9_bs32.json"
    assert not measure.skip(path)
    path.write_text(json.dumps({"result": {"x": 1}}))
    assert measure.skip(path)
    monkeypatch.setenv("FLAB_FORCE", "1")
    assert not measure.skip(path)
    assert measure.read_units(tmp_path) == [{"x": 1}]


def test_parse_prometheus_sums_label_sets(measure):
    text = "\n".join(
        [
            "# HELP vllm:spec_decode_num_drafts_total Number of drafts.",
            'vllm:spec_decode_num_drafts_total{engine="0",model_name="model"} 40.0',
            'vllm:spec_decode_num_drafts_total{engine="1",model_name="model"} 2.0',
            'vllm:spec_decode_num_accepted_tokens_total{model_name="model"} 93.0',
            "vllm:other_total 5",
        ]
    )
    names = ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_accepted_tokens_total"]
    assert measure.parse_prometheus(text, names) == {names[0]: 42.0, names[1]: 93.0}


# Pins and server command lines


def test_models_and_data_are_pinned_to_commits(fastdllm, measure, gsm8k, step8):
    revisions = [m["revision"] for m in fastdllm.MODELS.values()]
    revisions += [fastdllm.FASTDLLM_COMMIT, measure.AR_REVISION, gsm8k.REVISION]
    revisions += [step8.TARGET["revision"], *(d["revision"] for d in step8.DRAFTS.values())]
    assert all(len(r) == 40 and int(r, 16) >= 0 for r in revisions)


def test_step8_uses_the_drafters_the_brief_names_at_one_concurrency_list(step8):
    assert step8.TARGET["repo"] == "Qwen/Qwen3-8B"
    assert step8.DRAFTS["dflash"]["repo"] == "z-lab/Qwen3-8B-DFlash-b16"
    assert step8.DRAFTS["eagle3"]["repo"] == "RedHatAI/Qwen3-8B-speculator.eagle3"
    assert step8.VARIANTS == ("none", "eagle3", "dflash")


def test_vllm_command_pins_the_revision(serve):
    cmd = serve.command("Qwen/Qwen2.5-7B-Instruct", "abc123", extra=["--x", "1"])
    assert cmd[1:3] == ["serve", "Qwen/Qwen2.5-7B-Instruct"]
    assert cmd[cmd.index("--revision") + 1] == "abc123"
    assert cmd[cmd.index("--tokenizer-revision") + 1] == "abc123"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"  # no repetition penalty
    assert cmd[-2:] == ["--x", "1"]
    spec = serve.speculative_config("dflash", "z-lab/Qwen3-8B-DFlash-b16", "def456", 15)
    assert spec[0] == "--speculative-config"
    assert json.loads(spec[1]) == {
        "method": "dflash",
        "model": "z-lab/Qwen3-8B-DFlash-b16",
        "revision": "def456",
        "num_speculative_tokens": 15,
    }


def test_gzipped_units_are_read_and_count_as_done(measure, tmp_path):
    import gzip

    path = measure.unit_path(tmp_path, "qwen", "vllm", 1)
    gz = path.with_name(path.name + ".gz")
    gz.write_bytes(gzip.compress(json.dumps({"result": {"x": 2}}).encode()))
    assert measure.skip(path)
    assert measure.read_units(tmp_path) == [{"x": 2}]


def test_format_check_compares_each_unit_with_its_own_problem_count(measure):
    def expected(n):
        return f"hash-{n}"

    def unit(n, h, model="llada"):
        return {
            "model": model,
            "label": "x",
            "batch_size": 1,
            "format": h,
            "records": [{"id": i} for i in range(n)],
        }

    ok = measure.check_formats([unit(50, "hash-50"), unit(200, "hash-200", "qwen")], expected)
    assert ok["same_prompt_and_extraction_everywhere"]
    assert ok["units_by_problem_count"] == {50: 1, 200: 1}
    bad = measure.check_formats([unit(50, "hash-50"), unit(200, "other", "qwen")], expected)
    assert bad["mismatched"] == ["qwen_x_1"]
    shuffled = unit(3, "hash-3")
    shuffled["records"].reverse()
    assert measure.check_formats([shuffled], expected)["mismatched"] == ["llada_x_1"]
