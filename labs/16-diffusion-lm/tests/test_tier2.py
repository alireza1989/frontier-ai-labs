"""Tier 2's parts that need no GPU: step 10's reading of d1's reward log and of lab 08's run, and
step 11's data packing for block diffusion and its answer cut.

The training and decoding themselves (d1's trainer, Fast-dLLM v2's model code) need CUDA and
their own environments (tier2-d1/, tier2-fdv2/), so they are not tested here.
"""

import re
from pathlib import Path

import pytest
from conftest import load

pytestmark = pytest.mark.cpu

LAB = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def d1():
    return load("d1")


@pytest.fixture(scope="module")
def blockdiff():
    return load("blockdiff")


def call(rank, rewards, seconds):
    return {"rank": rank, "rewards": rewards, "train_seconds": seconds, "time": seconds}


def test_rollouts_group_the_ith_call_of_every_rank(d1):
    calls = [
        call(0, [1.0, 0.1, 0, 0, 0, 0], 10),
        call(1, [0.1] * 6, 11),
        call(0, [1.0] * 6, 50),
        call(1, [1.0, 1.0, 1.0, 0, 0, 0], 52),
        call(0, [0.0] * 6, 90),  # rank 1 has not logged its third call yet: no third rollout
    ]
    rows = d1.rollouts(calls)
    assert len(rows) == 2
    assert [r["completions_so_far"] for r in rows] == [12, 24]
    assert rows[0]["correct_rate"] == pytest.approx(1 / 12)
    assert rows[0]["answer_block_rate"] == pytest.approx(8 / 12)
    assert rows[0]["reward_mean"] == pytest.approx((1.0 + 7 * 0.1) / 12)
    assert rows[1]["correct_rate"] == pytest.approx(9 / 12)
    assert rows[1]["hours"] == pytest.approx(52 / 3600)
    assert d1.rollouts([]) == []


def test_window_means_and_first_last(d1):
    rows = [{"x": float(i)} for i in range(5)]
    assert d1.window_means(rows, "x", 2) == [0.5, 2.5, 4.0]
    fl = d1.first_last(rows, "x", 2)
    assert (fl["first"], fl["last"], fl["change"]) == (0.5, 3.5, 3.0)


def test_true_micro_steps_undoes_the_restart(d1):
    # step 10's run: a 16-step probe (rounds at micro-steps 0-1 and 16-17), then a resume whose
    # counter restarted at 0 although it was at micro-step 32
    logged = [0, 1, 16, 17, 0, 1, 16, 17, 2896, 2897]
    assert d1.true_micro_steps(logged) == [0, 1, 16, 17, 32, 33, 48, 49, 2928, 2929]
    assert d1.true_micro_steps([0, 1, 16, 17]) == [0, 1, 16, 17]


def test_d1_batch_and_pins(d1):
    # d1's config: 6 completions per micro-batch, 2 micro-batches per step, on every GPU
    assert d1.completions_per_step(8) == 96
    assert d1.completions_per_step(4) == 48
    for sha in (d1.D1_COMMIT, d1.LLADA_REVISION, load("step10").COUNTDOWN_REVISION):
        assert re.fullmatch(r"[0-9a-f]{40}", sha)


def test_lab08_rollouts_read(d1):
    step10 = load("step10")
    rows = step10.lab08_rollouts()
    assert len(rows) == 50 and rows[-1]["completions_so_far"] == 50 * 256
    assert rows[0]["correct_rate"] < 0.05 < rows[-1]["correct_rate"]
    hours = [r["gpu_hours"] for r in rows]
    assert hours == sorted(hours) and 0.5 < hours[-1] < 1.0


class FakeTokenizer:
    """One token per character (its code point); the chat template is plain text."""

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        text += "<assistant>" if add_generation_prompt else ""
        return [ord(c) for c in text] if tokenize else text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_encode_trains_on_the_answer_only(blockdiff):
    ids, targets = blockdiff.encode(FakeTokenizer(), "hi", "ok")
    text = "".join(chr(i) for i in ids)
    assert text == f"<system>{blockdiff.SYSTEM}<user>hi<assistant>ok<|im_end|>\n"
    trained = "".join(chr(i) for i, t in zip(ids, targets, strict=True) if t)
    assert trained == "ok<|im_end|>\n"


def test_pack_pads_each_sample_to_whole_blocks(blockdiff):
    mask = -1
    samples = [
        ([1] * 5, [False, False, True, True, True]),
        ([2] * 9, [True] * 9),
        ([3] * 4, [True] * 4),
    ]
    rows, targets = blockdiff.pack(samples, seq_len=8, block=4, mask_id=mask)
    flat = [x for r in rows for x in r]
    flat_t = [x for r in targets for x in r]
    # 5 -> 8, 9 -> 12, 4 -> 4: 24 tokens, three rows of 8
    assert len(rows) == 3 and all(len(r) == 8 for r in rows)
    assert flat == [1] * 5 + [mask] * 3 + [2] * 9 + [mask] * 3 + [3] * 4
    assert not any(t for x, t in zip(flat, flat_t, strict=True) if x == mask)
    assert sum(flat_t) == 3 + 9 + 4
    # every block of 4 holds one sample only
    for i in range(0, len(flat), 4):
        assert len({x for x in flat[i : i + 4] if x != mask}) <= 1


def test_pack_without_blocks_and_row_limit(blockdiff):
    samples = [([i] * 3, [True] * 3) for i in range(10)]
    rows, _ = blockdiff.pack(samples, seq_len=4, block=None, mask_id=-1)
    assert len(rows) == 7 and rows[0] == [0, 0, 0, 1]  # 30 tokens: 7 rows, 2 dropped
    rows, _ = blockdiff.pack(iter(samples), seq_len=4, block=None, mask_id=-1, max_rows=2)
    assert len(rows) == 2
    with pytest.raises(ValueError):
        blockdiff.pack(samples, seq_len=6, block=4, mask_id=-1)


def test_step11_cut_and_save_points(blockdiff):
    step11 = load("step11")
    stop = blockdiff.STOP_ID
    assert step11.cut([5, 6, stop, 7]) == ([5, 6, stop], True)
    long = [5] * (step11.MAX_NEW + 10)
    assert step11.cut(long) == (long[: step11.MAX_NEW], False)
    assert blockdiff.save_points(600) == [75, 150, 300]
    assert blockdiff.SEQ_LEN % blockdiff.BLOCK == 0 and blockdiff.BLOCK % blockdiff.SUB_BLOCK == 0
    for sha in (
        blockdiff.BASE_REVISION,
        blockdiff.REF_REVISION,
        blockdiff.DATA_REVISION,
        blockdiff.FASTDLLM_COMMIT,
    ):
        assert re.fullmatch(r"[0-9a-f]{40}", sha)


def test_d1_accelerate_config_keeps_d1_settings(tmp_path, monkeypatch):
    step10 = load("step10")
    root = tmp_path / "d1"
    (root / "diffu-grpo").mkdir(parents=True)
    (root / "diffu-grpo" / "accelerate.yaml").write_text("zero_stage: 2\nnum_processes: 8\n")
    monkeypatch.setattr(step10, "WORK", tmp_path / "work")
    path = step10.accelerate_config(root, 4)
    assert path.read_text() == "zero_stage: 2\nnum_processes: 4\n"
    assert path.is_absolute()  # the command runs in d1's folder
