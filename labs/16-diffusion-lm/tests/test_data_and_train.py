import numpy as np
import pytest

pytestmark = pytest.mark.cpu


def stream_of(data, lengths):
    """A stream of stories of the given lengths (BOS plus tokens), tokens counting up from 2."""
    parts = [np.concatenate([[data.BOS], np.arange(2, 2 + n)]) for n in lengths]
    return np.concatenate(parts).astype(np.uint16)


def test_story_starts_are_the_bos_positions_with_room_for_a_window(data):
    s = stream_of(data, [200, 50, 300])
    starts = data.story_starts(s)
    assert starts.tolist() == [0, 201, 252][: len(starts)]
    assert all(s[i] == data.BOS and i + data.BLOCK <= len(s) for i in starts)
    assert 252 in starts and len(s) - 252 >= data.BLOCK


def test_clean_starts_need_one_story_for_all_128_tokens(data):
    s = stream_of(data, [200, 50, 300])
    clean = data.clean_starts(s)
    assert 0 in clean and 252 in clean and 201 not in clean  # the 50-token story is too short


def test_windows_have_bos_first_and_the_right_shape(data):
    s = stream_of(data, [200, 300])
    w = data.windows(s, data.story_starts(s))
    assert w.shape[1] == data.BLOCK and (w[:, 0] == data.BOS).all() and w.dtype == np.int64


def test_decode_drops_specials_and_reserved_ids(data, tokenizer):
    ids = tokenizer.encode("the cat is the mentor of the dog").ids
    text = data.decode(tokenizer, [data.BOS, data.MASK, *ids, data.BPE_VOCAB + 3])
    assert text == "the cat is the mentor of the dog"


def test_special_tokens_have_the_ids_the_code_assumes(tokenizer, data):
    assert tokenizer.token_to_id("<|bos|>") == data.BOS
    assert tokenizer.token_to_id("<|mask|>") == data.MASK


def test_lr_schedule_warms_up_peaks_and_ends_at_a_tenth(train):
    assert train.lr_at(0, 100, 1e-3, 10) == pytest.approx(1e-4)
    assert train.lr_at(9, 100, 1e-3, 10) == pytest.approx(1e-3)
    assert train.lr_at(100, 100, 1e-3, 10) == pytest.approx(1e-4)
    lrs = [train.lr_at(s, 100, 1e-3, 10) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:], strict=False))


def test_batch_order_is_a_repeatable_permutation(train):
    a, b = train.batch_order(50, 3), train.batch_order(50, 3)
    assert (a == b).all() and sorted(a.tolist()) == list(range(50))
    assert not (a == train.batch_order(50, 4)).all()


def test_entropy_and_distinct_ngrams(scoring):
    assert scoring.mean_token_entropy([5, 5, 5, 5]) == 0.0
    assert scoring.mean_token_entropy([1, 2, 3, 4]) == pytest.approx(1.3862944, rel=1e-5)
    assert scoring.distinct_ngrams([1, 2, 3, 4, 5], 3) == 1.0
    assert scoring.distinct_ngrams([1, 2, 1, 2, 1, 2], 2) == pytest.approx(2 / 5)
