"""Step 1's TinyStories pipeline, on made-up stories (no download)."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu

STORIES = [
    "Once upon a time there was a little cat.",
    "The cat liked to play in the sun.",
    "One day the cat met a dog, and they became friends.",
] * 20


def test_tokenizer_round_trips_and_ends_each_story(data):
    tok = data.train_tokenizer(STORIES, vocab_size=300)
    assert tok.token_to_id(data.EOT) == 0
    ids = data.encode(tok, STORIES[:2])
    assert ids.dtype == np.uint16
    eot = np.flatnonzero(ids == 0)
    assert len(eot) == 2 and eot[-1] == len(ids) - 1
    assert tok.decode(ids[: eot[0]].tolist()) == STORIES[0]


def test_random_batch_targets_are_the_inputs_shifted(data):
    tokens = np.arange(1000, dtype=np.uint16)
    x, y = data.random_batch(tokens, 4, 16, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y - x, torch.ones_like(x))  # consecutive tokens


def test_random_batch_repeats_with_the_same_seed(data):
    tokens = np.arange(1000, dtype=np.uint16)
    a = data.random_batch(tokens, 4, 16, torch.Generator().manual_seed(3))
    b = data.random_batch(tokens, 4, 16, torch.Generator().manual_seed(3))
    assert torch.equal(a[0], b[0])


def test_fixed_batches_are_consecutive_windows(data):
    tokens = np.arange(1000, dtype=np.uint16)
    batches = data.fixed_batches(tokens, batch=2, context=10, count=3)
    starts = [int(x[i, 0]) for x, _ in batches for i in range(2)]
    assert starts == [0, 10, 20, 30, 40, 50]
    for x, y in batches:
        assert torch.equal(x[:, 1:], y[:, :-1])


def test_fixed_batches_refuse_too_few_tokens(data):
    with pytest.raises(ValueError):
        data.fixed_batches(np.arange(100, dtype=np.uint16), batch=2, context=10, count=5)
