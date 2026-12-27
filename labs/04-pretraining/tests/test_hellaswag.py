"""HellaSwag scoring: the two ways to pick an ending, and the dataset's own text cleanup."""

import pytest

pytestmark = pytest.mark.cpu


def test_unnormalised_pick_prefers_the_short_ending(hellaswag):
    sums, n = [-6.0, -9.0, -12.0, -20.0], [3, 6, 12, 5]
    assert hellaswag.pick(sums, n, normalise=False) == 0


def test_normalised_pick_does_not_punish_length(hellaswag):
    # per token: -3.0, -1.5, -1.0, -4.0. The 12-token ending wins; its total is the lowest but one.
    sums, n = [-6.0, -9.0, -12.0, -20.0], [2, 6, 12, 5]
    assert hellaswag.pick(sums, n, normalise=True) == 2


def test_preprocess_removes_markup(hellaswag):
    assert (
        hellaswag.preprocess(" [header] Step one [title] Do it") == " Step one. Do it"
    )  # the dataset cleanup (and nanoGPT) leave the leading space


def test_ending_scoring_adds_up_only_the_ending_tokens(hellaswag):
    pytest.importorskip("mlx.core")
    import mlx.core as mx

    class Uniform:  # every next token has probability 1/8
        def __call__(self, ids):
            return mx.zeros((ids.shape[0], ids.shape[1], 8))

    sums = hellaswag.ending_logprobs(Uniform(), [[1, 2, 3, 4, 5], [1, 2, 3]], [2, 1])
    import math

    assert sums == pytest.approx([2 * -math.log(8), -math.log(8)])
