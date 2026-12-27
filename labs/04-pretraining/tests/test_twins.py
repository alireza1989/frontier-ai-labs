"""The twins' schedule, loss-gap arithmetic, token files and sampler."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu


def test_learning_rate_warms_up_peaks_and_ends_at_a_tenth(twins):
    peak, warmup, total = 1e-3, 100, 1000
    assert twins.lr_at(0, total, peak, warmup) == pytest.approx(peak / warmup)
    assert twins.lr_at(warmup - 1, total, peak, warmup) == pytest.approx(peak)
    assert twins.lr_at(warmup, total, peak, warmup) == pytest.approx(peak)
    assert twins.lr_at(total, total, peak, warmup) == pytest.approx(0.1 * peak)
    mid = twins.lr_at((warmup + total) // 2, total, peak, warmup)
    assert 0.1 * peak < mid < peak


def test_learning_rate_never_rises_after_the_warmup(twins):
    lrs = [twins.lr_at(s, 500, 1e-3, 50) for s in range(50, 501)]
    assert all(a >= b - 1e-15 for a, b in zip(lrs, lrs[1:], strict=False))


def test_tokens_to_reach_interpolates_between_evaluations(twins):
    tokens, losses = [0, 100, 200, 300], [10.0, 6.0, 4.0, 3.0]
    assert twins.tokens_to_reach(tokens, losses, 5.0) == pytest.approx(150)
    assert twins.tokens_to_reach(tokens, losses, 6.0) == pytest.approx(100)
    assert twins.tokens_to_reach(tokens, losses, 3.0) == pytest.approx(300)


def test_tokens_to_reach_is_none_when_the_loss_is_never_reached(twins):
    assert twins.tokens_to_reach([0, 100], [5.0, 4.0], 3.0) is None


def test_tokens_to_reach_when_already_below_at_the_first_point(twins):
    assert twins.tokens_to_reach([50, 100], [2.0, 1.0], 3.0) == 50


def test_batches_are_shifted_by_one_token(twins):
    pytest.importorskip("mlx.core")
    tokens = np.arange(1000, dtype=np.uint16)
    order = twins.block_order(len(tokens), 16, seed=0)
    x, y = twins.batch_at(tokens, order, 0, 4, 16)
    x, y = np.array(x), np.array(y)
    assert x.shape == (4, 16)
    assert (y == x + 1).all()


def test_one_pass_shows_every_token_once(twins):
    pytest.importorskip("mlx.core")
    tokens = np.arange(
        16 * 20 + 1, dtype=np.uint16
    )  # 20 blocks of 16, and one token for the last target
    order = twins.block_order(len(tokens), 16, seed=1)
    assert sorted(order.tolist()) == list(range(20))
    seen = np.concatenate(
        [np.array(twins.batch_at(tokens, order, s, 4, 16)[0]).ravel() for s in range(5)]
    )
    assert sorted(seen.tolist()) == list(range(320))  # each of the 320 tokens exactly once


def test_the_batch_depends_only_on_the_step_and_seed(twins):
    pytest.importorskip("mlx.core")
    tokens = np.arange(5000, dtype=np.uint16)
    a = twins.batch_at(tokens, twins.block_order(len(tokens), 8, 3), 7, 2, 8)[0]
    b = twins.batch_at(tokens, twins.block_order(len(tokens), 8, 3), 7, 2, 8)[0]
    c = twins.batch_at(tokens, twins.block_order(len(tokens), 8, 4), 7, 2, 8)[0]
    assert (np.array(a) == np.array(b)).all() and not (np.array(a) == np.array(c)).all()


def test_token_file_has_the_exact_count_and_holds_documents_out(twins, tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer

    texts = [f"document number {i} says something about topic {i % 7} and more" for i in range(300)]
    tok_path = tmp_path / "tok.json"
    twins.train_tokenizer(iter(texts), tok_path)
    tok = Tokenizer.from_file(str(tok_path))
    out = tmp_path / "x_train.bin"
    info = twins.build_token_file(
        tok, iter({"text": t} for t in texts), keep=1.0, n_tokens=1000, n_held=20, seed=0, out=out
    )
    assert np.fromfile(out, dtype=np.uint16).size == 1000
    assert info["heldout_documents"] == 20
    assert (tmp_path / "x_heldout.bin").exists()


def test_a_corpus_with_too_few_tokens_stops_instead_of_training_on_less(twins, tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer

    tok_path = tmp_path / "tok.json"
    twins.train_tokenizer(iter(["a b c d e f g"] * 50), tok_path)
    tok = Tokenizer.from_file(str(tok_path))
    with pytest.raises(SystemExit):
        twins.build_token_file(
            tok,
            iter({"text": "a b c"} for _ in range(10)),
            1.0,
            10**6,
            2,
            0,
            tmp_path / "y_train.bin",
        )
