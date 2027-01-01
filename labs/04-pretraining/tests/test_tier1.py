"""Tier 1's parts that need no GPU: compute, the sizes, the fits, the mixes, the PyTorch GPT and
a few steps of its training loop on the CPU."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu


# ---- compute and sizes -----------------------------------------------------------------------


def test_compute_is_six_times_parameters_times_tokens(scaling):
    assert scaling.compute_6nd(1e6, 2e7) == pytest.approx(1.2e14)
    run = scaling.plan_run(scaling.LADDER[0])
    assert run.compute == pytest.approx(6 * run.params * run.tokens)


def test_ladder_is_five_growing_sizes_and_the_bigger_model_is_about_twice_the_largest(scaling):
    n = [scaling.n_params(s, 16384, 512) for s in scaling.LADDER]
    assert len(n) == 5 and n == sorted(n)
    assert 8e6 < n[0] < 11e6 and 45e6 < n[-1] < 65e6
    assert 1.8 < scaling.n_params(scaling.BIGGER, 16384, 512) / n[-1] < 2.2


def test_every_size_has_heads_of_64_and_whole_micro_batches(scaling):
    for s in [*scaling.LADDER, scaling.BIGGER]:
        assert s.n_embd == 64 * s.n_head
        run = scaling.plan_run(s)
        assert run.batch_seqs % s.micro_batch == 0


def test_runs_get_twenty_tokens_per_parameter_in_whole_batches(scaling):
    for s in [*scaling.LADDER, scaling.BIGGER]:
        run = scaling.plan_run(s)
        batch_tokens = run.batch_seqs * scaling.BLOCK
        assert run.tokens % batch_tokens == 0
        assert abs(run.tokens - 20 * run.params) <= batch_tokens / 2


def test_learning_rate_and_batch_follow_the_deepseek_fits(scaling):
    assert scaling.deepseek_lr(1e18) == pytest.approx(0.3118 * 1e18**-0.125)
    assert scaling.deepseek_batch_tokens(1e18) == pytest.approx(0.2920 * 1e18**0.3271)
    small, big = scaling.plan_run(scaling.LADDER[0]), scaling.plan_run(scaling.BIGGER)
    assert big.peak_lr < small.peak_lr and big.batch_seqs >= small.batch_seqs
    assert scaling.plan_run(scaling.LADDER[0], 2.0).peak_lr == pytest.approx(2 * small.peak_lr)


def test_parameter_count_matches_the_torch_model(scaling, torch_gpt):
    import torch

    for s in [*scaling.LADDER, scaling.BIGGER, *scaling.SMOKE_LADDER]:
        with torch.device("meta"):
            model = torch_gpt.GPT(s, 16384, 512)
        assert model.n_params() == scaling.n_params(s, 16384, 512), s.name


# ---- fits ------------------------------------------------------------------------------------


def test_power_law_fit_recovers_the_exponent_of_synthetic_points(scaling):
    c = np.geomspace(1e16, 3e17, 5)
    loss = 40.0 * c**-0.06
    fit = scaling.fit_power_law(c, loss)
    assert fit["b"] == pytest.approx(0.06, abs=1e-9)
    assert fit["a"] == pytest.approx(40.0, rel=1e-6)
    assert scaling.predict(fit, 1.3e18) == pytest.approx(40.0 * 1.3e18**-0.06, rel=1e-9)


def test_power_law_fit_with_noise_stays_close(scaling):
    rng = np.random.default_rng(0)
    c = np.geomspace(1e16, 3e17, 5)
    loss = 40.0 * c**-0.06 * np.exp(rng.normal(0, 0.002, 5))
    assert scaling.fit_power_law(c, loss)["b"] == pytest.approx(0.06, abs=0.005)


def test_fit_with_floor_recovers_the_floor_and_the_exponent(scaling):
    c = np.geomspace(1e15, 1e18, 6)
    loss = 1.8 + 60.0 * c**-0.1
    fit = scaling.fit_with_floor(c, loss, grid=20_000)
    assert fit["e"] == pytest.approx(1.8, abs=0.01)
    assert fit["b"] == pytest.approx(0.1, abs=0.003)
    assert scaling.predict(fit, 4e18) == pytest.approx(1.8 + 60.0 * 4e18**-0.1, rel=1e-3)


def test_prediction_error_and_the_two_percent_bar(step7):
    assert step7.compare(3.00, 2.95)["within_2_percent"]
    assert not step7.compare(3.00, 2.90)["within_2_percent"]
    assert step7.compare(3.00, 2.94)["error_percent"] == pytest.approx(2.0)


# ---- rewriting and the mixes -----------------------------------------------------------------


def chunk_tokens(n_chunks, length, offset):
    # Chunk i of the originals holds the value 2i, its rewrite 2i + 1, so a test can tell
    # which chunk, and which form, every token came from.
    return [np.full(length + (i % 3), 2 * i + offset, np.uint16) for i in range(n_chunks)]


def test_mixes_have_equal_tokens_and_the_asked_share_of_rewritten_text(rewrite):
    original, rewritten = chunk_tokens(200, 50, 0), chunk_tokens(200, 40, 1)
    total = 3001
    mixes = {s: rewrite.mix(original, rewritten, s, total) for s in (0.0, 0.3, 1.0)}
    assert {len(m["tokens"]) for m in mixes.values()} == {total}
    for share, m in mixes.items():
        odd = int((m["tokens"] % 2 == 1).sum())
        assert odd == m["rewritten_tokens"] == round(share * total)
        assert m["original_tokens"] == total - odd


def test_no_chunk_appears_in_both_forms_in_a_mix(rewrite):
    original, rewritten = chunk_tokens(200, 50, 0), chunk_tokens(200, 40, 1)
    t = rewrite.mix(original, rewritten, 0.3, 3001)["tokens"]
    rewritten_chunks = set((t[t % 2 == 1] - 1) // 2)
    original_chunks = set(t[t % 2 == 0] // 2)
    assert not rewritten_chunks & original_chunks


def test_mix_says_when_there_is_not_enough_text(rewrite):
    with pytest.raises(ValueError):
        rewrite.mix(chunk_tokens(3, 10, 0), chunk_tokens(3, 10, 1), 1.0, 1000)


def test_chunks_keep_every_word_in_order_and_respect_the_limit(rewrite):
    paras = [" ".join(f"w{p}_{i}" for i in range(n)) for p, n in enumerate([5, 300, 120, 900, 7])]
    text = "\n\n".join(paras)
    pieces = rewrite.chunks(text, max_words=350)
    assert all(len(c.split()) <= 350 for c in pieces)
    assert " ".join(pieces).split() == text.split()


def test_chunks_keep_fineweb_line_breaks(rewrite):
    # FineWeb separates paragraphs, list items and headings with single line breaks and has no
    # blank lines. The first run of step 8 lost every one of them; the chunks must keep them.
    lines = ["How to repot a plant"] + [
        f"- step {i}: " + " ".join(f"word{i}_{j}" for j in range(12)) for i in range(60)
    ]
    text = "\n".join(lines)
    pieces = rewrite.chunks(text, max_words=100)
    assert len(pieces) > 1
    assert all(len(c.split()) <= 100 for c in pieces)
    assert all("\n" in c for c in pieces)  # every chunk here holds several lines
    # Joined back at the chunk boundaries, the chunks are the page, character for character.
    assert "\n".join(pieces) == text


def test_a_line_longer_than_a_chunk_is_cut_at_words_and_keeps_its_neighbours(rewrite):
    text = "Short heading\n" + " ".join(f"w{i}" for i in range(250)) + "\nA closing line."
    pieces = rewrite.chunks(text, max_words=100)
    assert all(len(c.split()) <= 100 for c in pieces)
    assert " ".join(pieces).split() == text.split()
    assert pieces[0] == "Short heading" and pieces[-1].endswith("\nA closing line.")


def test_both_prompts_take_the_text_and_styles_alternate(rewrite):
    for p in rewrite.PROMPTS.values():
        assert "{text}" in p
    assert [rewrite.style(i) for i in range(4)] == ["faq", "tutorial", "faq", "tutorial"]


# ---- the PyTorch GPT and its training loop ---------------------------------------------------


def tiny(scaling):
    return scaling.Size("t", 2, 32, 2, 4)


def test_later_tokens_do_not_change_earlier_logits(scaling, torch_gpt):
    import torch

    torch.manual_seed(0)
    model = torch_gpt.GPT(tiny(scaling), 64, 16).eval()
    x = torch.randint(0, 64, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 64
    with torch.no_grad():
        a, b = model(x), model(y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5)


def test_untrained_loss_is_about_the_log_of_the_vocabulary(scaling, torch_gpt):
    import torch

    torch.manual_seed(0)
    model = torch_gpt.GPT(tiny(scaling), 512, 16)
    x, y = torch.randint(0, 512, (8, 16)), torch.randint(0, 512, (8, 16))
    with torch.no_grad():
        assert float(model(x, y)) == pytest.approx(np.log(512), abs=0.1)


def test_batches_are_shifted_by_one_token(trainer):
    tokens = np.arange(1000, dtype=np.uint16)
    order = np.array([3, 0, 5, 1])
    x, y = trainer.batch_at(tokens, order, 0, 2, 16)
    assert x[0, 0] == 48 and x[1, 0] == 0
    assert (y[:, :-1] == x[:, 1:]).all() and (y[:, -1] == x[:, -1] + 1).all()


def toy_plan(scaling, steps=40):
    size = tiny(scaling)
    return scaling.RunPlan(
        name="toy",
        size=size,
        params=scaling.n_params(size, 64, 16),
        batch_seqs=8,
        steps=steps,
        tokens=steps * 8 * 16,
        peak_lr=3e-3,
        warmup=4,
        lr_multiplier=1.0,
    )


def toy_tokens(n):
    # A repeating pattern, so a model that learns shows a falling loss quickly.
    return (np.arange(n) % 37).astype(np.uint16)


def test_training_lowers_the_loss(scaling, trainer, tmp_path):
    plan = toy_plan(scaling)
    r = trainer.train(
        plan,
        toy_tokens(plan.tokens + 1),
        toy_tokens(2000),
        tmp_path / "c.pt",
        "cpu",
        1024,
        final_evals={"small": toy_tokens(100)},
        vocab=64,
        block=16,
    )
    # Each final loss records the tokens it was measured on: the validation set up to its cap,
    # and a smaller set whole (in blocks of 16).
    assert r["final_eval_tokens"] == {"val": 1984, "small": 96}
    assert r["final"]["val_loss"] < r["curve"][0]["val_loss"] - 1.0
    assert r["training"]["tokens"] == plan.tokens
    assert r["training"]["compute_6nd"] == pytest.approx(6 * plan.params * plan.tokens)


def test_a_stopped_run_resumes_to_the_same_result(scaling, trainer, tmp_path, monkeypatch):
    plan = toy_plan(scaling)
    train, val = toy_tokens(plan.tokens + 1), toy_tokens(2000)
    whole = trainer.train(plan, train, val, tmp_path / "whole.pt", "cpu", 1024, vocab=64, block=16)

    real_save, saves = trainer.save_checkpoint, []

    def save_then_stop(*args):
        real_save(*args)
        saves.append(args[3])
        if len(saves) == 5:
            raise KeyboardInterrupt  # as if the machine went away after this checkpoint

    monkeypatch.setattr(trainer, "save_checkpoint", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        trainer.train(plan, train, val, tmp_path / "cut.pt", "cpu", 1024, vocab=64, block=16)
    monkeypatch.setattr(trainer, "save_checkpoint", real_save)
    resumed = trainer.train(plan, train, val, tmp_path / "cut.pt", "cpu", 1024, vocab=64, block=16)
    assert resumed["training"]["steps_this_session"] == plan.steps - saves[-1]
    assert resumed["final"]["val_loss"] == pytest.approx(whole["final"]["val_loss"], abs=1e-5)
    assert [h["step"] for h in resumed["curve"]] == [h["step"] for h in whole["curve"]]


def test_the_tokenizer_trainer_takes_a_vocabulary_size(twins, tmp_path):
    from tokenizers import Tokenizer

    texts = [f"page {i} says hello world number {i * 7}" for i in range(300)]
    twins.train_tokenizer(iter(texts), tmp_path / "tok.json", vocab=300)
    assert Tokenizer.from_file(str(tmp_path / "tok.json")).get_vocab_size() <= 300


# ---- step 8's training settings and its check against step 6 ---------------------------------


def needs_step6_results(step8):
    if not (step8.OUT / "step6_scaling.json").exists():
        pytest.skip("needs step 6's committed result files (the solution's results/)")


def test_step8_trains_model_a_with_step6s_learning_rate_batch_and_warmup(step8, scaling):
    needs_step6_results(step8)
    mult = step8.lr_multiplier()
    ref = scaling.plan_run(scaling.LADDER[0], mult)
    plan = step8.the_plan(40_000_000)
    assert plan.size == scaling.LADDER[0]
    assert (plan.peak_lr, plan.batch_seqs, plan.warmup) == (ref.peak_lr, ref.batch_seqs, ref.warmup)
    assert abs(plan.tokens - 40_000_000) <= plan.batch_seqs * scaling.BLOCK / 2
    assert plan.warmup <= plan.steps // 4


def fake_run(scaling, mult, tokens, val_loss):
    return {
        "training": {"tokens": tokens, "learning_rate_multiplier": mult},
        "curve": [{"tokens": tokens, "val_loss": val_loss}],
    }


def test_step8_check_catches_a_run_far_worse_than_step6(step8, scaling):
    needs_step6_results(step8)
    mult = step8.lr_multiplier()
    good = step8.check_against_step6(fake_run(scaling, mult, 40_000_000, 4.6))
    bad = step8.check_against_step6(fake_run(scaling, mult, 40_000_000, 6.26))
    assert good["done"] and good["passed"]
    assert bad["done"] and not bad["passed"]
    # Step 6's model A, read off its curve at 40 M tokens, is between its losses at 36 M and 45 M.
    assert 4.6 < good["step6_val_loss_at_these_tokens"] < 4.86
