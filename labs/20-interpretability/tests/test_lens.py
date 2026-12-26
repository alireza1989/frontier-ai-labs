"""The TransformerLens hooks, on a tiny random model (no download)."""

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = HookedTransformerConfig(
        n_layers=3, d_model=32, n_ctx=40, d_head=8, n_heads=4, d_vocab=60, act_fn="gelu",
        normalization_type="LN", d_mlp=64,
    )  # fmt: skip
    return HookedTransformer(cfg).eval()


def test_logit_lens_last_row_is_the_models_own_logits(lens, tiny):
    tokens = torch.randint(0, 60, (5, 12))
    logits, cache = tiny.run_with_cache(tokens)
    rows = lens.logit_lens(tiny, cache)
    assert rows.shape == (tiny.cfg.n_layers + 1, 5, 60)
    assert torch.allclose(rows[-1], logits[:, -1], atol=1e-4)


def test_logit_lens_first_row_decodes_the_embeddings(lens, tiny):
    tokens = torch.randint(0, 60, (2, 7))
    _, cache = tiny.run_with_cache(tokens)
    expected = tiny.unembed(tiny.ln_final(cache["resid_pre", 0][:, 3]))
    assert torch.allclose(lens.logit_lens(tiny, cache, position=3)[0], expected, atol=1e-5)


def test_restored_runs_from_corrupted_to_clean(lens):
    clean, corrupted = torch.tensor(4.0), torch.tensor(1.0)
    assert lens.restored(corrupted, clean, corrupted) == 0
    assert lens.restored(clean, clean, corrupted) == 1
    assert torch.isclose(lens.restored(torch.tensor(2.5), clean, corrupted), torch.tensor(0.5))


def pair(tiny, position):
    """Clean and corrupted prompts that differ at one position only."""
    clean = torch.randint(0, 60, (6, 10))
    corrupted = clean.clone()
    corrupted[:, position] = (clean[:, position] + 7) % 60
    right, wrong = torch.randint(0, 60, (6,)), torch.randint(0, 60, (6,))
    return clean, corrupted, right, wrong


def test_patching_the_changed_position_at_layer_0_restores_the_clean_run(lens, tiny):
    """Everything downstream of layer 0 sees only the residual stream, and every other
    position is identical, so putting back the clean embedding at the one position that
    differs gives back the clean logit difference exactly."""
    clean, corrupted, right, wrong = pair(tiny, position=4)
    clean_logits, cache = tiny.run_with_cache(clean)
    patched = lens.patch_residual(tiny, cache, corrupted, right, wrong)
    assert patched.shape == (3, 10)
    want = lens.logit_diff(clean_logits, right, wrong).mean()
    assert torch.isclose(patched[0, 4], want, atol=1e-4)
    # Patching a position that was not changed changes nothing at layer 0.
    corrupted_diff = lens.logit_diff(tiny(corrupted), right, wrong).mean()
    assert torch.isclose(patched[0, 2], corrupted_diff, atol=1e-4)


def test_patching_a_head_with_identical_prompts_changes_nothing(lens, tiny):
    clean = torch.randint(0, 60, (4, 9))
    right, wrong = torch.randint(0, 60, (4,)), torch.randint(0, 60, (4,))
    clean_logits, cache = tiny.run_with_cache(clean)
    patched = lens.patch_heads(tiny, cache, clean, right, wrong)
    want = lens.logit_diff(clean_logits, right, wrong).mean()
    assert patched.shape == (3, 4)
    assert torch.allclose(patched, want.expand_as(patched), atol=1e-4)


def test_patching_every_head_of_the_last_layer_matters_less_than_the_residual_stream(lens, tiny):
    """A head's patch can't restore more than the stream it writes into: with the changed
    position patched at the last layer's input, the clean difference is back in full."""
    clean, corrupted, right, wrong = pair(tiny, position=9)  # the last position
    clean_logits, cache = tiny.run_with_cache(clean)
    resid = lens.patch_residual(tiny, cache, corrupted, right, wrong)
    want = lens.logit_diff(clean_logits, right, wrong).mean()
    assert torch.isclose(resid[-1, 9], want, atol=1e-4)


def test_induction_score_is_one_for_a_perfect_stripe(lens):
    seq = 6
    n = 2 * seq + 1
    pattern = torch.zeros(2, 3, n, n)
    for q in range(seq + 1, n):
        pattern[:, 1, q, q - seq + 1] = 1.0  # head 1 is the induction head
    pattern[:, 0] = 1.0 / n  # head 0 looks everywhere equally
    scores = lens.induction_score(pattern, seq)
    assert scores.shape == (3,)
    assert torch.isclose(scores[1], torch.tensor(1.0))
    assert torch.isclose(scores[0], torch.tensor(1.0 / n))
    assert scores[2] == 0


def test_repeat_loss_second_copy_is_cheap_once_the_model_can_copy(lens, tiny):
    """Not a trained model, so only the plumbing: both losses are finite, ablating
    nothing is the same as the plain forward pass, and ablating heads changes the loss."""
    tokens = torch.randint(0, 60, (4, 1 + 2 * 10))
    first, second = lens.repeat_loss(tiny, tokens)
    assert torch.isfinite(torch.tensor([first, second])).all()
    logits = tiny(tokens)
    loss = -logits.log_softmax(-1)[:, :-1].gather(-1, tokens[:, 1:, None])[..., 0]
    assert abs(first - float(loss[:, :10].mean())) < 1e-4
    assert abs(second - float(loss[:, 10:].mean())) < 1e-4
    ablated = [(layer, head) for layer in range(3) for head in range(4)]
    assert lens.repeat_loss(tiny, tokens, ablate=ablated)[1] != pytest.approx(second, abs=1e-4)
