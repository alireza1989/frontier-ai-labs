"""The DiT: patches, adaLN-Zero blocks, its start at zero and its size."""

import pytest
import torch

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("patch,channels", [(2, 1), (4, 1), (7, 3)])
def test_unpatchify_undoes_patchify(dit, patch, channels):
    x = torch.randn(3, channels, 28, 28)
    tokens = dit.patchify(x, patch)
    assert tokens.shape == (3, (28 // patch) ** 2, patch * patch * channels)
    assert torch.equal(dit.unpatchify(tokens, patch, channels, 28), x)


def test_patches_go_row_by_row(dit):
    """Token 0 is the top-left patch, token 1 the patch to its right, and token 7 (on a
    7 x 7 grid) the first patch of the second row."""
    x = torch.arange(28 * 28, dtype=torch.float32).view(1, 1, 28, 28)
    tokens = dit.patchify(x, 4)
    assert torch.equal(tokens[0, 0], x[0, 0, :4, :4].flatten())
    assert torch.equal(tokens[0, 1], x[0, 0, :4, 4:8].flatten())
    assert torch.equal(tokens[0, 7], x[0, 0, 4:8, :4].flatten())


def test_block_with_zero_modulation_is_the_identity(dit):
    block = dit.Block(32, 4)
    torch.nn.init.zeros_(block.ada[-1].weight)
    torch.nn.init.zeros_(block.ada[-1].bias)
    x, c = torch.randn(2, 5, 32), torch.randn(2, 32)
    assert torch.allclose(block(x, c), x)


def test_every_block_of_a_new_dit_starts_as_the_identity(dit):
    """The "Zero" in adaLN-Zero: the DiT's own initialisation zeroes each block's
    modulation layer, so its gates are zero and the block passes x through."""
    model = dit.DiT(dit.DiTConfig(dim=32, depth=3, heads=2))
    x, c = torch.randn(2, 5, 32), torch.randn(2, 32)
    for block in model.blocks:
        assert torch.equal(block.ada[-1].weight, torch.zeros_like(block.ada[-1].weight))
        assert torch.equal(block.ada[-1].bias, torch.zeros_like(block.ada[-1].bias))
        assert torch.allclose(block(x, c), x)


def test_block_follows_adaln_zero(dit):
    torch.manual_seed(0)
    block = dit.Block(32, 4)
    torch.nn.init.normal_(block.ada[-1].weight, std=0.5)
    x, c = torch.randn(2, 5, 32), torch.randn(2, 32)
    shift1, scale1, gate1, shift2, scale2, gate2 = block.ada(c)[:, None].chunk(6, dim=-1)
    h = x + gate1 * block.attention(block.norm1(x) * (1 + scale1) + shift1)
    expected = h + gate2 * block.mlp(block.norm2(h) * (1 + scale2) + shift2)
    assert torch.allclose(block(x, c), expected, atol=1e-5)


def test_dit_outputs_zero_velocity_at_initialisation(dit):
    model = dit.DiT(dit.DiTConfig(dim=32, depth=2, heads=2))
    out = model(torch.randn(3, 1, 28, 28), torch.rand(3), torch.tensor([0, 5, 10]))
    assert out.shape == (3, 1, 28, 28)
    assert torch.equal(out, torch.zeros_like(out))


def test_time_and_label_reach_the_output_once_the_weights_move_off_zero(dit):
    torch.manual_seed(0)
    model = dit.DiT(dit.DiTConfig(dim=32, depth=2, heads=2))
    for p in model.parameters():  # stand-in for training: move every weight off zero
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(1, 1, 28, 28).repeat(2, 1, 1, 1)
    by_label = model(x, torch.tensor([0.5, 0.5]), torch.tensor([3, 10]))
    by_time = model(x, torch.tensor([0.1, 0.9]), torch.tensor([3, 3]))
    assert not torch.allclose(by_label[0], by_label[1])
    assert not torch.allclose(by_time[0], by_time[1])


def test_the_full_model_has_about_10m_parameters(dit):
    model = dit.DiT(dit.DiTConfig(patch=4))
    assert 9_000_000 < dit.count_parameters(model) < 11_000_000
