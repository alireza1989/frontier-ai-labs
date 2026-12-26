"""The scores: Fréchet distance, diversity, the moons distance and the sample grid."""

import math

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu


def frechet_with_scipy(a, b):
    from scipy import linalg

    a, b = a.double().numpy(), b.double().numpy()
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = linalg.sqrtm(cov_a @ cov_b).real
    mean = ((a.mean(0) - b.mean(0)) ** 2).sum()
    return mean + np.trace(cov_a) + np.trace(cov_b) - 2 * np.trace(root)


def test_frechet_distance_matches_scipy(metrics):
    torch.manual_seed(0)
    a = torch.randn(500, 6) @ torch.randn(6, 6)
    b = torch.randn(400, 6) @ torch.randn(6, 6) + 0.5
    assert metrics.frechet_distance(a, b) == pytest.approx(frechet_with_scipy(a, b), rel=1e-6)


def test_frechet_distance_of_a_set_to_itself_is_zero(metrics):
    a = torch.randn(300, 8)
    assert abs(metrics.frechet_distance(a, a)) < 1e-6


def test_shifting_a_set_adds_the_squared_shift(metrics):
    a = torch.randn(300, 4)
    shift = torch.tensor([1.0, -2.0, 0.0, 0.5])
    assert metrics.frechet_distance(a, a + shift) == pytest.approx(1 + 4 + 0.25, rel=1e-6)


def test_frechet_distance_in_one_dimension(metrics):
    """For 1D Gaussians: (mu_a - mu_b)^2 + (sigma_a - sigma_b)^2, with sample statistics."""
    a, b = torch.randn(1000, 1), 3 * torch.randn(1000, 1) + 2
    expected = (a.mean() - b.mean()) ** 2 + (a.std() - b.std()) ** 2
    assert metrics.frechet_distance(a, b) == pytest.approx(expected.item(), rel=1e-5)


def test_diversity_averages_pair_distances_within_each_class(metrics):
    images = torch.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    labels = torch.tensor([0, 0, 1, 1, 1])
    # class 0: one pair at distance 5; class 1: all at distance 0. Mean over classes: 2.5.
    assert metrics.diversity(images.view(5, 1, 1, 2), labels) == pytest.approx(2.5)


def test_classifier_shapes(metrics):
    model = metrics.Classifier()
    x = torch.randn(4, 1, 28, 28)
    assert model.features(x).shape == (4, 128)
    assert model(x).shape == (4, 10)


def test_points_on_the_noise_free_moons_are_at_distance_zero(data):
    from sklearn.datasets import make_moons

    points, _ = make_moons(n_samples=500, noise=0.0)
    assert data.distance_to_moons(torch.tensor(points, dtype=torch.float32)).max() < 1e-5


@pytest.mark.parametrize(
    "point,expected",
    [
        ((0.5, 0.25), 1 - math.hypot(0.5, 0.25)),  # the data mean, between the moons
        ((3.0, 0.0), math.hypot(2.0, -0.5) - 1),  # nearest the lower moon's circle
        ((0.0, -1.0), math.hypot(-1.0, -1.5) - 1),  # below the upper moon's arc
        ((-2.0, -2.0), math.hypot(-1.0, -2.0)),  # nearest an end of the upper moon
    ],
)
def test_distance_to_moons(data, point, expected):
    d = data.distance_to_moons(torch.tensor([point]))
    assert d.item() == pytest.approx(expected, abs=1e-5)


def test_grid_tiles_images_row_by_row(shared):
    images = torch.full((6, 1, 28, 28), -1.0)  # white digits
    images[4] = 1.0  # one black one: row 1, column 1
    out = shared.grid(images, 2, 3)
    assert out.shape == (60, 90)
    assert out.min() >= 0 and out.max() <= 1
    assert out[30 + 1 : 60 - 1, 30 + 1 : 60 - 1].min() == 1.0
    assert out[1:29, 1:29].max() == 0.0


def test_eval_noise_is_fixed_and_ordered_by_digit(shared):
    noise, labels = shared.eval_noise(3)
    again, _ = shared.eval_noise(3)
    assert torch.equal(noise, again)
    assert labels.tolist() == [d for d in range(10) for _ in range(3)]
    assert noise.shape == (30, 1, 28, 28)


def test_real_digits_are_picked_at_random_per_digit(shared):
    labels = torch.arange(10).repeat(50)  # 0, 1, ..., 9, 0, 1, ...: 50 of each digit
    pick = shared.pick_per_class(labels, 5, seed=4)
    assert torch.equal(pick, shared.pick_per_class(labels, 5, seed=4))
    assert len(pick) == 50 and len(set(pick.tolist())) == 50
    assert torch.equal(labels[pick], torch.arange(10).repeat_interleave(5))
    first_five = torch.cat([torch.nonzero(labels == c)[:5, 0] for c in range(10)])
    assert not torch.equal(pick.sort().values, first_five.sort().values)
