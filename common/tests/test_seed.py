import random

import pytest

from flab.seed import seed_everything


def test_same_seed_gives_same_python_numbers():
    seed_everything(123)
    first = [random.random() for _ in range(3)]
    seed_everything(123)
    assert [random.random() for _ in range(3)] == first


def test_numpy_is_seeded():
    np = pytest.importorskip("numpy")
    seed_everything(7)
    first = np.random.rand(3)
    seed_everything(7)
    assert (np.random.rand(3) == first).all()


def test_returns_the_seed():
    assert seed_everything(5) == 5
