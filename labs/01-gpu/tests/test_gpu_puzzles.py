"""Step 1's check: every puzzle's check passes, on the simulator and beyond the puzzle sizes."""

import hashlib

import numpy as np
import pytest

pytestmark = pytest.mark.cpu

# srush/GPU-Puzzles at b3c4b23, third_party/gpu_puzzles/GPU_puzzlers.py
PUZZLE_FILE_SHA256 = "55e90f3ba0f63114fa2da4ffe461436dbc785eca6ff5c48a9bd4287d76f557c1"


@pytest.fixture(scope="module")
def records(cuda_problem):
    return cuda_problem.run_puzzles()


def test_the_puzzle_file_is_the_pinned_one(cuda_problem):
    digest = hashlib.sha256(cuda_problem.PUZZLE_FILE.read_bytes()).hexdigest()
    assert digest == PUZZLE_FILE_SHA256


def test_all_17_checks_ran(records):
    """14 puzzles; puzzles 11, 12 and 14 have two checks each. A check that never ran fails."""
    assert [r["puzzle"] for r in records] == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        11,
        12,
        12,
        13,
        14,
        14,
    ]


def test_every_puzzle_check_passes(records):
    bad = [r for r in records if r["status"] != "passed"]
    assert not bad


def test_only_runs_the_puzzles_asked_for(cuda_problem):
    records = cuda_problem.run_puzzles({8, 9})
    assert [r["puzzle"] for r in records] == [8, 9]


def launch(kernels, kernel, grid, block, *arrays_and_args):
    """Run one kernel on the simulator. Outputs are written in place."""
    kernels.cuda.jit(kernel)[grid, block](*arrays_and_args)


def test_blocks_2d_with_a_grid_that_overshoots(kernels):
    size = 7
    a = np.arange(size * size, dtype=float).reshape(size, size)
    out = np.zeros_like(a)
    launch(kernels, kernels.blocks_2d_kernel, (3, 3), (3, 3), out, a, size)
    np.testing.assert_allclose(out, a + 10)


@pytest.mark.parametrize("a_size,b_size", [(21, 4), (21, 1), (17, 3), (8, 2), (9, 4)])
def test_conv_over_several_blocks(kernels, a_size, b_size):
    """Puzzle 11 asks for the general case: inputs longer than a block, filters of 1 to 4."""
    rng = np.random.default_rng(a_size * 10 + b_size)
    a = rng.integers(-5, 6, a_size).astype(float)
    b = rng.integers(-5, 6, b_size).astype(float)
    want = np.array(
        [sum(a[i + j] * b[j] for j in range(b_size) if i + j < a_size) for i in range(a_size)]
    )
    out = np.zeros(a_size)
    blocks = -(-a_size // kernels.TPB_CONV)
    grid, block = (blocks, 1), (kernels.TPB_CONV, 1)
    launch(kernels, kernels.conv_kernel, grid, block, out, a, b, a_size, b_size)
    np.testing.assert_allclose(out, want)


@pytest.mark.parametrize("size", [1, 5, 8, 9, 30])
def test_prefix_sum_block_sums(kernels, size):
    a = np.arange(1, size + 1, dtype=float)
    blocks = -(-size // kernels.TPB_SUM)
    out = np.zeros(blocks)
    launch(kernels, kernels.prefix_sum_kernel, (blocks, 1), (kernels.TPB_SUM, 1), out, a, size)
    want = [a[i : i + kernels.TPB_SUM].sum() for i in range(0, size, kernels.TPB_SUM)]
    np.testing.assert_allclose(out, want)


@pytest.mark.parametrize("batch,size", [(1, 3), (3, 20), (4, 16)])
def test_axis_sum_with_several_blocks_per_row(kernels, batch, size):
    tpb = kernels.TPB_SUM
    a = np.arange(batch * size, dtype=float).reshape(batch, size)
    blocks = -(-size // tpb)
    out = np.zeros((batch, blocks))
    launch(kernels, kernels.axis_sum_kernel, (blocks, batch), (tpb, 1), out, a, size)
    want = np.stack([a[:, i : i + tpb].sum(-1) for i in range(0, size, tpb)], -1)
    np.testing.assert_allclose(out, want)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8])
def test_matmul_for_sizes_that_are_not_a_multiple_of_the_tile(kernels, size):
    rng = np.random.default_rng(size)
    a = rng.integers(-3, 4, (size, size)).astype(float)
    b = rng.integers(-3, 4, (size, size)).astype(float)
    out = np.zeros((size, size))
    tpb = kernels.TPB_MATMUL
    blocks = -(-size // tpb)
    launch(kernels, kernels.matmul_kernel, (blocks, blocks), (tpb, tpb), out, a, b, size)
    np.testing.assert_allclose(out, a @ b)
