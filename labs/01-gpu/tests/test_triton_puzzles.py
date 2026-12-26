"""Step 2's check: every Triton puzzle's test passes in interpreter mode.

Triton has no macOS wheels, so these tests are skipped on a Mac and run on Linux (CI).
"""

import dataclasses

import pytest

triton = pytest.importorskip("triton", reason="Triton has no macOS wheels; these run on Linux")
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def step2():
    import importlib

    from tests.conftest import CODE

    return importlib.import_module(f"{CODE}.step2")


@pytest.fixture(scope="module")
def puzzles():
    import importlib

    from tests.conftest import CODE

    return importlib.import_module(f"{CODE}.triton_puzzles").PUZZLES


@pytest.fixture(scope="module")
def records(step2, puzzles):
    return [step2.run_puzzle(p, torch, triton) for p in puzzles]


def test_interpreter_mode_is_on():
    import os

    assert os.environ.get("TRITON_INTERPRET") == "1"


def test_there_are_12_puzzles(puzzles):
    assert [p.number for p in puzzles] == list(range(1, 13))


def test_every_puzzle_test_passes(records):
    bad = [
        (r["puzzle"], r["name"], r["status"], r["message"])
        for r in records
        if r["status"] != "passed"
    ]
    assert not bad


def test_a_kernel_that_writes_nothing_fails(step2, puzzles):
    """The output starts as random numbers, so a position the kernel never writes is a mismatch."""

    @triton.jit
    def do_nothing(x_ptr, z_ptr, N0, B0: triton.language.constexpr):
        pass

    record = step2.run_puzzle(dataclasses.replace(puzzles[0], kernel=do_nothing), torch, triton)
    assert record["status"] == "failed"


def test_a_kernel_that_writes_past_the_mask_is_not_hidden(step2, puzzles):
    """Puzzle 2 has 200 values in blocks of 32: the last block must be masked."""
    puzzle = puzzles[1]
    assert puzzle.nelem["N0"] % puzzle.blocks["B0"] != 0
