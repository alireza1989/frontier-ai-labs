# Same as solution/cuda_problem.py: nothing to write in this file.
"""Run the GPU Puzzles file against this lab's kernels, without the notebook.

The puzzle file (third_party/gpu_puzzles/GPU_puzzlers.py, Sasha Rush, MIT licence) is a
notebook exported to a script. Each puzzle builds a `CudaProblem` from a scaffold
function, some inputs and a reference function, and ends with `problem.check()`. The
notebook's own `lib.py` draws pictures with a library (chalk) that this lab doesn't
install. So this module stands in for `lib`: its `CudaProblem` ignores `show()` and
makes `check()` run kernels.py's kernel on numba's CUDA simulator instead of the
scaffold, then compare with the reference, the same way the notebook's `check()` does
(`np.testing.assert_allclose`).

The pictures and the notebook's "Score" table (global reads and writes per thread) are
not reproduced. The puzzles' read and write budgets are in each kernel's docstring and
are not checked by any code here.
"""

from __future__ import annotations

import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .kernels import KERNELS, cuda

PUZZLE_FILE = Path(__file__).resolve().parents[1] / "third_party/gpu_puzzles/GPU_puzzlers.py"


@dataclass(frozen=True)
class Coord:
    """The notebook's `Coord`: a size or position in a grid of blocks or threads."""

    x: int
    y: int

    def tuple(self) -> tuple[int, int]:
        return (self.x, self.y)


@dataclass
class CudaProblem:
    """One puzzle: the fields and their order are the notebook's, so its calls work as they are."""

    name: str
    fn: Any  # the scaffold from the puzzle file; only its name is used
    inputs: list[np.ndarray]
    out: np.ndarray
    args: tuple = ()
    blockspergrid: Coord = Coord(1, 1)
    threadsperblock: Coord = Coord(1, 1)
    spec: Any = None

    def show(self, sparse: bool = False) -> None:
        """The notebook draws the threads here. This does nothing."""

    def check(self) -> None:
        """Run the lab's kernel, compare with the reference and record the outcome."""
        number, kernel, tpb = KERNELS[self.fn.__name__]
        if _RUN.only is not None and number not in _RUN.only:
            return
        if tpb is not None and self.threadsperblock.x != tpb:
            raise ValueError(
                f"puzzle {number} uses {self.threadsperblock.x} threads per block, "
                f"but kernels.py was written for {tpb}"
            )
        out = self.out.copy()
        record = {"puzzle": number, "name": self.name, "status": "passed", "message": ""}
        started = time.perf_counter()
        try:
            launch = cuda.jit(kernel)[self.blockspergrid.tuple(), self.threadsperblock.tuple()]
            launch(out, *self.inputs, *self.args)
            expected = self.spec(*self.inputs)
            np.testing.assert_allclose(out, expected)
        except NotImplementedError as error:
            record.update(status="todo", message=str(error))
        except AssertionError as error:
            record.update(status="failed", message=str(error).strip())
        except Exception as error:  # a bug in the kernel: report it, run the other puzzles
            record.update(status="error", message=f"{type(error).__name__}: {error}")
        record["seconds"] = time.perf_counter() - started
        _RUN.records.append(record)


class _Run:
    """What the current `run_puzzles` call is doing."""

    only: set[int] | None = None
    records: list[dict]


_RUN = _Run()
_RUN.records = []


def run_puzzles(only: set[int] | None = None) -> list[dict]:
    """Run every puzzle (or the puzzle numbers in `only`) and return one record per check.

    A record has the puzzle number and name, a status ("passed", "failed" with the
    mismatch, "todo" for a kernel that still raises NotImplementedError, or "error"
    for any other exception), and the seconds the simulator took.
    """
    _RUN.only, _RUN.records = only, []
    # The notebook's own install lines start with "!"; they are not Python.
    source = "\n".join(
        line for line in PUZZLE_FILE.read_text().splitlines() if not line.startswith("!")
    )
    lib = types.ModuleType("lib")
    lib.CudaProblem, lib.Coord = CudaProblem, Coord  # type: ignore[attr-defined]
    saved = sys.modules.get("lib")
    sys.modules["lib"] = lib
    try:
        exec(compile(source, str(PUZZLE_FILE), "exec"), {"__name__": "gpu_puzzles"})
    finally:
        if saved is None:
            del sys.modules["lib"]
        else:
            sys.modules["lib"] = saved
    return list(_RUN.records)
