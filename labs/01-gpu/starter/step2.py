# Same as solution/step2.py: nothing to write in this file.
"""Step 2: Triton Puzzles, run in interpreter mode (TRITON_INTERPRET=1).

Run with ./run.sh step2 on Linux (a few seconds; CPU only). Triton ships no macOS wheels,
so on a Mac use a Linux machine, a Linux container or a free Colab runtime. Writes
results/step2_triton_puzzles.json. ./run.sh step2 --only 8 9 runs just those puzzles.

For each of the 12 puzzles this does what the notebook's `test()` does, minus the
triton-viz picture: make random inputs (seed 0), fill the output with random numbers so
that a position the kernel never writes shows up as a mismatch, run the kernel over a
grid of programs, and compare with the reference function (rtol = atol = 1e-3).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

# Interpreter mode runs the kernel as Python on the CPU. Set it before triton is imported.
os.environ["TRITON_INTERPRET"] = "1"

from flab import results_dir, write_result  # noqa: E402

OUT = results_dir(__package__)


def make_tensors(puzzle, torch):
    """The notebook's inputs: uniform in [-0.5, 0.5), or integers for the quantised weights."""
    torch.manual_seed(0)
    tensors = []
    for index, shape in enumerate((*puzzle.inputs, puzzle.output)):
        tensor = torch.rand(*shape) - 0.5
        if index in puzzle.int_inputs:
            tensor = torch.randint(-100000, 100000, shape)
        tensors.append(tensor)
    return tensors


def run_puzzle(puzzle, torch, triton) -> dict:
    """Run one puzzle's kernel and compare with its reference. Returns a result record."""
    blocks, nelem = dict(puzzle.blocks), puzzle.nelem
    if "N1" in nelem and "B1" not in blocks:
        blocks["B1"] = 32
    if "N2" in nelem and "B2" not in blocks:
        blocks["B2"] = 32

    def grid(meta):
        return (
            triton.cdiv(nelem["N0"], meta["B0"]),
            triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
            triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
        )

    *inputs, out = make_tensors(puzzle, torch)
    record = {"puzzle": puzzle.number, "name": puzzle.title, "status": "passed", "message": ""}
    started = time.perf_counter()
    try:
        puzzle.kernel[grid](*inputs, out, **blocks, **nelem)
        want = puzzle.spec(*inputs)
        if torch.allclose(out, want, rtol=1e-3, atol=1e-3):
            record["max_abs_error"] = float((out - want).abs().max())
        else:
            wrong = int((~torch.isclose(out, want, rtol=1e-3, atol=1e-3)).sum())
            record.update(
                status="failed",
                message=f"{wrong} of {want.numel()} values differ; "
                f"largest difference {float((out - want).abs().max()):.3g}",
            )
    except NotImplementedError as error:
        record.update(status="todo", message=str(error))
    except Exception as error:  # a bug in the kernel: report it, run the other puzzles
        tail = "".join(traceback.format_exc(limit=-4).splitlines(keepends=True)[-9:])
        record.update(status="error", message=f"{type(error).__name__}: {error}\n{tail}".rstrip())
    record["seconds"] = time.perf_counter() - started
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, nargs="+", metavar="N", help="puzzle numbers to run")
    args = parser.parse_args()

    try:
        import torch
        import triton

        from .triton_puzzles import PUZZLES
    except ImportError as error:
        print(f"Triton is not installed here ({error}).", file=sys.stderr)
        print(
            "It has no macOS wheels. Run this step on Linux: a Linux machine, a Linux "
            "container, a Colab runtime, or the CI job in .github/workflows/ci.yml.",
            file=sys.stderr,
        )
        return 1

    started = time.perf_counter()
    records = []
    for puzzle in PUZZLES:
        if args.only and puzzle.number not in args.only:
            continue
        r = run_puzzle(puzzle, torch, triton)
        records.append(r)
        mark = {"passed": "ok  ", "failed": "FAIL", "todo": "TODO", "error": "ERR "}[r["status"]]
        print(f"{mark} puzzle {r['puzzle']:>2} {r['name']:<40} {r['seconds']:.2f} s")
        if r["message"]:
            print("     " + r["message"].replace("\n", "\n     "))
    passed = sum(r["status"] == "passed" for r in records)
    print(f"{passed} of {len(records)} puzzles passed.")

    if not args.only:
        path = write_result(
            OUT / "step2_triton_puzzles.json",
            {
                "mode": "interpreter (TRITON_INTERPRET=1), CPU tensors",
                "code_sha256": {
                    name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in ("triton_puzzles.py", "step2.py")
                },
                "puzzles": records,
                "puzzles_passed": passed,
                "total_seconds": time.perf_counter() - started,
            },
        )
        print(f"Wrote {path}")
    return 0 if records and passed == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
