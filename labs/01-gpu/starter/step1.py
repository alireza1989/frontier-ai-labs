# Same as solution/step1.py: nothing to write in this file.
"""Step 1: GPU Puzzles, run on numba's CUDA simulator.

Run with ./run.sh step1 (a few seconds on a CPU). Writes results/step1_gpu_puzzles.json.
./run.sh step1 --only 8 9 runs just those puzzles.

Each of the 14 puzzles asks for a kernel that does one small job (add 10 to a vector,
sum a row, multiply two matrices) the way a GPU would: one function that every thread
runs, told apart by its thread and block index. The simulator runs those threads on the
CPU, so the code is the same as on a GPU but nothing is fast. The check for each puzzle
is the one in the notebook: the kernel's output must equal the reference function's.

The kernels are in kernels.py. The puzzle texts, sizes and reference functions come from
srush/GPU-Puzzles (third_party/gpu_puzzles/), which cuda_problem.py runs.
"""

from __future__ import annotations

import argparse
import time

from flab import results_dir, write_result

from .cuda_problem import run_puzzles

OUT = results_dir(__package__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, nargs="+", metavar="N", help="puzzle numbers to run")
    args = parser.parse_args()

    started = time.perf_counter()
    records = run_puzzles(set(args.only) if args.only else None)
    for r in records:
        mark = {"passed": "ok  ", "failed": "FAIL", "todo": "TODO", "error": "ERR "}[r["status"]]
        print(f"{mark} puzzle {r['puzzle']:>2} {r['name']:<20} {r['seconds']:.2f} s")
        if r["message"]:
            print("     " + r["message"].replace("\n", "\n     "))
    passed = sum(r["status"] == "passed" for r in records)
    print(f"{passed} of {len(records)} checks passed.")

    if not args.only:
        path = write_result(
            OUT / "step1_gpu_puzzles.json",
            {
                "simulator": "numba CUDA simulator (NUMBA_ENABLE_CUDASIM=1)",
                "puzzles": len({r["puzzle"] for r in records}),
                "checks": records,
                "checks_passed": passed,
                "total_seconds": time.perf_counter() - started,
            },
        )
        print(f"Wrote {path}")
    return 0 if records and passed == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
