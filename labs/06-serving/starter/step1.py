# Same as solution/step1.py: nothing to write in this file.
"""Step 1: the scheduler, and the check that it does not invent speed.

Run with ./run.sh step1 (a few seconds). Writes step1_scheduler.json.

Reading nano-vllm came first; the README says what I took from it. The scheduler itself is
simulator.py (policies), kvblocks.py (paged blocks) and roofline.py (step times).

The check from the brief: on a trace where every request has the same length, continuous
batching must match static batching. If it were faster, the scheduler would be getting speed
from somewhere other than the roofline. The same trace is run with several batch sizes and
shapes. The control is a trace with mixed output lengths, where continuous batching should
win: static batching keeps finished requests in the batch as padding.
"""

from __future__ import annotations

from flab import results_dir, write_result

from .shared import HARDWARE, MODEL
from .simulator import SimConfig, simulate
from .workloads import equal_trace, synthetic_trace

OUT = results_dir(__package__)
# prompt tokens, output tokens, batch size (max_seqs), requests
EQUAL_CASES = [(1000, 200, 32, 128), (500, 100, 16, 100), (4000, 50, 64, 192), (200, 400, 8, 40)]
HUGE = 10**9  # a token budget so large that a whole batch's prompts fit in one prefill step


def run_equal() -> list[dict]:
    rows = []
    for prompt, out, batch, n in EQUAL_CASES:
        trace = equal_trace(n, prompt, out)
        row = {"prompt_tokens": prompt, "output_tokens": out, "batch_size": batch, "requests": n}
        for policy in ("static", "continuous"):
            r = simulate(
                MODEL, HARDWARE, SimConfig(policy, max_seqs=batch, token_budget=HUGE), trace
            )
            row[policy] = {"makespan_s": r.makespan, **r.summary()}
        row["makespan_ratio"] = row["continuous"]["makespan_s"] / row["static"]["makespan_s"]
        rows.append(row)
        print(
            f"  {n} requests of {prompt}+{out} tokens, batch {batch}: static "
            f"{row['static']['makespan_s']:.4f} s, "
            f"continuous {row['continuous']['makespan_s']:.4f} s",
            flush=True,
        )
    return rows


def run_control() -> dict:
    trace = synthetic_trace(300, rate=1e6, seed=1, long_share=0.0)  # all arrive at once
    out = {}
    for policy in ("static", "continuous"):
        r = simulate(MODEL, HARDWARE, SimConfig(policy, max_seqs=64, token_budget=HUGE), trace)
        out[policy] = {
            "makespan_s": r.makespan,
            "output_tokens_per_s": r.summary()["output_tokens_per_s"],
        }
    out["speedup"] = out["static"]["makespan_s"] / out["continuous"]["makespan_s"]
    print(
        f"  mixed lengths, all at once: static {out['static']['makespan_s']:.2f} s, "
        f"continuous {out['continuous']['makespan_s']:.2f} s ({out['speedup']:.2f}x)",
        flush=True,
    )
    return out


def main() -> None:
    print("Equal-length traces: continuous batching should match static batching.")
    equal = run_equal()
    print("Control: mixed output lengths.")
    control = run_control()
    path = write_result(
        OUT / "step1_scheduler.json",
        {
            "model": MODEL.name,
            "hardware_assumed": HARDWARE.name,
            "hardware_note": "A roofline with assumed efficiencies, not a measurement.",
            "equal_length": equal,
            "mixed_length_control": control,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
