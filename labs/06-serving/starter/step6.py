# Same as solution/step6.py: nothing to write in this file.
"""Step 6: ablations. Starting from step 5's vLLM setup, change one knob at a time (prefix
caching off, a smaller chunked-prefill budget, FP8 weights, FP8 KV cache), replay both of
step 5's traces twice with each, and rank the knobs by how much they moved the results.

Status: ran on 31 December 2026 on one H100 80 GB, vLLM only
(results/step6_ablations_vllm.json and results/step6/vllm/).

Run with ./run.sh step6 after step 5 (it reads step 5's results to pick the arrival rates).
`--engine sglang` runs the same ablations on SGLang. `--plan` prints the runs and starts
nothing.

The arrival rate for each workload is the highest of step 5's rates at which the baseline
still met both targets (TTFT under 1 s, TPOT under 50 ms) for 90% of requests: busy, but not
past the point where every queue just grows. `--rate-unique` and `--rate-agent` override it.

Both repeats of a configuration run on the same server, one after the other, with different
token ids, so the spread between them is the run-to-run noise of the load and the engine, not
of a server restart. A knob whose effect is smaller than that spread is reported as not
mattering (analysis.rank_knobs). Each run is its own file under results/step6/<engine>/.
"""

from __future__ import annotations

import argparse

from flab import write_result

from .analysis import rank_knobs
from .engines import BASELINE, ENGINES, Server, with_knob
from .step5 import RATES, WORKLOADS, measure, run_path
from .tier1 import OUT, SMALL, done, load, stored

REPEATS = 2  # the brief asks for at least two
KNOBS = {
    "baseline": BASELINE,
    "prefix cache off": with_knob("prefix_caching", False),
    "chunk 2048": with_knob("chunk", 2048),
    "fp8 weights": with_knob("fp8_weights", True),
    "fp8 kv cache": with_knob("fp8_kv", True),
}


def pick_rate(engine: str, workload: str, share: float = 0.9) -> float:
    """The highest of step 5's rates at which `engine`'s baseline met both targets for
    `share` of requests, or the lowest rate if none did."""
    rates = sorted(RATES[workload])
    best = rates[0]
    for rate in rates:
        path = run_path(engine, workload, rate, 0)
        if not stored(path):
            raise FileNotFoundError(f"{path} is missing: run step 5 first, or pass the rate")
        if load(path)["summary"].get("slo_met_share", 0) >= share:
            best = rate
    return best


def ablation_path(engine: str, workload: str, knob: str, repeat: int):
    name = knob.replace(" ", "-")
    return OUT / "step6" / engine / f"{workload}-{name}-rep{repeat}.json"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--engine", default="vllm", choices=ENGINES)
    p.add_argument("--rate-unique", type=float)
    p.add_argument("--rate-agent", type=float)
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    args = p.parse_args(argv)

    given = {"unique": args.rate_unique, "agent": args.rate_agent}

    def rate_for(w: str) -> float:
        if given[w]:
            return given[w]
        try:
            return pick_rate(args.engine, w)
        except FileNotFoundError:
            if args.plan:  # step 5 has not run here; show the plan at its lowest rate
                return sorted(RATES[w])[0]
            raise

    rates = {w: rate_for(w) for w in WORKLOADS}
    print(f"rates: {rates}" + (" (small dry run)" if SMALL else ""))

    for knob, knobs in KNOBS.items():
        pending = [
            (w, rep)
            for w in WORKLOADS
            for rep in range(REPEATS)
            if not stored(ablation_path(args.engine, w, knob, rep))
        ]
        server = Server(args.engine, knobs)
        print(f"{knob}: {len(pending)} runs to do. Server: {' '.join(server.cmd)}")
        if args.plan or not pending:
            continue
        with server:
            info = server.info()
            for w, rep in pending:
                path = ablation_path(args.engine, w, knob, rep)
                if done(path):
                    continue
                result = measure(server, w, rates[w], rep)
                result["knob"] = knob
                result["server"] = info
                write_result(path, result)
    if args.plan:
        return

    out = {"engine": args.engine, "rates": rates, "repeats": REPEATS, "workloads": {}}
    for w in WORKLOADS:
        runs = {}
        for knob in KNOBS:
            paths = [ablation_path(args.engine, w, knob, rep) for rep in range(REPEATS)]
            if not all(stored(p) for p in paths):
                print("some runs are missing; rerun this step to finish them")
                return
            runs[knob] = [load(p)["summary"] for p in paths]
        ranked = rank_knobs(runs)
        out["workloads"][w] = {"runs": runs} | ranked
        print(f"{w}: knobs from most to least effect: {ranked['ranking']}")
        for knob in ranked["ranking"]:
            d = ranked["knobs"][knob]
            moved = [m for m, v in d["metrics"].items() if v["matters"]]
            print(f"  {knob}: score {d['score']:.2f}, moved {moved or 'nothing beyond the spread'}")
    print(f"wrote {write_result(OUT / f'step6_ablations_{args.engine}.json', out)}")


if __name__ == "__main__":
    main()
