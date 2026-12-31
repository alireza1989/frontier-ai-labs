# Same as solution/step7.py: nothing to write in this file.
"""Step 7: test the prediction.

Run with ./run.sh step7 after step 6, on a machine with an NVIDIA GPU (the Tier 1
environment). Writes step7_F.json (the run), step7_prediction.json and step7_prediction.png.

It trains F, the model of about twice E's parameters, with the same recipe as step 6 (20 tokens
per parameter, the learning-rate multiplier step 6 chose, the same data and validation set),
and compares its validation loss with the loss step 6 predicted before F was trained. The
course's bar is a prediction within 2% of the measured loss. The main prediction is the
straight line in log-log; the fit with a floor is reported next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from flab import results_dir, write_result

from . import corpus, scaling, step6

OUT = results_dir(__package__)


def compare(measured: float, predicted: float) -> dict:
    err = (measured - predicted) / measured
    return {
        "predicted": predicted,
        "error_percent": round(100 * err, 3),
        "within_2_percent": abs(err) <= 0.02,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    step6.add_arguments(ap)
    args = ap.parse_args()
    s6_path = OUT / "step6_scaling.json"
    if not s6_path.exists():
        sys.exit(f"{s6_path} doesn't exist. Run step 6 first.")
    s6 = json.loads(s6_path.read_text())["result"]
    t0 = time.perf_counter()
    # The corpus is step 6's; make sure it is there, without rewriting step 6's result file.
    corpus.prepare(step6.tokens_needed(), args.workers, args.datatrove)

    plan = scaling.plan_run(scaling.bigger(), s6["lr_multiplier"])
    if plan.compute != s6["prediction"]["compute_6nd"]:
        sys.exit("F's plan differs from the one step 6 predicted for; was scaling.py changed?")
    r = step6.run_or_load(plan, OUT / f"step7_{scaling.bigger().name}.json", args)
    measured = r["final"]["val_loss"]
    pred = s6["prediction"]

    # For information only: the line refitted with F as a sixth point.
    points = s6["points"] + [{"compute_6nd": plan.compute, "val_loss": measured}]
    refit = scaling.fit_power_law(
        [p["compute_6nd"] for p in points], [p["val_loss"] for p in points]
    )
    result = {
        "run": plan.name,
        "parameters": r["model"]["parameters"],
        "parameters_ratio_to_largest_in_step6": round(
            r["model"]["parameters"] / max(p["parameters"] for p in s6["points"]), 3
        ),
        "tokens": plan.tokens,
        "compute_6nd": plan.compute,
        "measured_val_loss": measured,
        "power_law": compare(measured, pred["loss_power_law"]),
        "with_floor": compare(measured, pred["loss_with_floor"]),
        "main": "power_law",
        "refit_with_six_points": refit,
        "seconds_this_session": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(result, indent=1))
    print(write_result(OUT / "step7_prediction.json", result))
    step6.draw(
        s6["points"],
        {k: s6[k] for k in ("fit_power_law", "fit_with_floor", "prediction")},
        OUT / "step7_prediction.png",
        measured={"val_loss": measured},
    )


if __name__ == "__main__":
    main()
