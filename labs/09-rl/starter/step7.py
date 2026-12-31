# Same as solution/step7.py: nothing to write in this file.
"""Step 7: where a step of the loop spends its time, for short and long episodes.

Run with ./run.sh step7 on the GPU machine after step 6, or with --smoke on a laptop.

Runs `turns2` and `turns6` of tier1.toml (20 synchronous steps each, where the model may call the
run_sql tool before it answers, in at most 2 or 6 replies) and reads the first 20 steps of
`main` (one reply, no tool). For each it averages the seconds per step spent syncing weights,
generating (tool calls included), grading and training, leaving out the first step (warm-up).
The check: the four parts, plus the checkpoint saving that falls inside some steps, add up to
the measured step time within 5%. Writes step7_profile.json and step7_profile.png.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import curves, loop, rlconfig

RUNS = {"main": "1 reply, no tool", "turns2": "up to 2 replies", "turns6": "up to 6 replies"}


def plot(profiles: dict, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots()
    labels = [RUNS[n] for n in profiles]
    bottom = [0.0] * len(profiles)
    for part in (*curves.PARTS, "other"):
        values = [
            p["seconds_per_step"][part]
            if part != "other"
            else p["checkpoint"] + max(p["unaccounted"], 0)
            for p in profiles.values()
        ]
        ax.bar(labels, values, bottom=bottom, label=part)
        bottom = [b + v for b, v in zip(bottom, values, strict=True)]
    ax.scatter(
        labels,
        [p["step"] for p in profiles.values()],
        color="#191919",
        zorder=3,
        label="measured step time",
    )
    ax.set_ylabel("seconds per step")
    ax.set_title("Step 7: time per step by part")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fplot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    records = {name: loop.ensure(name, a.smoke, __package__) for name in RUNS}
    n = cfg["runs"]["turns2"]["steps"]
    profiles = {name: curves.profile(loop.metrics_of(root, name)[:n]) for name in RUNS}
    plot(profiles, out / "step7_profile.png")
    result = {
        "steps_profiled": n,
        "profiles": profiles,
        "runs": {
            k: {kk: vv for kk, vv in v.items() if kk != "skipped"} for k, v in records.items()
        },
        "check_parts_add_up": all(p["verdict"] for p in profiles.values()),
        # replies per episode at every step, to see when a run starts or stops calling the tool
        "mean_turns_per_step": {
            name: [r["mean_turns"] for r in loop.metrics_of(root, name)[:n]] for name in RUNS
        },
    }
    for name, p in profiles.items():
        print(name, {k: p[k] for k in ("step", "four_parts", "unaccounted_share", "largest_part")})
    print(f"wrote {write_result(out / 'step7_profile.json', result)}")


if __name__ == "__main__":
    main()
