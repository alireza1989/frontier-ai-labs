"""What the capstone needs, stage by stage, and how far each stage has got.

`python pipeline.py status` lists each stage, the labs it reuses, how many committed result files
each lab has, whether the stage has a result file from a full run (results/) or a --small run
(outputs/small/results/), and which pre-registered values are still unset. `python pipeline.py
check` parses every config and lists, per stage, what a full run would refuse to start without.
Neither runs anything else or calls anything. The stages themselves are in stages/.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from stages import common

ROOT = Path(__file__).resolve().parent
LABS = ROOT.parent / "labs"

# stage: (course week, config, labs it reuses, hardware, what it hands over)
STAGES = {
    "train": (
        21,
        "train.toml",
        ["07-posttraining", "08-thinking", "09-rl", "19-continual"],
        "one H100",
        "a trained checkpoint that passed the forgetting suite",
    ),
    "serve": (
        22,
        "serve.toml",
        ["01-gpu", "06-serving", "16-diffusion-lm"],
        "one H100",
        "TTFT, TPOT, throughput and cost per million tokens against a target",
    ),
    "run": (
        23,
        "run.toml",
        ["10-loops", "11-harness", "12-evaluation"],
        "one H100 for serving, Docker, plus API credit for the baseline",
        "results/runs.json",
    ),
    "inspect": (
        24,
        "inspect.toml",
        ["20-interpretability", "21-safety"],
        "one H100 or a large Mac",
        "probe results and a feature diff against the base",
    ),
}


def result_count(lab: str) -> int:
    return len(list((LABS / lab / "results").glob("*.json")))


def status() -> str:
    cfgs = common.load_configs()
    lines = ["Capstone status. Full runs: not run yet unless a results/ file is listed.", ""]
    for name, (week, cfg, labs, hw, out) in STAGES.items():
        full = (ROOT / "results" / f"{name}.json").exists()
        small = (ROOT / "outputs" / "small" / "results" / f"{name}.json").exists()
        lines.append(f"{name} (week {week}): config configs/{cfg}; needs {hw}; hands over {out}")
        lines.append(
            f"    full run result: {'results/' + name + '.json' if full else 'none'}; "
            f"--small result: {'yes' if small else 'none'}"
        )
        missing = common.missing_preregistered(cfgs, name)
        lines.append(f"    unset before a full run: {', '.join(missing) if missing else 'nothing'}")
        for lab in labs:
            lines.append(f"    {lab}: {result_count(lab)} committed result files")
    return "\n".join(lines)


def check() -> dict:
    out = {}
    for cfg in sorted((ROOT / "configs").glob("*.toml")):
        try:
            tomllib.loads(cfg.read_text())
            out[cfg.name] = "ok"
        except tomllib.TOMLDecodeError as err:
            out[cfg.name] = f"error: {err}"
    return out


def small_log() -> Path:
    """Write results/small_run.json: a short record of the last --small run of every stage, read
    from outputs/small/results/ (which git ignores): each stage's status, seconds, date and the
    commit it ran at. It holds no measurement of the method; the --small numbers mean nothing."""
    import json

    from flab import write_result

    small = ROOT / "outputs" / "small" / "results"
    stages = {}
    for name in STAGES:
        path = small / f"{name}.json"
        if not path.exists():
            sys.exit(f"{path.relative_to(ROOT)} is missing: run ./run.sh {name} --small first")
        record = json.loads(path.read_text())
        r, env = record["result"], record["environment"]
        stages[name] = {
            "status": r["status"],
            "stage_seconds": r["stage_seconds"],
            "date": env["date"],
            "git_commit": env["git_commit"],
        }
    order = sorted(STAGES, key=lambda s: stages[s]["date"])
    result = {
        "what": "the last --small run of each stage: a tiny random model, each lab's smoke sizes "
        "and placeholder settings. It shows the code path ran; its scores mean nothing.",
        "stages": stages,
        "ran_in_order": order == list(STAGES),
        "total_stage_seconds": sum(s["stage_seconds"] for s in stages.values()),
    }
    out = write_result(ROOT / "results" / "small_run.json", result)
    print(f"wrote {out.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        print(status())
    elif cmd == "check":
        results = check()
        for k, v in results.items():
            print(f"{k}: {v}")
        if set(results.values()) != {"ok"}:
            sys.exit(1)
        cfgs = common.load_configs()
        for stage in common.STAGES:
            missing = common.missing_preregistered(cfgs, stage)
            verdict = "may start" if not missing else f"would refuse ({len(missing)} unset)"
            print(f"full {stage}: {verdict}")
            for m in missing:
                print(f"    {m}")
    elif cmd == "small-log":
        small_log()
    else:
        sys.exit("usage: python pipeline.py status|check|small-log")
