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
    else:
        sys.exit("usage: python pipeline.py status|check")
