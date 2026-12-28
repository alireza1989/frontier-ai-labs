"""What the capstone needs, stage by stage, and which of it exists.

`python pipeline.py status` lists each stage, the labs it reuses, how many committed result files
each lab has, and the config file. It runs nothing and calls nothing. `python pipeline.py check`
loads every config and reports any that does not parse.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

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
        "one H100 for serving, plus API credit for the baseline",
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
    lines = ["Capstone status. Nothing in the capstone itself has been run.", ""]
    for name, (week, cfg, labs, hw, out) in STAGES.items():
        lines.append(f"{name} (week {week}): config configs/{cfg}; needs {hw}; hands over {out}")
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
        for k, v in check().items():
            print(f"{k}: {v}")
    else:
        sys.exit("usage: python pipeline.py status|check")
