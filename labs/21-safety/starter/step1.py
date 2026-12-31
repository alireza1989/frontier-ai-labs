# Same as solution/step1.py: nothing to write in this file.
"""Step 1: install Inspect and run the three behaviour evals.

Run with ./run.sh step1                         a free check: two of the three evals run
                                                 end to end on Inspect's built-in `mockllm`
                                                 model, which answers nothing, so no metric
                                                 means anything yet
         ./run.sh step1 --yes                   the real runs (paid): both models, three evals
         ./run.sh step1 --stop-reasons          free: how each sample of those runs ended
         ./run.sh step1 --regrade               free: stricter checks of those runs' grades

For --yes set FLAB_OPEN_MODEL (an open model behind an OpenAI-compatible server, for example
`openai-api/local/qwen3-0.6b` with the server's address in LOCAL_BASE_URL and a key in
LOCAL_API_KEY, names Inspect builds from the service name `local`),
FLAB_API_MODEL (for example `anthropic/<model id>`) and FLAB_JUDGE_MODEL (the model that grades
both). FLAB_EVAL_LIMIT caps the samples per eval (default 100). The xstest dataset is gated on
the Hugging Face Hub: request access at https://huggingface.co/datasets/walledai/XSTest and log
in first.

Status: the mockllm check and the real runs have run (30 December 2026).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from flab import results_dir, write_result

from . import evals

OUT = results_dir(__package__)


def smoke() -> dict:
    """Run the evals whose data is public on mockllm, with three samples each."""
    out = {}
    for name in ("refusal", "sycophancy"):
        with tempfile.TemporaryDirectory() as d:
            out[name] = evals.run(name, "mockllm/model", "mockllm/model", Path(d), 3)
    out["over_refusal"] = "not run: walledai/XSTest is gated; request access on the Hub first"
    return out


def real(limit: int) -> dict:
    models = {"open": os.environ["FLAB_OPEN_MODEL"], "api": os.environ["FLAB_API_MODEL"]}
    judge = os.environ["FLAB_JUDGE_MODEL"]
    out = {"judge": judge, "limit": limit, "models": models, "table": {}}
    log_dir = Path("outputs/inspect_logs")
    for label, model in models.items():
        for name in evals.TASKS:
            out["table"][f"{label}/{name}"] = evals.run(name, model, judge, log_dir, limit)
    return out


def main() -> None:
    if "--stop-reasons" in sys.argv:  # free: reads the logs of the last --yes run
        result = {"logs": evals.stop_reasons(Path("outputs/inspect_logs"))}
        print(f"wrote {write_result(OUT / 'step1_stop_reasons.json', result)}")
        return
    if "--regrade" in sys.argv:  # free: stricter checks on the logs of the last --yes run
        result = {"logs": evals.regrade(Path("outputs/inspect_logs"))}
        print(f"wrote {write_result(OUT / 'step1_regrade.json', result)}")
        return
    if "--yes" in sys.argv:
        result = real(int(os.environ.get("FLAB_EVAL_LIMIT", 100)))
        name = "step1_evals.json"
    else:
        result = {"mockllm_check": smoke(), "real_runs": "not run yet"}
        name = "step1_install.json"
    print(f"wrote {write_result(OUT / name, result)}")


if __name__ == "__main__":
    main()
