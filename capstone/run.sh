#!/usr/bin/env bash
# Capstone: one small model through the whole stack. README.md says what each stage does.
#
#   ./run.sh status      what each stage needs, what has run, what is unset before a full run
#   ./run.sh check       parse every config; list what each full stage would refuse to start without
#   ./run.sh test        the CPU tests
#   ./run.sh small-log   write results/small_run.json from the last --small run of each stage
#   ./run.sh report      the dashboard and the model card's numbers, from results/ (add --small
#                        for outputs/small/results/)
#   ./run.sh train   [--small] [--plan]
#   ./run.sh serve   [--small] [--plan]
#   ./run.sh run     [--small] [--plan] [--yes] [--no-api]
#   ./run.sh inspect [--small] [--plan]
#
# --small runs a stage's whole code path on a laptop with a tiny random model and writes to
# outputs/small/ (ignored by git). Without it a stage is the full run on one H100: it refuses to
# start while a PRE-REGISTER value in configs/ is unset (exit code 4), and the train stage stops
# with exit code 5 if a checkpoint fails the forgetting gate. Run the stages in order: serve, run
# and inspect use the train stage's model.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-status}" in
    status) uv run python pipeline.py status ;;
    check) uv run python pipeline.py check ;;
    report) uv run python dashboard.py "${@:2}" ;;
    small-log) uv run python pipeline.py small-log ;;
    test) uv run pytest -m cpu "${@:2}" ;;
    train | serve | run) uv run python -m "stages.$1" "${@:2}" ;;
    inspect) uv run python -m stages.inspect_stage "${@:2}" ;;
    *)
        echo "Unknown command '$1'. See the top of run.sh." >&2
        exit 2
        ;;
esac
