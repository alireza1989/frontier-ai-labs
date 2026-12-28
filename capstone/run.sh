#!/usr/bin/env bash
# Capstone. A scaffold: no stage has been run.
#
#   ./run.sh status    what each stage needs and which lab results exist
#   ./run.sh check     parse every config
#   ./run.sh report    the dashboard, from results/runs.json (exits if there are no runs)
#   ./run.sh test      the tests
#   ./run.sh train | serve | run | inspect    not written: they need a GPU (exit code 3)
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-status}" in
    status) uv run python pipeline.py status ;;
    check) uv run python pipeline.py check ;;
    report) uv run python dashboard.py "${@:2}" ;;
    test) uv run pytest -m cpu "${@:2}" ;;
    train | serve | run | inspect)
        echo "Stage '$1' is not written yet. Status: not run yet. It needs a GPU; see configs/ and README.md." >&2
        exit 3
        ;;
    *)
        echo "Unknown command '$1'. See the top of run.sh." >&2
        exit 2
        ;;
esac
