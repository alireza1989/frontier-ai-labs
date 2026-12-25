#!/usr/bin/env bash
# Lab 15 · Generating images and video
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="15-images"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Train on 2D points first"
    "step2|0|laptop (MPS or a GPU helps)|Move to images"
    "step3|0|laptop (MPS or a GPU helps)|Sweep guidance"
    "step4|0|laptop (MPS or a GPU helps)|Distil"
    "step5|1|one rented GPU|Benchmark an open model"
    "step6|1|one rented GPU|Try a distilled checkpoint"
    "step7|1|one rented GPU|Make synthetic data"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1) uv run python solution/step1.py "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    *) not_written "$1" ;;
esac
