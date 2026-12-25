#!/usr/bin/env bash
# Lab 04 · Pretraining: data and scaling laws
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="04-pretraining"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU, about 20 GB of free disk|Get raw text"
    "step2|0|laptop CPU, about 20 GB of free disk|Build a pipeline with datatrove"
    "step3|0|laptop and an LLM API key|Train a quality classifier"
    "step4|0|Mac with Apple silicon (MLX) or a GPU; takes hours|Train two twins"
    "step5|0|laptop CPU, about 20 GB of free disk|Check for leaks"
    "step6|1|one rented GPU|Fit a scaling law"
    "step7|1|one rented GPU|Test the prediction"
    "step8|1|one rented GPU|Try rewriting"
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
