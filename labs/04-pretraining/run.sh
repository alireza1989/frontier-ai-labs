#!/usr/bin/env bash
# Lab 04 · Pretraining: data and scaling laws
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh label    LLM labelling for step 3 (paid; pass --model, or --dry-run for the cost)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="04-pretraining"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU, about 3 GB download, 9 GB of disk for all steps|Get raw text"
    "step2|0|laptop CPU, about 35 minutes|Build a pipeline with datatrove"
    "step3|0|laptop CPU (the LLM labelling, ./run.sh label, needs an API key)|Train a quality classifier"
    "step4|0|Mac with Apple silicon (MLX), about 80 minutes|Train two twins"
    "step5|0|laptop CPU|Check for leaks"
    "step6|1|one rented GPU|Fit a scaling law"
    "step7|1|one rented GPU|Test the prediction"
    "step8|1|one rented GPU|Try rewriting"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | label | step4 | step5) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
