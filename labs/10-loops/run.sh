#!/usr/bin/env bash
# Lab 10 · The agent loop
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="10-loops"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and an API key|Write the loop"
    "step2|0|laptop with Docker and an API key|Get a baseline"
    "step3|0|laptop with Docker and an API key|Add the ingredients one at a time"
    "step4|0|laptop with Docker and an API key|Build the ablation table"
    "step5|0|laptop and an API key (web search)|Turn it into a research agent"
    "step6|1|one H100|Run on your own model"
    "step7|1|one H100|Run overnight"
    "step8|1|one H100|Keep a failure log"
    "step9|1|one H100|Run a ratchet loop"
    "step10|2|not stated|Scale out"
    "step11|2|not stated|Close the loop with training"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
