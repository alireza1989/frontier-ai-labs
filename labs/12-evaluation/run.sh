#!/usr/bin/env bash
# Lab 12 · Evaluation: is the gain real?
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="12-evaluation"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and an API key|Install Harbor"
    "step2|0|laptop with Docker and an API key|Repeat five times"
    "step3|0|laptop with Docker and an API key|Change only the container"
    "step4|0|laptop with Docker and an API key|Compute pass^k"
    "step5|0|laptop with Docker (the oracle needs no API)|Write 20 private tasks"
    "step6|1|laptop with Docker|Red-team your checkers"
    "step7|1|laptop|Apply the Agentic Benchmark Checklist"
    "step8|1|laptop with Docker and an API key|Calibrate a judge"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6 | step7 | step8) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
