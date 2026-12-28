#!/usr/bin/env bash
# Lab 21 · Alignment and safety
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="21-safety"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop and an API key|Install Inspect"
    "step2|0|laptop with Docker and an API key|Build a reward-hacking task"
    "step3|0|laptop and an API key|Write a monitor"
    "step4|0|laptop with Docker and an API key|Stack defences"
    "step5|1|one rented GPU and an API key for the judge|Reproduce emergent misalignment, small"
    "step6|1|one rented GPU and an API key for the judge|Check refusals again"
    "step7|1|one rented GPU and an API key for the judge|Probe"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
