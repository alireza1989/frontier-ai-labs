#!/usr/bin/env bash
# Lab 11 · Context engineering: what the model sees
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="11-harness"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and an API key|Split the tasks before touching anything"
    "step2|0|laptop with Docker and an API key|Measure the noise floor"
    "step3|0|laptop with Docker and an API key|Instrument everything"
    "step4|0|laptop with Docker and an API key|Apply context changes one at a time"
    "step5|0|laptop with Docker and an API key|Apply tool changes"
    "step6|0|laptop with Docker and an API key|Package one skill"
    "step7|1|laptop with Docker and an API key|Run a small Meta-Harness"
    "step8|1|laptop with Docker and an API key|Open the sealed split"
    "step9|1|the vLLM server from lab 10 (one H100)|Swap the model"
    "step10|2|one GPU|Let the model manage context"
    "step11|2|one GPU|Distill the harness"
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
