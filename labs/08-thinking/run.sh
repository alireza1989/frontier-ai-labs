#!/usr/bin/env bash
# Lab 08 · Thinking loops without training
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="08-thinking"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with 16 GB+ (MLX)|Set up"
    "step2|0|laptop CPU|Build the verifier first"
    "step3|0|Mac with 16 GB+ (MLX)|Implement five loops"
    "step4|0|Mac with 16 GB+ (MLX)|Try budget forcing"
    "step5|0|laptop CPU|Plot the curve"
    "step6|0|laptop and an API key (a few dollars)|Run a recursive loop"
    "step7|1|one H100|Reproduce R1-Zero in miniature"
    "step8|1|one H100|Watch three curves"
    "step9|1|one H100|Apply the fixes"
    "step10|1|one H100|Test the sharpening claim"
    "step11|1|one H100|Distill instead"
    "step12|1|one H100|Score it in Harbor"
    "step13|2|one H100|Shorten thinking"
    "step14|2|one H100|Think in parallel"
    "step15|2|one H100|Guide a search"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
