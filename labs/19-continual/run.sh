#!/usr/bin/env bash
# Lab 19 · Continual learning
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="19-continual"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Make knowledge the model cannot already have"
    "step2|0|laptop CPU|Build a forgetting suite"
    "step3|0|laptop CPU|Run the memory baseline"
    "step4|0|Mac with 16 GB+ (MLX)|Fine-tune on a Mac"
    "step5|0|laptop CPU|Plot the trade"
    "step6|1|one H100|Implement self-distillation"
    "step7|1|one H100|Learn skills in sequence"
    "step8|1|one H100|Test the forgetting law"
    "step9|1|one H100|Repair damage"
    "step10|2|not stated|Sparse memory updates"
    "step11|2|not stated|An online loop"
    "step12|2|not stated|Test-time memory"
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
