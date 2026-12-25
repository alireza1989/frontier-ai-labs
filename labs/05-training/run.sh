#!/usr/bin/env bash
# Lab 05 · Splitting one model across many GPUs
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="05-training"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Memory calculator"
    "step2|0|laptop CPU and network|Read the parallelism code"
    "step3|0|Mac with Apple silicon (MPS) or CPU, and network|Muon vs AdamW"
    "step4|1|one node with 2 to 4 GPUs|FSDP2 vs DDP"
    "step5|1|2 to 4 H100s|Float8"
    "step6|1|one node with 2 to 4 GPUs|Profile one step"
    "step7|1|one node with 2 to 4 GPUs|Report MFU"
    "step8|2|one 8×H100 node|Layout sweep"
    "step9|2|one 8×H100 node|Long context"
    "step10|2|one 8×H100 node|MoE"
    "step11|2|one 8×H100 node|Failure drill"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
