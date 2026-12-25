#!/usr/bin/env bash
# Lab 07 · Post-training: from text predictor to assistant
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="07-posttraining"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with Apple silicon (mlx-lm) and network|SFT with LoRA"
    "step2|0|Mac with Apple silicon (MPS) or CPU, and network|GRPO by hand"
    "step3|0|Mac with Apple silicon (MPS) or CPU, and network|DPO by hand"
    "step4|1|one H100|The pipeline"
    "step5|1|one H100|One scoreboard"
    "step6|1|one H100|On-policy distillation"
    "step7|1|one H100|LoRA vs full fine-tuning"
    "step8|2|Tinker account or one 8×H100 node|Reproduce a cookbook recipe"
    "step9|2|Tinker account or one 8×H100 node|Self-distillation"
    "step10|2|Tinker account or one 8×H100 node|Forgetting"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
