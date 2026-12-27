#!/usr/bin/env bash
# Lab 16 · Diffusion language models
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="16-diffusion-lm"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with Apple silicon or a CUDA GPU|Train two twins"
    "step2|0|Mac with Apple silicon or a CUDA GPU|Turn the step dial"
    "step3|0|Mac with Apple silicon or a CUDA GPU|Test infilling"
    "step4|0|Mac with Apple silicon or a CUDA GPU|Probe reversal"
    "step5|1|one H100|Run open dLLMs fast"
    "step6|1|one H100|Map the frontier"
    "step7|1|one H100|Find the crossover"
    "step8|1|one H100|Draft with diffusion"
    "step9|1|an API key for Mercury 2 (a few dollars)|Try the commercial edge"
    "step10|2|2 to 8 GPUs|RL a dLLM"
    "step11|2|2 to 8 GPUs|Convert an AR model"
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
