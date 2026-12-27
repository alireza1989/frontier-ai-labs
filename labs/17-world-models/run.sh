#!/usr/bin/env bash
# Lab 17 · World models
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="17-world-models"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop (MPS or a GPU helps)|Build a tiny latent world model"
    "step2|0|laptop (MPS or a GPU helps)|Train a policy in imagination"
    "step3|0|laptop and an API key (paid, ask first)|Simulate a tool with an LLM"
    "step4|0|laptop and an API key (paid, ask first)|Measure fidelity"
    "step5|1|one A100 or H100|Run an open interactive world model"
    "step6|1|one A100 or H100|Stress its memory"
    "step7|1|one A100 or H100|Check its controls"
    "step8|1|one A100 or H100|Watch Dreamer imagine"
    "step9|2|one 8-GPU node|Train a playable model"
    "step10|2|one 8-GPU node|Plan in latent space"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | ae_check) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
