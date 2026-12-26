#!/usr/bin/env bash
# Lab 20 · Interpretability: looking inside
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="20-interpretability"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|a browser (Neuronpedia)|Trace three behaviours"
    "step2|0|laptop or a free Colab GPU|Test one graph causally"
    "step3|0|laptop CPU|Learn the hooks"
    "step4|0|laptop and an API key for the judge|Race a probe against a judge"
    "step5|0|laptop (MPS helps)|Steer"
    "step6|1|one rented GPU|Use real dictionaries"
    "step7|1|one rented GPU|Replicate the reality check"
    "step8|1|one rented GPU|Diff your own fine-tune"
    "step9|1|one rented GPU|Read an agent's mind"
    "step10|2|not stated|Interpret experts"
    "step11|2|not stated|Train your own dictionary"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step2 | step3 | step4 | step5) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
