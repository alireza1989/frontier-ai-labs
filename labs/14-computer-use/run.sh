#!/usr/bin/env bash
# Lab 14 · Computer use and documents
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="14-computer-use"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and lots of free disk|Use sites you are allowed to attack"
    "step2|0|laptop with Docker and an API key|Build three agents"
    "step3|0|laptop with Docker and an API key|Measure"
    "step4|0|laptop with Docker|Wrap it for Harbor"
    "step5|0|laptop with Docker and an API key|Attack it"
    "step6|0|laptop with Docker and an API key|Defend it"
    "step7|0|laptop|Collect 30 messy pages"
    "step8|0|laptop|Label the fields"
    "step9|0|laptop and an API key|Compare parsers"
    "step10|1|one H100|Go open"
    "step11|1|one H100|Run a public slice"
    "step12|2|not stated|Train grounding"
    "step13|2|not stated|Train the agent"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

run_step_group() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, group $UV_RUN_GROUP)"
    PYTHONPATH="." uv run --group "$UV_RUN_GROUP" python -m "$pkg.$1" "${@:2}"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6) UV_RUN_GROUP=web run_step_group "$1" "${@:2}" ;;
    step7 | step8 | step9) UV_RUN_GROUP=documents run_step_group "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
