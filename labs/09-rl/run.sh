#!/usr/bin/env bash
# Lab 09 · Environments and reward hacking
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="09-rl"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Pick an enterprise-shaped task"
    "step2|0|laptop CPU|Build it in verifiers"
    "step3|0|laptop, an API key and Qwen3-1.7B running locally|Calibrate difficulty"
    "step4|0|laptop CPU|Red-team the reward"
    "step5|0|laptop with Docker|Make it a benchmark"
    "step6|1|one or two H100s|Train"
    "step7|1|one or two H100s|Profile the loop"
    "step8|1|one or two H100s|Compare synchronous and asynchronous"
    "step9|1|one or two H100s|Watch the mismatch"
    "step10|1|one or two H100s|Predict the ending"
    "step11|1|one or two H100s|Score it in Harbor"
    "step12|2|one 8×H100 node for a day|Go MoE"
    "step13|2|one 8×H100 node for a day|Synthesize environments"
    "step14|2|one 8×H100 node for a day|Add sandboxes"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

run_step_group() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, group $UV_RUN_GROUP)"
    PYTHONPATH="$pkg:." uv run --group "$UV_RUN_GROUP" python -m "$pkg.$1" "${@:2}"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step4) run_step "$1" "${@:2}" ;;
    # These need a dependency group; the groups conflict, so each step names its own.
    step2) UV_RUN_GROUP=train run_step_group "$1" "${@:2}" ;;
    step3) UV_RUN_GROUP=local run_step_group "$1" "${@:2}" ;;
    step5) UV_RUN_GROUP=bench run_step_group "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
