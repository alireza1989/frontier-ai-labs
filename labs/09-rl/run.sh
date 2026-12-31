#!/usr/bin/env bash
# Lab 09 · Environments and reward hacking
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 6 to 11) runs on a Linux machine with NVIDIA GPUs (two for the split layout in
# tier1.toml), in its own environment (tier1/):
#   ./run.sh tier1-smoke    steps 6 to 11 with a tiny random model, on the GPU with vLLM, in
#                           minutes, to check the environment before the long run
#   ./run.sh tier1          steps 6 to 11 in order (each skips or resumes what is done)
# ./run.sh step6 --smoke (or step7 ... step11, or tier1 --smoke) runs on a laptop CPU instead,
# in this lab's main environment, with transformers in place of vLLM.
# ./run.sh step11-harbor runs on a laptop with Docker, after step 11's results are fetched.
# ./run.sh tier1-extras works out step 7's prompt lengths and step 11's split by template on a
# laptop, from the committed results.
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
    "step6|1|two NVIDIA GPUs with 24 GB or more (sized for 2 x L4), Linux|Train"
    "step7|1|two NVIDIA GPUs, after step 6|Profile the loop"
    "step8|1|two NVIDIA GPUs, after step 6|Compare synchronous and asynchronous"
    "step9|1|two NVIDIA GPUs, after step 8|Watch the mismatch"
    "step10|1|the GPU machine (no GPU work), after step 6|Predict the ending"
    "step11|1|two NVIDIA GPUs, after step 9; then a laptop with Docker (step11-harbor)|Score it in Harbor"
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

# Tier 1 steps run in their own environment (tier1/: the CUDA builds of torch and vLLM), on Linux
# with NVIDIA GPUs. With --smoke, a step runs on a tiny random model in the lab's main environment
# instead, so it works on a laptop CPU.
run_tier1() {
    local arg
    for arg in "${@:2}"; do
        if [ "$arg" = "--smoke" ]; then
            run_step "$@"
            return
        fi
    done
    run_in_tier1 "$@"
}

# Run a Tier 1 step in the tier1 environment even with --smoke (tier1-smoke on the GPU machine).
run_in_tier1() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

TIER1=(step6 step7 step8 step9 step10 step11)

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
    step6 | step7 | step8 | step9 | step10 | step11) run_tier1 "$1" "${@:2}" ;;
    step11-harbor) UV_RUN_GROUP=bench run_step_group step11_harbor "${@:2}" ;;
    # Two Tier 1 numbers worked out on a laptop from committed results (no GPU)
    tier1-extras) run_step tier1_extras "${@:2}" ;;
    tier1)
        for step in "${TIER1[@]}"; do
            run_tier1 "$step" "${@:2}"
        done
        ;;
    tier1-smoke)
        for step in "${TIER1[@]}"; do
            run_in_tier1 "$step" --smoke
        done
        ;;
    *) not_written "$1" ;;
esac
