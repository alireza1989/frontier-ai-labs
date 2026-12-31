#!/usr/bin/env bash
# Lab 10 · The agent loop
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#   ./run.sh setup    Tier 1, once on the GPU machine: Docker, the vLLM environment, the weights
#   ./run.sh tier1    Tier 1's steps 6 to 9 in order (add --smoke to try them on a laptop)
set -euo pipefail
cd "$(dirname "$0")"
LAB="10-loops"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop with Docker and an API key|Write the loop"
    "step2|0|laptop with Docker and an API key|Get a baseline"
    "step3|0|laptop with Docker and an API key|Add the ingredients one at a time"
    "step4|0|laptop with Docker and an API key|Build the ablation table"
    "step5|0|laptop and an API key (web search)|Turn it into a research agent"
    "step6|1|one H100 80 GB (Linux, Docker), after ./run.sh setup|Run on your own model"
    "step7|1|one H100 80 GB (Linux, Docker), after ./run.sh setup|Run overnight"
    "step8|1|any machine, after step 7|Keep a failure log"
    "step9|1|one H100 80 GB (Linux), after ./run.sh setup|Run a ratchet loop"
    "step10|2|not stated|Scale out"
    "step11|2|not stated|Close the loop with training"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps 6, 7 and 9 serve a model with vLLM from their own environment (tier1/: the CUDA
# builds of torch and vLLM), on Linux with an NVIDIA GPU. The steps themselves run in the lab's
# main environment, which has Harbor. With --smoke they run on any machine, with a scripted
# server instead of vLLM.
run_tier1() {
    if [[ " $* " != *" --smoke "* ]]; then
        if [ "$(uname -s)" != Linux ]; then
            echo "$1 needs Linux and an NVIDIA GPU. Try ./run.sh $1 --smoke on this machine." >&2
            exit 3
        fi
        uv sync --project tier1 -q
    fi
    run_step "$@"
}

run_tier1_all() {
    local s
    for s in step6 step7 step8 step9; do
        if [ "$s" = step8 ]; then run_step "$s" "$@"; else run_tier1 "$s" "$@"; fi
    done
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help)
        list_steps
        echo "Tier 1: ./run.sh setup once on the GPU machine, then ./run.sh tier1 (steps 6 to 9)."
        ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5) run_step "$1" "${@:2}" ;;
    setup) bash tier1/setup_vm.sh ;;
    step6 | step7 | step9) run_tier1 "$1" "${@:2}" ;;
    step8) run_step "$1" "${@:2}" ;;
    tier1) run_tier1_all "${@:2}" ;;
    *) not_written "$1" ;;
esac
