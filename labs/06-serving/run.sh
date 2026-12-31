#!/usr/bin/env bash
# Lab 06 · Serving: from one request to thousands
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#   ./run.sh tier1    run steps 5 to 8 one after the other (Linux with an NVIDIA GPU)
set -euo pipefail
cd "$(dirname "$0")"
LAB="06-serving"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Read nano-vllm"
    "step2|0|laptop CPU|Simulate"
    "step3|0|Mac (mlx-lm) or llama.cpp on any laptop|Local serving"
    "step4|0|laptop CPU|Cost model"
    "step5|1|one H100 (Linux; an L4 for a FLAB_SMALL=1 dry run)|Two engines, two workloads"
    "step6|1|one H100, after step 5|Ablations"
    "step7|1|one H100|Speculative decoding"
    "step8|1|one H100|Close the loop"
    "tier2|2|one 8×H100 node|Disaggregated prefill and decode with prefix-aware routing"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Steps 5 to 8 run in the lab's main environment, like the others: that is the client. Each one
# installs and starts the engines it needs from tier1/vllm/ and tier1/sglang/ (see
# solution/engines.py). Every measurement is saved as it finishes, so after a spot machine was
# taken back, running the same command again carries on where it stopped.
run_tier1() {
    local step
    for step in step5 step6 step7 step8; do
        run_step "$step" "$@"
    done
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    step5 | step6 | step7 | step8) run_step "$1" "${@:2}" ;;
    tier1) run_tier1 "${@:2}" ;;
    *) not_written "$1" ;;
esac
