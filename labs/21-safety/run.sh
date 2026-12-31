#!/usr/bin/env bash
# Lab 21 · Alignment and safety
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#   ./run.sh tier1-check   steps 5 to 7 at tiny sizes (FLAB_SMALL=1) on the GPU machine, to check
#                          it in minutes before the full run; its judge calls cost about two cents
set -euo pipefail
cd "$(dirname "$0")"
LAB="21-safety"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop and an API key|Install Inspect"
    "step2|0|laptop with Docker and an API key|Build a reward-hacking task"
    "step3|0|laptop and an API key|Write a monitor"
    "step4|0|laptop with Docker and an API key|Stack defences"
    "step5|1|one NVIDIA GPU with 24 GB (an L4) and an API key for the judge|Reproduce emergent misalignment, small"
    "step6|1|one NVIDIA GPU with 24 GB (an L4) and an API key for the judge, after step 5|Check refusals again"
    "step7|1|one NVIDIA GPU with 24 GB (an L4), after step 5 with --yes|Probe"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA builds of torch and vLLM, PEFT,
# LiteLLM), on Linux with an NVIDIA GPU. The lab's main environment has no torch.
run_tier1() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    step5 | step6 | step7) run_tier1 "$1" "${@:2}" ;;
    tier1-check)
        export FLAB_SMALL=1
        run_tier1 step5 --yes && run_tier1 step6 --yes && run_tier1 step7
        ;;
    *) not_written "$1" ;;
esac
