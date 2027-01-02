#!/usr/bin/env bash
# Lab 08 · Thinking loops without training
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 7 to 12) runs on a Linux machine with an NVIDIA GPU, in its own environment
# (tier1/; step 12 also uses tier1-bench/ for Harbor):
#   ./run.sh tier1-smoke    steps 7 to 12 with tiny random models, on the GPU with vLLM, in
#                           minutes, to check the environment before the long run
#   ./run.sh tier1          steps 7, 8, 9, 10, 11, 8 again (to add the later runs) and 12
# ./run.sh step7 --smoke (or step8 ... step12) runs one step with tiny random models on a laptop
# CPU, in this lab's main environment.
# Tier 2 (steps 13 to 15) runs on the same kind of machine, in the same environment:
#   ./run.sh tier2-smoke    steps 13 to 15 with tiny random models, on the GPU with vLLM
#   ./run.sh tier2          steps 13, 14 and 15
#   ./run.sh step13 --mlx   (on a Mac, after copying step 13's adapters back) scores step 13's
#                           models with Tier 0's MLX code, for Tier 0's chart
#   ./run.sh tier2-compare  paired comparisons with intervals from Tier 2's result files (laptop)
#   ./run.sh trace-lengths  measures the brief's trace datasets on a laptop (step 11's choice)
#   ./run.sh think-token    checks the base model's </think> row on a laptop (why only 2 of
#                           44,800 GRPO replies passed the format check)
set -euo pipefail
cd "$(dirname "$0")"
LAB="08-thinking"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with 16 GB+ (MLX)|Set up"
    "step2|0|laptop CPU|Build the verifier first"
    "step3|0|Mac with 16 GB+ (MLX)|Implement five loops"
    "step4|0|Mac with 16 GB+ (MLX)|Try budget forcing"
    "step5|0|laptop CPU|Plot the curve"
    "step6|0|laptop and an API key (a few dollars)|Run a recursive loop"
    "step7|1|one NVIDIA GPU with 40 GB (A100 40 GB), Linux|Reproduce R1-Zero in miniature"
    "step8|1|any machine, after step 7|Watch three curves"
    "step9|1|one NVIDIA GPU with 40 GB, after step 7|Apply the fixes"
    "step10|1|one NVIDIA GPU with 40 GB, after step 7|Test the sharpening claim"
    "step11|1|one NVIDIA GPU with 40 GB, after step 7|Distill instead"
    "step12|1|the GPU machine with Docker, after step 11|Score it in Harbor"
    "step13|2|one NVIDIA GPU with 40 GB (A100 40 GB), Linux; then a Mac for --mlx|Shorten thinking"
    "step14|2|one NVIDIA GPU with 40 GB, Linux|Think in parallel"
    "step15|2|one NVIDIA GPU with 40 GB, after step 14|Guide a search"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA builds of torch and vLLM, TRL), on
# Linux with an NVIDIA GPU. With --smoke, a step runs on tiny random models in the lab's main
# environment instead, so it works on a laptop.
# vLLM starts its engine in a subprocess; if the parent has already used CUDA (training, or a
# check before the scoring), a forked child cannot use it, so vLLM must spawn instead.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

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

TIER1_ORDER=(step7 step8 step9 step10 step11 step8 step12)
TIER2_ORDER=(step13 step14 step15)

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step6) run_step "$1" "${@:2}" ;;
    step7 | step8 | step9 | step10 | step11 | step12) run_tier1 "$1" "${@:2}" ;;
    step13)
        # --mlx scores the copied-back models with Tier 0's MLX code, on a Mac
        for arg in "${@:2}"; do
            if [ "$arg" = "--mlx" ]; then
                run_step "$@"
                exit
            fi
        done
        run_tier1 "$1" "${@:2}"
        ;;
    step14 | step15) run_tier1 "$1" "${@:2}" ;;
    tier1-smoke)
        for step in "${TIER1_ORDER[@]}"; do
            run_in_tier1 "$step" --smoke
        done
        ;;
    tier1)
        for step in "${TIER1_ORDER[@]}"; do
            run_in_tier1 "$step"
        done
        ;;
    tier2-smoke)
        for step in "${TIER2_ORDER[@]}"; do
            run_in_tier1 "$step" --smoke
        done
        ;;
    tier2)
        for step in "${TIER2_ORDER[@]}"; do
            run_in_tier1 "$step"
        done
        ;;
    tier2-compare)
        pkg=$(code_package)
        echo "== $LAB tier 2 paired comparisons ($pkg)"
        uv run python -m "$pkg.tier2_compare"
        ;;
    trace-lengths)
        pkg=$(code_package)
        echo "== $LAB trace lengths ($pkg)"
        uv run python -m "$pkg.traces" --measure
        ;;
    think-token)
        pkg=$(code_package)
        echo "== $LAB the </think> token's embedding ($pkg)"
        uv run python -m "$pkg.think_token"
        ;;
    *) not_written "$1" ;;
esac
