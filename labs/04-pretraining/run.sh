#!/usr/bin/env bash
# Lab 04 · Pretraining: data and scaling laws
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh label    LLM labelling for step 3 (paid; pass --model, or --dry-run for the cost)
#   ./run.sh plan     Tier 1's sizes, tokens and estimated GPU-hours (laptop, trains nothing)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="04-pretraining"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU, about 3 GB download, 9 GB of disk for all steps|Get raw text"
    "step2|0|laptop CPU, about 35 minutes|Build a pipeline with datatrove"
    "step3|0|laptop CPU (the LLM labelling, ./run.sh label, needs an API key)|Train a quality classifier"
    "step4|0|Mac with Apple silicon (MLX), about 80 minutes|Train two twins"
    "step5|0|laptop CPU|Check for leaks"
    "plan|1|laptop CPU, a second (prints estimates, trains nothing)|Tier 1's sizes, tokens and GPU-hours"
    "step6|1|one NVIDIA GPU (an A100 40GB: about 2 h of training plus the data step, an estimate)|Fit a scaling law"
    "step7|1|one NVIDIA GPU, after step 6 (an A100 40GB: about 3.5 h, an estimate)|Test the prediction"
    "step8|1|one NVIDIA GPU, after step 6 (an A100 40GB: about 1 h, mostly vLLM, an estimate)|Try rewriting"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA build of torch, and vLLM for step
# 8's rewriting), on Linux with an NVIDIA GPU. With FLAB_SMALL=1 they run at a tiny size in the
# lab's main environment instead (CPU torch), only to check that the code works.
# vLLM starts its engine in a subprocess; if the parent has already used CUDA, a forked child
# cannot use it, so vLLM must spawn instead.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

run_tier1() {
    local pkg group=()
    pkg=$(code_package)
    if [ "${FLAB_SMALL:-}" = 1 ]; then
        run_step "$@"
        return
    fi
    if [ -n "${GROUP:-}" ]; then group=(--group "$GROUP"); fi
    echo "== $LAB $1 ($pkg, tier1 environment ${GROUP:-})"
    uv run --project tier1 ${group[@]+"${group[@]}"} python -m "$pkg.$1" "${@:2}"
}

# Step 8 rewrites with vLLM in one process, then trains in another, so the GPU is free again.
run_step8() {
    if [ "${FLAB_SMALL:-}" = 1 ]; then
        run_step step8 "$@"
        return
    fi
    GROUP=rewrite run_tier1 step8 --phase rewrite "$@"
    run_tier1 step8 --phase train "$@"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | label | step4 | step5 | plan) run_step "$1" "${@:2}" ;;
    step6 | step7) run_tier1 "$1" "${@:2}" ;;
    step8) run_step8 "${@:2}" ;;
    *) not_written "$1" ;;
esac
