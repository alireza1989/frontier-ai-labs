#!/usr/bin/env bash
# Lab 07 · Post-training: from text predictor to assistant
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 4 to 7) runs on a Linux machine with an NVIDIA GPU, in its own environment:
#   ./run.sh tier1-smoke   steps 4 to 7 with tiny random models, on the GPU with vLLM, in minutes,
#                          to check the environment before the long run
#   ./run.sh tier1         steps 4, 5, 6 and 7, then step 5 again for the full table
# ./run.sh step4 --smoke (or step5, step6, step7) runs one step with tiny random models on a
# laptop CPU, in this lab's main environment.
set -euo pipefail
cd "$(dirname "$0")"
LAB="07-posttraining"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|Mac with Apple silicon (mlx-lm) and network|SFT with LoRA"
    "step2|0|Mac with Apple silicon (MPS) or CPU, and network|GRPO by hand"
    "step3|0|Mac with Apple silicon (MPS) or CPU, and network|DPO by hand"
    "step4|1|one NVIDIA GPU with 80 GB (A100 or H100), Linux|The pipeline"
    "step5|1|one NVIDIA GPU with 80 GB, after step 4|One scoreboard"
    "step6|1|one NVIDIA GPU with 80 GB, after step 4|On-policy distillation"
    "step7|1|one NVIDIA GPU with 80 GB, after step 4|LoRA vs full fine-tuning"
    "step8|2|Tinker account or one 8×H100 node|Reproduce a cookbook recipe"
    "step9|2|Tinker account or one 8×H100 node|Self-distillation"
    "step10|2|Tinker account or one 8×H100 node|Forgetting"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA builds of torch and vLLM, TRL,
# lm-eval), on Linux with an NVIDIA GPU. With --smoke, a step runs on tiny random models in the
# lab's main environment instead, so it works on a laptop.
# vLLM starts its engine in a subprocess; if the parent has already used CUDA (training, or a
# check before the scoring), a forked child cannot use it, so vLLM must spawn instead.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

run_tier1() {
    local pkg arg
    for arg in "${@:2}"; do
        if [ "$arg" = "--smoke" ]; then
            run_step "$@"
            return
        fi
    done
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

# Run a Tier 1 step in the tier1 environment even with --smoke (tier1-smoke on the GPU machine).
run_in_tier1() {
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
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    step4 | step5 | step6 | step7) run_tier1 "$1" "${@:2}" ;;
    tier1-smoke)
        for step in step4 step5 step6 step7 step5; do
            run_in_tier1 "$step" --smoke
        done
        ;;
    tier1)
        for step in step4 step5 step6 step7 step5; do
            run_tier1 "$step"
        done
        ;;
    *) not_written "$1" ;;
esac
