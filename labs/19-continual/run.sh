#!/usr/bin/env bash
# Lab 19 · Continual learning
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#   ./run.sh step6 --smoke   run a Tier 1 step with a tiny random model on the CPU
#   ./run.sh tier1    run Tier 1 in order on the GPU machine: steps 6, 7, 9, then 8
set -euo pipefail
cd "$(dirname "$0")"
LAB="19-continual"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Make knowledge the model cannot already have"
    "step2|0|laptop CPU|Build a forgetting suite"
    "step3|0|laptop CPU|Run the memory baseline"
    "step4|0|Mac with 16 GB+ (MLX)|Fine-tune on a Mac"
    "step5|0|laptop CPU|Plot the trade"
    "step6|1|one NVIDIA GPU (written for an L4, 24 GB)|Implement self-distillation"
    "step7|1|one NVIDIA GPU (written for an L4, 24 GB)|Learn skills in sequence"
    "step8|1|laptop CPU, after steps 6 and 7|Test the forgetting law"
    "step9|1|one NVIDIA GPU (written for an L4, 24 GB), after step 6|Repair damage"
    "step10|2|not stated|Sparse memory updates"
    "step11|2|not stated|An online loop"
    "step12|2|not stated|Test-time memory"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA build of torch), on Linux with an
# NVIDIA GPU. With --smoke they run in the lab's main environment on the CPU, with a tiny random
# model, so the code can be tried on a laptop. Step 8 only reads result files and runs anywhere.
run_tier1() {
    local pkg
    pkg=$(code_package)
    case " ${*:2} " in
        *" --smoke "*) run_step "$@" ;;
        *)
            echo "== $LAB $1 ($pkg, tier1 environment)"
            uv run --project tier1 python -m "$pkg.$1" "${@:2}"
            ;;
    esac
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | step5 | step8) run_step "$1" "${@:2}" ;;
    step6 | step7 | step9) run_tier1 "$1" "${@:2}" ;;
    tier1) for s in step6 step7 step9 step8; do run_tier1 "$s" "${@:2}"; done ;;
    *) not_written "$1" ;;
esac
