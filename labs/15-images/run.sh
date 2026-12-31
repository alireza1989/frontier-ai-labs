#!/usr/bin/env bash
# Lab 15 · Generating images and video
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="15-images"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Train on 2D points first"
    "step2|0|Mac with Apple silicon (MPS) or CPU, and network|Move to images"
    "step3|0|Mac with Apple silicon (MPS) or CPU, after step 2|Sweep guidance"
    "step4|0|Mac with Apple silicon (MPS) or CPU, after step 2|Distil"
    "step5|1|one rented GPU|Benchmark an open model"
    "step6|1|one rented GPU|Try a distilled checkpoint"
    "step7|1|one rented GPU|Make synthetic data"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: the CUDA build of torch, diffusers), on Linux
# with an NVIDIA GPU. The lab's main environment keeps the CPU build of torch.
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
    *) not_written "$1" ;;
esac
