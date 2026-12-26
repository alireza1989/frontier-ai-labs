#!/usr/bin/env bash
# Lab 01 · How a GPU spends its time
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="01-gpu"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|any CPU (numba CUDA simulator) or a free Colab GPU|GPU Puzzles"
    "step2|0|Linux CPU (Triton interpreter mode); not macOS|Triton Puzzles in interpreter mode"
    "step3|0|Mac with Apple silicon|Fused Metal kernel with MLX"
    "step4|0|Mac with Apple silicon|Achieved bandwidth"
    "step5|1|one H100|Roofline sheet"
    "step6|1|one H100|Measure"
    "step7|1|one H100|Fuse"
    "step8|1|one H100|Attention curve"
    "step9|1|one H100|Stretch: FlashAttention-2 in Triton"
    "step10|2|one B200|FlashAttention 4 against cuDNN and Triton"
    "step11|2|one B200|CuTe DSL GEMM tile shapes"
    "step12|2|one B200 and a coding agent (API credit)|Kernel-agent audit"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
