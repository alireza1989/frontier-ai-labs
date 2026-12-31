#!/usr/bin/env bash
# Lab 01 · How a GPU spends its time
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 5 to 9). Step 5 is arithmetic and runs anywhere, in the lab's main environment.
# Steps 6 to 9 run on Linux with an NVIDIA GPU, in their own environment (tier1/):
#   ./run.sh install-nsys   install Nsight Systems for step 6 (Ubuntu 24.04, needs sudo)
#   ./run.sh tier1-test     the GPU tests (pytest -m gpu) in the tier1 environment
#   ./run.sh tier1          install-nsys, the GPU tests, then steps 5 to 9; a step whose result
#                           file exists is skipped, so after a spot machine was taken back the
#                           same command carries on
# FLAB_SMALL=1 in front of any of these is a dry run with small sizes (fits one L4), writing to
# outputs/solution-small/ instead of results/.
set -euo pipefail
cd "$(dirname "$0")"
LAB="01-gpu"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|any CPU (numba CUDA simulator) or a free Colab GPU|GPU Puzzles"
    "step2|0|Linux CPU (Triton interpreter mode); not macOS|Triton Puzzles in interpreter mode"
    "step3|0|Mac with Apple silicon|Fused Metal kernel with MLX"
    "step4|0|Mac with Apple silicon|Achieved bandwidth"
    "step5|1|any CPU (arithmetic only; predicts for an H100)|Roofline sheet"
    "step6|1|one H100 (Linux) and Nsight Systems; an L4 for a FLAB_SMALL=1 dry run|Measure"
    "step7|1|one H100 (Linux); an L4 for a FLAB_SMALL=1 dry run|Fuse"
    "step8|1|one H100 (Linux); an L4 for a FLAB_SMALL=1 dry run|Attention curve"
    "step9|1|one H100 (Linux); an L4 for a FLAB_SMALL=1 dry run|Stretch: FlashAttention-2 in Triton"
    "step10|2|one B200|FlashAttention 4 against cuDNN and Triton"
    "step11|2|one B200|CuTe DSL GEMM tile shapes"
    "step12|2|one B200 and a coding agent (API credit)|Kernel-agent audit"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Steps 6 to 9 run in the tier1 environment (the CUDA build of torch, triton, helion,
# flash-attn-4). Triton's interpreter mode, which conftest.py turns on for the CPU tests, must
# be off there.
run_tier1() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    TRITON_INTERPRET=0 uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

# Steps 5 to 9 append what they print to <step>.log next to their result files (results/, or
# outputs/ for FLAB_SMALL=1 and starter runs), so the log of the run behind each number can be
# committed with it. A rerun after a spot machine was taken back appends to the same log.
log_dir() {
    local pkg
    pkg=$(code_package)
    if [ "${FLAB_SMALL:-}" = 1 ]; then
        echo "outputs/$pkg-small"
    elif [ "$pkg" = solution ]; then
        echo results
    else
        echo "outputs/$pkg"
    fi
}

logged() {
    local step=$1 dir
    shift
    dir=$(log_dir)
    mkdir -p "$dir"
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) ./run.sh $step" >> "$dir/$step.log"
    "$@" 2>&1 | tee -a "$dir/$step.log"
}

tier1_tests() {
    local pkg
    pkg=$(code_package)
    TRITON_INTERPRET=0 FLAB_CODE="$pkg" uv run --project tier1 pytest -m gpu tests/test_tier1_gpu.py "$@"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    step5) logged step5 run_step "$1" "${@:2}" ;;
    step6 | step7 | step8 | step9) logged "$1" run_tier1 "$1" "${@:2}" ;;
    install-nsys) bash tier1/install_nsys.sh ;;
    tier1-test) logged tier1-test tier1_tests "${@:2}" ;;
    tier1)
        bash tier1/install_nsys.sh
        logged tier1-test tier1_tests
        logged step5 run_step step5
        for step in step6 step7 step8 step9; do
            logged "$step" run_tier1 "$step"
        done
        ;;
    *) not_written "$1" ;;
esac
