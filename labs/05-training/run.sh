#!/usr/bin/env bash
# Lab 05 · Splitting one model across many GPUs
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
#
# Tier 1 (steps 4 to 7) runs on Linux on one node with 2 to 4 NVIDIA GPUs, in its own
# environment (tier1/). Steps 4 to 6 start their training runs with torchrun on every GPU.
#   ./run.sh data         download TinyStories and tokenize it (steps 4 to 6 read it)
#   ./run.sh tier1-smoke  data and steps 4 to 7 with a tiny model and a few steps, on the real
#                         GPUs, in a few minutes; writes to outputs/, not results/
#   ./run.sh tier1        data and steps 4 to 7 at full size. A run that finished is skipped,
#                         so after a spot machine was taken back the same command carries on.
# Step 7 only reads the result files of steps 4 to 6, so it runs on any CPU.
set -euo pipefail
cd "$(dirname "$0")"
LAB="05-training"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Memory calculator"
    "step2|0|laptop CPU and network|Read the parallelism code"
    "step3|0|Mac with Apple silicon (MPS) or CPU, and network|Muon vs AdamW"
    "step4|1|one Linux node with 2 to 4 NVIDIA GPUs (written for 2 H100s), after ./run.sh data|FSDP2 vs DDP"
    "step5|1|2 to 4 NVIDIA GPUs with FP8 (ran on H100s; an L4 has FP8 too, untested), after ./run.sh data|Float8"
    "step6|1|one Linux node with 2 to 4 NVIDIA GPUs, after ./run.sh data|Profile one step"
    "step7|1|any CPU, after steps 4 to 6|Report MFU"
    "step8|2|one 8×H100 node|Layout sweep"
    "step9|2|one 8×H100 node|Long context"
    "step10|2|one 8×H100 node|MoE"
    "step11|2|one 8×H100 node|Failure drill"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Compiled kernels are cached in outputs/, so a rerun on the same machine skips most of the
# compilation, and compiler messages name paths inside the repo rather than /tmp/<user>.
export TORCHINDUCTOR_CACHE_DIR="$PWD/outputs/inductor-cache"
export TRITON_CACHE_DIR="$PWD/outputs/triton-cache"

# Steps 4 to 6 and the data step run in the tier1 environment (the CUDA build of torch,
# torchao, tokenizers).
run_tier1() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg, tier1 environment)"
    uv run --project tier1 python -m "$pkg.$1" "${@:2}"
}

# Steps 4 to 7 append what they print to <step>.log next to their result files (results/, or
# outputs/ for FLAB_SMALL=1 and starter runs), so the log of the run behind each number can be
# committed with it. The rented machine's home folder and the repo's path are replaced by
# <home> and <repo> on the way, so the logs name neither.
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

scrub() {
    local repo line
    repo=$(cd ../.. && pwd)
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line//"$repo"/<repo>}
        line=${line//"$HOME"/<home>}
        printf '%s\n' "$line"
    done
}

logged() {
    local step=$1 dir
    shift
    dir=$(log_dir)
    mkdir -p "$dir"
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) ./run.sh $step" >> "$dir/$step.log"
    "$@" 2>&1 | scrub | tee -a "$dir/$step.log"
}

tier1_all() {
    run_tier1 tokens
    for step in step4 step5 step6; do
        logged "$step" run_tier1 "$step"
    done
    # Step 7 needs no GPU; on the GPU machine it runs in the tier1 environment, which is
    # already installed there.
    logged step7 run_tier1 step7
}

case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    data) run_tier1 tokens "${@:2}" ;;
    step4 | step5 | step6) logged "$1" run_tier1 "$1" "${@:2}" ;;
    step7) logged "$1" run_step "$1" "${@:2}" ;;
    tier1-smoke)
        export FLAB_SMALL=1
        tier1_all
        ;;
    tier1) tier1_all ;;
    *) not_written "$1" ;;
esac
