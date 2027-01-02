#!/usr/bin/env bash
# Lab 02 · Attention and the KV cache
#
#   ./run.sh              list the steps
#   ./run.sh step1        run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test         run this lab's CPU tests
#   ./run.sh tier1        run steps 4, 6, 5 and 7 one after the other (Linux, one H100)
#   ./run.sh tier1-smoke  the same with FLAB_SMALL=1: short contexts and few items, in
#                         outputs/solution-small/, to check both models load before the long run
#   ./run.sh tier2        Tier 2: train and compare three small models (one NVIDIA GPU, Linux);
#                         --phase time|data|train|eval|report runs one part, --arm one model.
#                         FLAB_SMALL=1 runs it at a toy size on a laptop CPU in a few minutes
#
# Steps and tests run solution/. Put FLAB_CODE=starter in front to run starter/.
set -euo pipefail
cd "$(dirname "$0")"
LAB="02-attention"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU, network, and a Hugging Face login for Llama-3.1-8B|KV calculator"
    "step2|0|laptop CPU and network|Capacity"
    "step3|0|laptop CPU (or --device mps)|Build the variants"
    "step4|1|one H100 (80 GB), Linux|Serve two architectures"
    "step5|1|no GPU: it reads the results of steps 4 and 6 (network once)|Check the calculator"
    "step6|1|one H100 (80 GB), Linux|Measure effective context"
    "step7|1|no GPU: it reads the results of steps 4 to 6|Write up"
    "tier2|2|one NVIDIA GPU for many hours (see README; FLAB_SMALL=1 runs on a laptop CPU)|Full attention against a Gated DeltaNet hybrid, trained from scratch"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Steps 4 to 7 run in the lab's main environment, like the others: that is the client. Steps 4
# and 6 install vLLM's environment from tier1/vllm/ and start the server from it (see
# solution/serve.py). Each measurement is saved as it finishes, so after a spot machine was
# taken back, running the same command again carries on where it stopped.
# vLLM starts its engine in a child process; it must spawn it, not fork it, if the parent has
# used CUDA (lab 07 found this on its first GPU run).
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Step 5 compares the calculator with the servers of steps 4 and 6, so it runs after both.
# A step exits with 1 when one of its checks fails; the next steps still run, so an unattended
# run on a rented machine doesn't stop halfway. The last failing exit code is returned.
run_tier1() {
    local step status=0
    for step in step4 step6 step5 step7; do
        run_step "$step" "$@" || {
            status=$?
            echo "== $LAB $step exited with $status; going on with the next step"
        }
    done
    return "$status"
}

# Tier 2 runs in its own environment, tier2/: torch 2.16.0 (the CUDA build on Linux) and
# flash-linear-attention 0.6.2. On a Mac the same environment has the CPU build, which the
# small run (FLAB_SMALL=1) uses, without flash-linear-attention's kernels.
run_tier2() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB tier2 ($pkg, tier2 environment)"
    uv run --project tier2 python -m "$pkg.stretch" "$@"
}

case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3) run_step "$1" "${@:2}" ;;
    step4 | step5 | step6 | step7) run_step "$1" "${@:2}" ;;
    tier1) run_tier1 "${@:2}" ;;
    tier1-smoke) FLAB_SMALL=1 run_tier1 "${@:2}" ;;
    tier2) run_tier2 "${@:2}" ;;
    *) not_written "$1" ;;
esac
