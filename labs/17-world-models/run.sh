#!/usr/bin/env bash
# Lab 17 · World models
#
#   ./run.sh              list the steps
#   ./run.sh step1        run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test         run this lab's CPU tests
#   ./run.sh mg-download  download Matrix-Game 3.0's code and model (about 44 GB) for steps 5 to 7
#   ./run.sh mg-all       steps 5, 6 and 7 one after the other (one command for a rented machine)
set -euo pipefail
cd "$(dirname "$0")"
LAB="17-world-models"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop (MPS or a GPU helps)|Build a tiny latent world model"
    "step2|0|laptop (MPS or a GPU helps)|Train a policy in imagination"
    "step3|0|laptop and an API key (paid, ask first)|Simulate a tool with an LLM"
    "step4|0|laptop and an API key (paid, ask first)|Measure fidelity"
    "step5|1|one NVIDIA GPU with 40 GB or more (A100 or H100), Linux|Run an open interactive world model"
    "step6|1|one NVIDIA GPU with 40 GB or more (A100 or H100), Linux, after step 5|Stress its memory"
    "step7|1|one NVIDIA GPU with 40 GB or more (A100 or H100), Linux, after step 5|Check its controls"
    "step8|1|one NVIDIA GPU (an L4 is enough), Linux; --smoke also runs on a CPU|Watch Dreamer imagine"
    "step9|2|one 8-GPU node|Train a playable model"
    "step10|2|one 8-GPU node|Plan in latent space"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 runs in two environments of its own, because their packages clash with Tier 0's
# and with each other: tier1-matrixgame/ (steps 5 to 7: PyTorch 2.10 built for CUDA 13.0,
# FlashAttention 2, Linux on x86-64 only) and tier1-dreamer/ (step 8: JAX 0.4.33 with
# numpy below 2, as DreamerV3 asks; it also installs on a Mac, for the CPU smoke run).
# Matrix-Game's VAE decode needs large blocks of GPU memory next to a resident video model;
# expandable segments let PyTorch's allocator reuse freed memory instead of fragmenting it.
run_tier1() {
    local env=$1 step=$2 pkg
    pkg=$(code_package)
    echo "== $LAB $step ($pkg, $env environment)"
    PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
        uv run --project "$env" python -m "$pkg.$step" "${@:3}"
}

case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4 | ae_check) run_step "$1" "${@:2}" ;;
    mg-download)
        uv run --project tier1-matrixgame python -c \
            "from solution import mg; print(mg.fetch_code()); print(mg.fetch_weights())"
        ;;
    step5 | step6 | step7) run_tier1 tier1-matrixgame "$1" "${@:2}" ;;
    mg-all) for step in step5 step6 step7; do run_tier1 tier1-matrixgame "$step"; done ;;
    step8) run_tier1 tier1-dreamer "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
