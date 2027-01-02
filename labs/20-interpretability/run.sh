#!/usr/bin/env bash
# Lab 20 · Interpretability: looking inside
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="20-interpretability"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|a browser (Neuronpedia)|Trace three behaviours"
    "step2|0|laptop or a free Colab GPU|Test one graph causally"
    "step3|0|laptop CPU|Learn the hooks"
    "step4|0|laptop and an API key for the judge|Race a probe against a judge"
    "step5|0|laptop (MPS helps)|Steer"
    "step6|1|one NVIDIA GPU, 24 GB or more (sized for an L4), Gemma licence|Use real dictionaries"
    "step7|1|one NVIDIA GPU, 24 GB or more (sized for an L4), Gemma licence|Replicate the reality check"
    "step8|1|one NVIDIA GPU, 24 GB or more (sized for an L4), Gemma licence|Diff your own fine-tune"
    "step9|1|one NVIDIA GPU, 24 GB or more (sized for an L4)|Read an agent's mind"
    "step10|2|80 GB of NVIDIA GPU memory (ran on two A100 40GB)|Interpret experts"
    "step11|2|one NVIDIA GPU, 24 GB or more (sized for an L4)|Train your own dictionary"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 and 2 steps run in their own environment (tier1/: the CUDA build of torch, peft, sae-lens), on
# Linux with an NVIDIA GPU. The lab's main environment keeps the CPU build of torch.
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
    step2 | step3 | step4 | step5) run_step "$1" "${@:2}" ;;
    step6 | step7 | step8 | step9 | step10 | step11) run_tier1 "$1" "${@:2}" ;;
    *) not_written "$1" ;;
esac
