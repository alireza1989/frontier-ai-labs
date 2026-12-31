#!/usr/bin/env bash
# Lab 18 · Robots: vision-language-action models
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh step5 --small   run a Tier 1 step at a tiny size (FLAB_SMALL=1), as a check
#   ./run.sh tier1    run step 5, then step 6 (--small makes both tiny)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="18-robots"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Install LeRobot"
    "step2|0|Apple silicon Mac (MPS) or a GPU|Train ACT and Diffusion Policy"
    "step3|0|Apple silicon Mac (MPS) or a GPU|Vary the chunk size"
    "step4|0|Apple silicon Mac (MPS) or a GPU|Add latency"
    "step5|1|one NVIDIA GPU on Linux (planned for an L4, 24 GB; not run yet)|Fine-tune an open VLA"
    "step6|1|the same GPU machine, after step 5|Compare"
    "step7|1|an SO-101 arm (optional, about \$250)|Optional hardware"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# Tier 1 steps run in their own environment (tier1/: lerobot with SmolVLA and the CUDA build of
# torch), on Linux with an NVIDIA GPU. The lab's main environment keeps the CPU build of torch.
# `--small` as the first argument sets FLAB_SMALL=1 before Python starts, so a rented machine can
# try a step at a tiny size through gpu/gcp.sh, which passes arguments but not variables.
run_tier1() {
    local pkg step=$1
    shift
    if [ "${1:-}" = "--small" ]; then
        export FLAB_SMALL=1
        shift
    fi
    pkg=$(code_package)
    echo "== $LAB $step ($pkg, tier1 environment${FLAB_SMALL:+, small})"
    uv run --project tier1 python -m "$pkg.$step" "$@"
}

# A written step gets its own line above the last one, for example:
#   step1 | step2) run_step "$1" "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    step1 | step2 | step3 | step4) run_step "$1" "${@:2}" ;;
    step5 | step6) run_tier1 "$1" "${@:2}" ;;
    # step5's options go to step 5 only; --small (exported as FLAB_SMALL) applies to both.
    tier1) run_tier1 step5 "${@:2}" && run_tier1 step6 ;;
    *) not_written "$1" ;;
esac
