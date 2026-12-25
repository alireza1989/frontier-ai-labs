#!/usr/bin/env bash
# Lab 02 · Attention and the KV cache
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="02-attention"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU, network, and a Hugging Face login for Llama-3.1-8B|KV calculator"
    "step2|0|laptop CPU|Capacity"
    "step3|0|laptop CPU|Build the variants"
    "step4|1|one H100 (80 GB)|Serve two architectures"
    "step5|1|one H100 (80 GB)|Check the calculator"
    "step6|1|one H100 (80 GB)|Measure effective context"
    "step7|1|nothing new; it uses the results of steps 4 to 6|Write up"
    "tier2|2|one H100 for 12 to 20 hours|Full attention against a Gated DeltaNet hybrid, trained from scratch"
)

# shellcheck source-path=SCRIPTDIR
source ../../scripts/lab.sh

# A written step gets its own line above the last one, for example:
#   step1) uv run python solution/step1.py "${@:2}" ;;
case "${1:-list}" in
    list | -h | --help) list_steps ;;
    test) run_tests "${@:2}" ;;
    *) not_written "$1" ;;
esac
