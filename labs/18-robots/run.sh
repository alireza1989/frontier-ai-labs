#!/usr/bin/env bash
# Lab 18 · Robots: vision-language-action models
#
#   ./run.sh          list the steps
#   ./run.sh step1    run step 1 (a step that is not written yet says so and exits 3)
#   ./run.sh test     run this lab's CPU tests
set -euo pipefail
cd "$(dirname "$0")"
LAB="18-robots"

# One line per step: name|tier|hardware it needs|title
STEPS=(
    "step1|0|laptop CPU|Install LeRobot"
    "step2|0|laptop CPU|Train ACT and Diffusion Policy"
    "step3|0|laptop CPU|Vary the chunk size"
    "step4|0|laptop CPU|Add latency"
    "step5|1|one rented GPU|Fine-tune an open VLA"
    "step6|1|one rented GPU|Compare"
    "step7|1|an SO-101 arm (optional, about \$250)|Optional hardware"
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
