# shellcheck shell=bash
# Shared helpers for each lab's run.sh. A run.sh sources this file; don't run it directly.
#
# Before sourcing, a run.sh sets:
#   LAB    the lab folder name, such as 02-attention
#   STEPS  an array with one "name|tier|hardware|title" line per step
#
# Exit codes: 0 success, 2 unknown command, 3 the step is not written yet.
# Works with the bash 3.2 that ships with macOS.
#
# Written steps and tests run the code in solution/. To run your own code in starter/
# instead, set FLAB_CODE=starter, for example: FLAB_CODE=starter ./run.sh step1

list_steps() {
    local line name tier hardware title
    echo "Lab $LAB. Run one step with ./run.sh <step>."
    echo
    for line in "${STEPS[@]}"; do
        IFS='|' read -r name tier hardware title <<< "$line"
        printf "  %-7s Tier %s  %s\n          needs: %s\n" "$name" "$tier" "$title" "$hardware"
    done
    echo
    echo "Other commands: ./run.sh test (this lab's CPU tests), ./run.sh list (this list)."
    echo "Steps and tests run solution/. FLAB_CODE=starter ./run.sh <step> runs starter/."
}

# solution or starter, from FLAB_CODE (default: solution).
code_package() {
    local pkg="${FLAB_CODE:-solution}"
    case "$pkg" in
        solution | starter) echo "$pkg" ;;
        *)
            echo "FLAB_CODE must be 'solution' or 'starter', not '$pkg'." >&2
            exit 2
            ;;
    esac
}

# Run a written step: python -m <package>.<step>. Extra arguments go to the step.
run_step() {
    local pkg
    pkg=$(code_package)
    echo "== $LAB $1 ($pkg)"
    uv run python -m "$pkg.$1" "${@:2}"
}

# Print the STEPS line whose name is $1. Fails if there is none.
find_step() {
    local line
    for line in "${STEPS[@]}"; do
        if [ "${line%%|*}" = "$1" ]; then
            echo "$line"
            return 0
        fi
    done
    return 1
}

# Called for every step that has no code yet.
not_written() {
    local line name tier hardware title
    if ! line=$(find_step "$1"); then
        echo "Unknown command '$1'. Run ./run.sh to list the steps." >&2
        exit 2
    fi
    IFS='|' read -r name tier hardware title <<< "$line"
    echo "$name ($title) is not written yet. Status: not run yet." >&2
    echo "It will need: $hardware. README.md says what it does and how it is checked." >&2
    exit 3
}

# Run the tests marked cpu, the ones CI runs, against FLAB_CODE's package.
# Extra arguments go to pytest.
run_tests() {
    if ! compgen -G "tests/test_*.py" > /dev/null; then
        echo "No tests in $LAB yet."
        return 0
    fi
    local pkg
    pkg=$(code_package)
    FLAB_CODE="$pkg" uv run pytest -m cpu "$@"
}
