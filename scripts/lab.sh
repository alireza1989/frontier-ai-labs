# Shared helpers for each lab's run.sh. A run.sh sources this file; don't run it directly.
#
# Before sourcing, a run.sh sets:
#   LAB    the lab folder name, such as 02-attention
#   STEPS  an array with one "name|tier|hardware|title" line per step
#
# Exit codes: 0 success, 2 unknown command, 3 the step is not written yet.
# Works with the bash 3.2 that ships with macOS.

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

# Run the tests marked cpu, the ones CI runs. Extra arguments go to pytest.
run_tests() {
    if ! compgen -G "tests/test_*.py" > /dev/null; then
        echo "No tests in $LAB yet."
        return 0
    fi
    uv run pytest -m cpu "$@"
}
