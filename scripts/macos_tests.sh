#!/usr/bin/env bash
# Run one Python version per Actions step in a fresh virtual environment.
set -euo pipefail

version="${1:?Python version required}"
token="${HF_DOWNLOAD_TOKEN:-}"
unset HF_DOWNLOAD_TOKEN
workdir=$(mktemp -d "$RUNNER_TEMP/macos-tests.XXXXXXXX")
trap 'rm -rf "$workdir"' EXIT
export UV_PROJECT_ENVIRONMENT="$workdir/.venv"
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
export PATH="$VIRTUAL_ENV/bin:$PATH"

case "$SUITE" in
    unit|daily) folders="" ;;
    misc) folders=dataset,enrichment,sampling,splitting,train ;;
    node_classification|hyperlink_prediction) folders="$SUITE" ;;
    *) echo "Unknown suite: $SUITE" >&2; exit 1 ;;
esac

# Called by run_phase so a failed build is reported before moving on.
# shellcheck disable=SC2329
build() {
    uv venv --python "$version" "$VIRTUAL_ENV" || return 1
    if [[ -z "$folders" ]]; then
        make build
    else
        uv pip install "torch>=2.12.0,<2.13.0" --index-url https://download.pytorch.org/whl/cpu &&
            uv pip install pyg-lib --find-links https://data.pyg.org/whl/torch-2.12.0+cpu.html &&
            uv pip install hypertorch
    fi
}

# Weekly examples must import the published package and use only the tagged files.
if [[ -n "$folders" ]]; then
    cd "$workdir"
fi

status=0
run_phase() {
    local phase="$1"
    shift
    echo "::group::Python $version — $phase"
    if "$@" 2>&1 | tee "$workdir/output.log"; then
        result="✅ Passed"
    else
        result="❌ Failed"
        status=1
        {
            echo "**Python $version — $phase**"
            echo
            # Limit the summary to test and example identifiers. Full details stay in the log.
            awk '
                /^(FAILED|ERROR) / {
                    sub(/^[^ ]+ /, "")
                    sub(/ - .*/, "")
                    print "    " $0
                }
                /^=== Failed .* with exit code / { print "    " $3 }
            ' "$workdir/output.log" | sed -n '1,20p'
            echo
        } >> "$RUNNER_TEMP/macos-failures.md"
    fi
    echo "::endgroup::"
    echo "Python $version — $phase: $result"
}

unit="—"
integration="—"
examples="—"
run_phase Build build
build_result="$result"
if [[ "$status" == 0 ]]; then
    if [[ -n "$folders" ]]; then
        run_phase Examples bash "$GITHUB_WORKSPACE/scripts/weekly_run.sh" "$TAG_TO_CHECK" "$folders"
        examples="$result"
    else
        export PYTEST_ADDOPTS="--color=no"
        run_phase Unit make test
        unit="$result"
        if [[ "$SUITE" == daily ]]; then
            HF_DOWNLOAD_TOKEN="$token" run_phase Integration make i-test
            integration="$result"
        fi
    fi
fi

printf '| %s | %s | %s | %s | %s | %dm %02ds |\n' \
    "$version" "$build_result" "$unit" "$integration" "$examples" \
    "$((SECONDS / 60))" "$((SECONDS % 60))" >> "$RUNNER_TEMP/macos-results.md"
exit "$status"
