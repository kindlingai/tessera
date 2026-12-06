#!/bin/sh
# Checks the crate that `tessera-publish --lint` writes, with the cargo
# features in $1. That crate holds every crate as a private module, so a
# `pub` item that only another crate uses shows as unused. These unused
# item warnings are advisory: the script prints them and adds them to
# the job summary. It fails on errors and on all other warnings.
set -eu
cd "$(git rev-parse --show-toplevel)"
advisory='["dead_code","unused_imports","unused_macros","unused_macro_rules"]'
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

set -- --manifest-path target/publish-lint/Cargo.toml --workspace --tests ${1:+--features "$1"}
status=0
cargo check "$@" --message-format=json >"$tmp/json" || status=$?

# Prints the rendered messages, without the copies from the test build,
# that are advisory ($want true) or not ($want false).
pick() {
    jq -rs --argjson adv "$advisory" --argjson want "$1" '
        [.[] | select(.reason == "compiler-message") | .message]
        | unique_by(.rendered) | .[]
        | select((.level == "warning" and ((.code.code // "") | IN($adv[]))) == $want)
        | .rendered' "$tmp/json"
}
pick true >"$tmp/advisory"
pick false >"$tmp/blocking"

n=$(grep -c '^warning' "$tmp/advisory" || true)
if [ "$n" -gt 0 ]; then
    echo "::group::merged-lint: $n unused items (advisory)"
    cat "$tmp/advisory"
    echo "::endgroup::"
    echo "::warning title=merged-lint::$n unused items in the merged crate (advisory). The job summary lists them."
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            printf '### merged-lint: %s unused items (advisory)\n\n' "$n"
            printf 'Paths are in `target/publish-lint/src/merged/<crate>/`.\n\n'
            printf '<details><summary>Warnings</summary>\n\n```text\n'
            cat "$tmp/advisory"
            printf '```\n\n</details>\n'
        } >>"$GITHUB_STEP_SUMMARY"
    fi
fi
cat "$tmp/blocking" >&2
[ "$status" = 0 ] || exit "$status"
if [ -s "$tmp/blocking" ]; then
    echo "merged-lint: warnings other than unused items fail the check" >&2
    exit 1
fi
