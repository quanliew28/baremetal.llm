#!/usr/bin/env bash
# Privacy scan for the current tree (tracked files only) or all reachable
# history with --history. Never prints a matched secret value: project rules
# and external tools emit only category, path, line and a short hash.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPER="$SCRIPT_DIR/scan_rules.py"
ALLOWLIST="$SCRIPT_DIR/allowlist.txt"
HISTORY=0
ROOT=""

usage() {
    echo "usage: $0 [--history] [--allowlist FILE] [--repo-root DIR]" >&2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --history) HISTORY=1 ;;
        --allowlist)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            ALLOWLIST="$2"; shift ;;
        --repo-root)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            ROOT="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done

if [ -z "$ROOT" ]; then
    ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
        echo "scan-repo: not inside a git repository" >&2
        exit 2
    }
fi
ROOT="$(cd "$ROOT" && pwd -P)" || exit 2

TMPBASE="${TMPDIR:-/tmp}"
TMPBASE="${TMPBASE%/}"
TMP="$(mktemp -d "$TMPBASE/scan-repo.XXXXXX")" || exit 2
cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT HUP INT TERM

FINDINGS="$TMP/findings.tsv"
: > "$FINDINGS"

# Project rules always run.
if [ "$HISTORY" -eq 1 ]; then
    python3 "$HELPER" history --root "$ROOT" >> "$FINDINGS" || exit 2
else
    python3 "$HELPER" tree --root "$ROOT" >> "$FINDINGS" || exit 2
fi

# External tools run when present on PATH.
if command -v gitleaks >/dev/null 2>&1; then
    mode=git
    input="$ROOT"
    options=(--log-opts=--all)
    normalize=()
    if [ "$HISTORY" -eq 0 ]; then
        mode=dir
        input="$TMP/tree"
        options=()
        mkdir -p "$input" || exit 2
        python3 "$HELPER" export-tree --root "$ROOT" "$input" || exit 2
        normalize=(--strip-prefix "$input")
    fi
    # Findings use --exit-code 0 and are checked against our allowlist below.
    # A nonzero scanner exit is an operational failure, even with a partial report.
    gitleaks "$mode" --no-banner --redact --exit-code 0 ${options[@]+"${options[@]}"} \
        --report-format json --report-path "$TMP/gitleaks.json" \
        "$input" >/dev/null 2>"$TMP/gitleaks.err" || {
            echo "scan-repo: gitleaks execution failed" >&2
            exit 2
        }
    python3 "$HELPER" normalize-gitleaks --report "$TMP/gitleaks.json" \
        ${normalize[@]+"${normalize[@]}"} >> "$FINDINGS" || exit 2
fi

if command -v trufflehog >/dev/null 2>&1; then
    if [ "$HISTORY" -eq 1 ]; then
        trufflehog git "file://$ROOT" --json --no-verification --no-update \
            --log-level=-1 2>/dev/null \
            | python3 "$HELPER" normalize-trufflehog --stdin >> "$FINDINGS" \
            || exit 2
    else
        SNAPSHOT="$TMP/tree"
        if [ ! -d "$SNAPSHOT" ]; then
            mkdir -p "$SNAPSHOT"
            python3 "$HELPER" export-tree --root "$ROOT" "$SNAPSHOT" || exit 2
        fi
        trufflehog filesystem "$SNAPSHOT" --json --no-verification --no-update \
            --log-level=-1 2>/dev/null \
            | python3 "$HELPER" normalize-trufflehog --stdin \
                --strip-prefix "$SNAPSHOT" >> "$FINDINGS" \
            || exit 2
    fi
fi

sort -u "$FINDINGS" > "$TMP/findings.sorted.tsv" || exit 2
cat "$TMP/findings.sorted.tsv"

python3 "$HELPER" check-allowlist --allowlist "$ALLOWLIST" \
    < "$TMP/findings.sorted.tsv"
exit $?
