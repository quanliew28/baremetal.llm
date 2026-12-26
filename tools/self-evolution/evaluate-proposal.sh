#!/bin/sh
# Judges a proposal on the development computer, in a temporary git worktree of
# HEAD: the area's tests and benchmark before, and after the engineer's patch.
# It never merges, commits or pushes. A patch's code is built and run with your
# rights: read it first. See docs/self-evolution/PROPOSALS.md.
set -eu
set -f

usage() {
    echo "usage: evaluate-proposal.sh PROPOSAL [PATCH]" >&2
    echo "  MODEL=file.gguf for areas measured with a model; REPEATS (default 5)." >&2
    exit 2
}

absolute() {
    case $1 in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}

[ $# -ge 1 ] && [ $# -le 2 ] || usage
proposal=$(absolute "$1")
patch=
[ $# -eq 2 ] && patch=$(absolute "$2")
[ -f "$proposal" ] || usage
[ -z "$patch" ] || [ -f "$patch" ] || usage
repeats=${REPEATS:-5}
model=${MODEL:-}
[ -z "$model" ] || model=$(absolute "$model")

repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d "${TMPDIR:-/tmp}/evaluate-proposal.XXXXXX")
tree=$work/tree
cleanup() {
    git -C "$repo" worktree remove --force "$tree" >/dev/null 2>&1 || true
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 2' INT TERM

git -C "$repo" worktree add --quiet --detach "$tree" HEAD
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$work/target}
export CARGO_TARGET_DIR

# build NAME: the program of the tree as it now is.
build() {
    (cd "$tree" && cargo build --quiet --release -p platform-hosted --features apps --bin bmllm)
    cp "$CARGO_TARGET_DIR/release/bmllm" "$work/$1"
}

# The program from before the patch is the one that judges.
build before
"$work/before" propose check "$proposal" >"$work/plan" || exit 2
area=$(sed -n 's/^area //p' "$work/plan")
apps=$(sed -n 's/^apps //p' "$work/plan")
sed -n 's/^test //p' "$work/plan" >"$work/tests"
if [ "$apps" = true ]; then
    model=none
elif [ -z "$model" ]; then
    echo "$area is measured with a model: set MODEL" >&2
    exit 2
fi

# tests NAME: runs each, writes "ok|FAIL command" lines.
tests() {
    : >"$work/$1.tests"
    while IFS= read -r command; do
        # shellcheck disable=SC2086 # the command is from the program's own list
        if (cd "$tree" && $command </dev/null >>"$work/$1.log" 2>&1); then
            echo "ok   $command" >>"$work/$1.tests"
        else
            echo "FAIL $command" >>"$work/$1.tests"
            tail -n 30 "$work/$1.log"
        fi
    done <"$work/tests"
    echo "tests $1:"
    cat "$work/$1.tests"
}

changed_tests=
if [ -n "$patch" ]; then
    # Looked at before anything of it is built or run.
    git -C "$tree" apply --index "$patch" || {
        echo "REFUSED: the patch does not apply to HEAD" >&2
        exit 2
    }
    if git -C "$tree" diff --cached --raw --no-renames |
        awk '$2 == "120000" || $2 == "160000" { found = 1 } END { exit !found }'; then
        echo "REFUSED: the patch adds a link or a submodule" >&2
        exit 2
    fi
    git -C "$tree" -c core.quotePath=false diff --cached --name-only --no-renames >"$work/touched"
    "$work/before" propose touched <"$work/touched" || {
        echo "REFUSED: the patch touches the trusted system" >&2
        exit 2
    }
    # The temporary tree only: back to HEAD for the runs before.
    git -C "$tree" reset --quiet --hard
fi

tests before

if [ -n "$patch" ]; then
    git -C "$tree" apply --index "$patch"
    changed_tests=$(git -C "$tree" diff --cached --name-only --no-renames --diff-filter=MD -- '*/tests/*')
    build after
    tests after
    "$work/before" propose measure "$area" "$model" --repeats "$repeats" \
        --out "$work/before.report" --with "$work/after" "$work/after.report"
else
    "$work/before" propose measure "$area" "$model" --repeats "$repeats" --out "$work/before.report"
fi

echo
echo "report before:"
cat "$work/before.report"
if [ -z "$patch" ]; then
    if grep -q '^FAIL' "$work/before.tests"; then
        echo "VERDICT: a listed test fails without any patch"
        exit 1
    fi
    echo "VERDICT: no patch given; this is the baseline only"
    exit 0
fi
echo "report after:"
cat "$work/after.report"
echo
"$work/before" propose compare "$work/before.report" "$work/after.report" >"$work/compare"
cat "$work/compare"
outcome=$(sed -n 's/^outcome: //p' "$work/compare")

if grep -q '^FAIL' "$work/after.tests"; then
    echo "VERDICT: REJECTED - a listed test fails with the patch"
elif [ "$outcome" = worse ]; then
    echo "VERDICT: REJECTED - a figure is worse"
elif [ -n "$changed_tests" ]; then
    echo "VERDICT: NOT SHOWN - the patch changes or removes existing tests; read them:"
    echo "$changed_tests"
elif [ "$outcome" = better ]; then
    echo "VERDICT: SUPPORTED - better here and the listed tests pass; review is still needed"
    echo "Nothing was merged, committed or pushed."
    exit 0
else
    echo "VERDICT: NOT SHOWN - no difference beyond the noise"
fi
echo "Nothing was merged, committed or pushed."
exit 1
