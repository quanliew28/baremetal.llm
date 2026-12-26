#!/usr/bin/env bash
# The host programme of Phase 29.7: the reliability tests that already exist,
# and the repeated cycles of tests/reliability/tests/phase29_cycles.rs.
#
#   tools/phase29/reliability.sh            quick: 100 cycles, under a minute
#   tools/phase29/reliability.sh --full     1,000 cycles and the slow tests,
#                                           under ten minutes
#
# The times do not include a first build. BMLLM_JOBS sets the build jobs (2).
# Nothing here runs on a phone, and nothing here writes to a disk of this
# computer. Every part that is left out prints SKIP and why.
set -uo pipefail
cd "$(dirname "$0")/../.."

mode=quick
case "${1:-}" in
    --full) mode=full ;;
    "" | --quick) ;;
    -h | --help) sed -n '2,11p' "$0" | cut -c3-; exit 0 ;;
    *) echo "reliability.sh: unknown argument: $1" >&2; exit 2 ;;
esac
jobs=${BMLLM_JOBS:-2}
if [ "$mode" = quick ]; then export BMLLM_CYCLES=100; else export BMLLM_CYCLES=1000; fi

logs=target/phase29-reliability
mkdir -p "$logs"
failed=0
start=$SECONDS

skip() { printf 'SKIP  %s: %s\n' "$1" "$2"; }

# run NAME CARGO-ARGUMENTS...: passes only if at least one test ran.
run() {
    local name=$1 log began=$SECONDS
    shift
    log="$PWD/$logs/$(printf '%s' "$name" | tr -c 'a-zA-Z0-9' '-').log"
    if "$@" >"$log" 2>&1 && grep -qE 'test result: ok\. [1-9]' "$log"; then
        printf 'PASS  %s (%s s)\n' "$name" $((SECONDS - began))
    else
        printf 'FAIL  %s: see %s\n' "$name" "$log"
        failed=1
    fi
}

t() { cargo test -j"$jobs" --release "$@"; }
alioth() { (cd platform/alioth && cargo test -j"$jobs" --release "$@"); }

# USB lifecycle: every fault at every step, and 1,000 random sequences, against
# the simulated controller. These counts are fixed in the tests.
if [ "$(uname -m)" = arm64 ] || [ "$(uname -m)" = aarch64 ]; then
    run "USB lifecycle, 1000 random sequences" alioth --lib usb::
else
    skip "USB lifecycle" "platform/alioth builds its host tests on an AArch64 computer only"
fi

# Catalogue refreshes, upload cancel and restart, hand-overs, full storage.
run "cycles: catalogue, uploads, ownership, disk full" t -p reliability --test phase29_cycles

# What a lost connection leaves behind.
run "lost connections and hand-over" t -p web-chat --test lost_link
run "requests cut at every byte" t -p web-chat --test verify_http

# Model load and unload: 10, 100 and 1,000 cycles, fixed in the test.
run "model load and unload" t -p reliability --test lifecycle_stress

run "allocation failures" t -p reliability --test alloc_failure
run "file allocation failures and budgets" t -p file-share --test verify_volume
run "disk full and dirty (FAT32)" t -p file-share --lib an_open_write_keeps

run "corruption: damaged GGUF" t -p model-format --test malformed_gguf
run "corruption: damaged model headers" t -p model-store --test shared header
run "corruption: damaged FAT32" t -p fs-fat32 --test malformed_fat32

if [ "$mode" = full ]; then
    run "file and disk volumes, ownership" t -p file-share
    run "web server, all tests" t -p web-chat
    run "model store, all tests" t -p model-store
    run "USB disk protocol, random commands" t -p usb-acm
    run "other reliability tests" t -p reliability
else
    skip "whole test suites of file-share, web-chat, model-store, usb-acm, reliability" "quick mode"
fi

skip "coverage-guided fuzzing" "needs cargo-fuzz on a nightly toolchain: docs/usb-files/VERIFICATION.md"
skip "emulation (QEMU)" "no emulated machine has this phone's USB controller; tools/verify.sh runs the QEMU stages"
skip "unplug, lid close and sleep with a real computer" "needs the phone: docs/phase29/STABILITY.md"

printf '%s: %s mode, %s cycles, %s s\n' \
    "$([ $failed = 0 ] && echo PASS || echo FAIL)" "$mode" "$BMLLM_CYCLES" $((SECONDS - start))
exit $failed
