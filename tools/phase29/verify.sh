#!/usr/bin/env bash
# Phase 29 build and feature matrix, on top of tools/verify-public.sh.
#
#   tools/phase29/verify.sh quick   lints, guards, every kernel feature set
#   tools/phase29/verify.sh full    the same, then every stage of the gate
#
# Prints PASS|FAIL|SKIP <target> (<reason>). Nothing is skipped without a
# reason. Nothing touches a phone. BMLLM_JOBS limits parallel compilers (3).
# Exit status: 0 no failure, 1 any failure, 2 usage.
set -uo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-quick}
case "$mode" in quick | full) ;; *) sed -n '2,10p' "$0"; exit 2 ;; esac
export CARGO_BUILD_JOBS=${BMLLM_JOBS:-3}
logs=$PWD/target/phase29-verify; mkdir -p "$logs"
fail=0

run() { # name command...
    local name=$1 log; shift
    log=$logs/$(printf '%s' "$name" | tr -c 'A-Za-z0-9.\n-' '_').log
    if "$@" >"$log" 2>&1; then echo "PASS $name (ok)"; else
        echo "FAIL $name (exit $?, $log)"; tail -5 "$log" | sed 's/^/     /'; fail=1; fi
}
skip() { echo "SKIP $1 ($2)"; }
has_target() { rustup target list --installed 2>/dev/null | grep -qx "$1"; }

model=${BMLLM_MODEL_PATH:-$PWD/models/stories15M-q4_0.gguf}
kernel() { # features
    (cd kernel && BMLLM_MODEL_PATH=$model cargo clippy --release --features "$1" -- -D warnings)
}
sizes() { # Section sizes that decide where the heap and the DTB can go.
    python3 -I - "$1" <<'P'
import struct, sys
b = open(sys.argv[1], 'rb').read()
off, = struct.unpack_from('<Q', b, 40)
size, count, names = struct.unpack_from('<HHH', b, 58)
h = [struct.unpack_from('<IIQQQQ', b, off + i * size) for i in range(count)]
for n, kind, flags, addr, _, length in h:
    if flags & 2 and length:
        s = h[names][4] + n
        print(f"     {b[s:b.index(0, s)].decode():<12} {addr:#x} {length}")
P
}

if ! has_target aarch64-unknown-none; then
    skip "kernel feature sets" "rustup target aarch64-unknown-none is not installed"
elif [ ! -f "$model" ]; then
    skip "kernel feature sets" "no model at $model; set BMLLM_MODEL_PATH"
else
    for f in embed-model alioth alioth-stage2 alioth-smp alioth-gpu-start \
        alioth-gpu-suite alioth-gpu-infer alioth-smp,alioth-gpu-infer; do
        run "kernel $f" kernel "$f"
    done
    skip "kernel alioth-gpu-start-fw" "needs the owner's own firmware files; never published"
    elf=$(ls -t kernel/target/aarch64-unknown-none/release/bmllm-kernel 2>/dev/null | head -1)
    if [ -n "$elf" ]; then echo "INFO sections of the last kernel built here"; sizes "$elf"
    else skip "kernel section sizes" "no kernel image built in this checkout"; fi
fi
skip "USB serial / ECM / MSC variants" "boot options of one image, not builds: docs/usb-files/PHONE.md"
if has_target aarch64-linux-android; then
    run "Android arm64-v8a engine check" cargo check --release --manifest-path platform/android/Cargo.toml --target aarch64-linux-android
else skip "Android arm64-v8a" "rustup target aarch64-linux-android is not installed"; fi
if has_target armv7-linux-androideabi; then
    run "Android armeabi-v7a engine check" cargo check --release --manifest-path platform/android/Cargo.toml --target armv7-linux-androideabi
else skip "Android armeabi-v7a" "rustup target armv7-linux-androideabi is not installed"; fi

gate='^(formatting|clippy|no_std builds|device-write guard|ounpu-free guard|unsafe inventory drift|version consistency|security scan)$'
[ "$mode" = full ] && gate=
BMLLM_GATE_ONLY=$gate tools/verify-public.sh; rc=$?
# 2 is a stage without its tool or model, which it has named. All else failed.
case $rc in 0 | 2) ;; *) echo "FAIL gate (exit $rc)"; fail=1 ;; esac
[ "$mode" = quick ] && skip "tests, QEMU, storage and fault suites" "quick mode; run with 'full'"
exit $fail
