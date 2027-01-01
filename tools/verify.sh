#!/usr/bin/env bash
# Single local verification command. Each stage prints PASS/FAIL/SKIP.
# Default is developer mode (missing tools/fixtures/models SKIP).
# `--strict` or BMLLM_STRICT=1 turns every missing-dependency skip into a FAIL
# and adds the release real-model parity stage (Phase 20 contract 4).
set -uo pipefail
cd "$(dirname "$0")/.."
strict=0
if [ "${BMLLM_STRICT:-0}" = "1" ]; then strict=1; fi
for arg in "$@"; do
    case "$arg" in
        --strict) strict=1 ;;
        -h|--help)
            echo "usage: tools/verify.sh [--strict]   (or BMLLM_STRICT=1)"
            exit 0
            ;;
        *) echo "verify.sh: unknown argument: $arg" >&2; exit 2 ;;
    esac
done
if [ "$strict" -eq 1 ]; then
    export BMLLM_STRICT=1
    export BMLLM_REQUIRE_MODELS=1
fi
fail=0
stage() { local name="$1"; shift; if "$@"; then echo "PASS  $name"; else echo "FAIL  $name"; fail=1; fi; }
skip() {
    if [ "$strict" -eq 1 ]; then
        echo "FAIL  $1 ($2) [strict]"
        fail=1
    else
        echo "SKIP  $1 ($2)"
    fi
}
# Run a stage whose script may itself print "SKIP: ..." and exit 0. In strict
# mode that skip is a failure. Developer mode output is unchanged.
script_stage() {
    local name="$1"
    shift
    if [ "$strict" -eq 0 ]; then
        stage "$name" "$@"
        return
    fi
    local log rc reason
    log=$(mktemp "${TMPDIR:-/tmp}/bmllm-verify-stage.XXXXXX")
    "$@" >"$log" 2>&1
    rc=$?
    cat "$log"
    reason=$(grep -iE 'skip:|^skipping | skipping ' "$log" | head -n 1)
    if [ -n "$reason" ]; then
        echo "FAIL  $name (strict: $reason)"
        fail=1
        rm -f "$log"
        return
    fi
    rm -f "$log"
    if [ "$rc" -eq 0 ]; then echo "PASS  $name"; else echo "FAIL  $name"; fail=1; fi
}
# Safety guard (F16-17): no persistent device-write commands in tracked
# scripts; see tools/ci/device-write-guard.py.
tools_safety_guard() { python3 tools/ci/device-write-guard.py; }

# Audit P20-A-07: many real-model tests return early with a "skip"/"skipping"
# message when their model file is missing, and cargo test hides the stdout
# of passing tests, so strict mode could pass with those tests not run. In
# strict mode every model file a test reads must therefore exist up front.
if [ "$strict" -eq 1 ]; then
  required_models_present() {
    local missing=0 m
    for m in qwen3.5-0.8b-q4_0 qwen3.5-0.8b-q4_k_m smollm2-135m-q4_0 \
             smollm2-135m-q8_0 smollm2-135m-instruct-q4_0 stories15M-q4_0 \
             stories15M-f32 stories260K-q4_0 stories260K-f32 tinyllama-1.1b-q4_0; do
      if [ ! -s "models/$m.gguf" ]; then echo "missing models/$m.gguf"; missing=1; fi
    done
    # The F16 reference may stay in the conversion cache (qwen35_parity.rs).
    m=qwen3.5-0.8b-f16
    if [ ! -s "models/$m.gguf" ] && [ ! -s "tools/models/.cache/models/$m.gguf" ]; then
      echo "missing models/$m.gguf"; missing=1
    fi
    return "$missing"
  }
  stage "required real models present [strict]" required_models_present
fi
stage "fmt"            cargo fmt --all -- --check
stage "clippy"         cargo clippy --workspace --all-targets -- -D warnings
stage "unsafe inventory drift" python3 tools/security/unsafe_inventory.py --check tools/security/unsafe-baseline.json
stage "host tests"     cargo test --workspace
stage "platform host tests (qemu-virt, alioth, ipad-mini4)" \
    bash -c 'cd platform/qemu-virt && cargo test --quiet && cd ../alioth && cargo test --quiet && cd ../ipad-mini4 && cargo test --quiet'
stage "no_std core (aarch64-unknown-none)" tools/ci/nostd.sh no-std-core
stage "kernel clippy (aarch64-unknown-none)" tools/ci/nostd.sh kernel-clippy
stage "qcom-ipc research workspace (private, F23-LIC-1)" tools/ci/nostd.sh qcom-ipc
stage "platform qemu-virt clippy (aarch64-unknown-none)" tools/ci/nostd.sh qemu-virt-clippy
stage "platform alioth clippy/build (aarch64-unknown-none)" tools/ci/nostd.sh alioth-clippy-build
stage "alioth kernel clippy (aarch64-unknown-none)" tools/ci/nostd.sh alioth-kernel-clippy
stage "ipad-mini4 clippy/build (aarch64-unknown-none)" tools/ci/nostd.sh ipad-clippy-build
stage "tools safety guard" tools_safety_guard
stage "several devices: messages and sharing" python3 -B tools/devices/test_devices.py
stage "deployment safety mocks" tests/deploy/run.sh
stage "ounpu isolation (C21-2)" tools/ci/ounpu-isolation.sh
if [ -f kernel/Cargo.toml ]; then
  stage "kernel build" tools/ci/nostd.sh kernel-build
  stage "kernel byte-load check" tools/ci/nostd.sh kernel-byte-loads
else skip "kernel build" "kernel not present"; fi
if [ -x tools/qemu-smoke.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu smoke"    tools/qemu-smoke.sh
else skip "qemu smoke" "script or qemu missing"; fi
if [ -x tools/qemu-infer.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu inference parity" tools/qemu-infer.sh
else skip "qemu inference parity" "script or qemu missing"; fi
if [ -x tools/qemu-disk.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu disk selftest" tools/qemu-disk.sh
else skip "qemu disk selftest" "script or qemu missing"; fi
if [ -x tools/qemu-disk-lifecycle.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu model switch lifecycle" tools/qemu-disk-lifecycle.sh
  # Real tokenizer-sized model: ~150k small allocations per load/drop
  # (overflowed the free-list table before the small-object arenas, H18-07).
  if [ -f models/smollm2-135m-instruct-q4_0.gguf ]; then
    script_stage "qemu model switch lifecycle (smollm2)" env BMLLM_LIFECYCLE_MODEL=models/smollm2-135m-instruct-q4_0.gguf \
      BMLLM_LIFECYCLE_DISK_MIB=160 BMLLM_LIFECYCLE_ITERATIONS=3 tools/qemu-disk-lifecycle.sh
  else skip "qemu model switch lifecycle (smollm2)" "model missing"; fi
else skip "qemu model switch lifecycle" "script or qemu missing"; fi
# Phase 19: Qwen3.5 (EMULATED) — 447 MB model from a FAT32 disk: 64-token
# parity + one chat turn, and TUI load/drop cycles (heap_lost=0).
if [ -f models/qwen3.5-0.8b-q4_0.gguf ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu qwen3.5 infer + chat" tools/qemu-qwen35.sh
  script_stage "qemu model switch lifecycle (qwen3.5)" env BMLLM_LIFECYCLE_MODEL=models/qwen3.5-0.8b-q4_0.gguf \
    BMLLM_LIFECYCLE_DISK_MIB=600 BMLLM_LIFECYCLE_ITERATIONS=2 BMLLM_QEMU_TIMEOUT=1200 tools/qemu-disk-lifecycle.sh
else skip "qemu qwen3.5" "model or qemu missing"; fi
if [ -f models/lfm3/LFM3-Omni-2B-Q4_0.gguf ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu lfm3 infer + chat" tools/qemu-lfm3.sh
else skip "qemu lfm3" "model or qemu missing"; fi
# Phase 21 Q6: Qwen3.5 Q4_K_M (EMULATED) — 547 MB K-quant model from a 700 MiB
# FAT32 disk: resident 16-token parity (kernel token cap; thermal unchanged)
# and estimator/ledger bounds. Paged mode is NOT SUPPORTED by the kernel.
if [ -f models/qwen3.5-0.8b-q4_k_m.gguf ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu qwen3.5 Q4_K_M infer" tools/qemu-kquant.sh
else skip "qemu qwen3.5 Q4_K_M infer" "model or qemu missing"; fi
if [ -x tools/qemu-disk-model.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu model from disk (parity)" tools/qemu-disk-model.sh
else skip "qemu model from disk (parity)" "script or qemu missing"; fi
if [ -x tools/qemu-exfat-model.sh ] && command -v qemu-system-aarch64 >/dev/null; then
  script_stage "qemu model from exFAT disk (parity)" tools/qemu-exfat-model.sh
else skip "qemu model from exFAT disk (parity)" "script or qemu missing"; fi
if [ -f platform/android/Cargo.toml ] && command -v cargo-ndk >/dev/null; then
  stage "android lib"   bash -c 'cd platform/android && cargo ndk -t arm64-v8a build --release'
else skip "android lib" "crate or cargo-ndk missing"; fi
# Compiles the app, its instrumentation/benchmark sources and the release
# unit-test sources; nothing is installed and no device is used.
android_sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [ -z "$android_sdk" ] && [ -f apps/android/local.properties ]; then
  android_sdk=$(sed -n 's/^sdk.dir=//p' apps/android/local.properties | head -n 1)
fi
gradle_user_home="${GRADLE_USER_HOME:-${HOME:-}/.gradle}"
if [ -x apps/android/gradlew ] && [ -n "$android_sdk" ] && [ -d "$android_sdk" ] \
    && [ -d "$gradle_user_home/caches" ]; then
  stage "android app + instrumentation compile" bash -c 'cd apps/android && ./gradlew --offline compileReleaseKotlin compileReleaseAndroidTestJavaWithJavac compileReleaseUnitTestKotlin compileReleaseUnitTestJavaWithJavac'
else
  skip "android app + instrumentation compile" "gradlew, Android SDK or gradle cache missing"
fi
if [ "$strict" -eq 1 ]; then
  # Phase 20 contract 4: strict-only release real-model parity.
  script_stage "release real-model parity" bash -c '
    set -e
    cargo test --release -p inference-core --test qwen35_parity
    cargo test --release -p tui --test thinking_history
    cargo test --release -p tui --test parked_chat
    cargo test --release -p platform-hosted --test parity
    cargo test --release -p tokenizer --test parity
    tools/check-sampled-hash.sh
  '
fi
exit $fail
