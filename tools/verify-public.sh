#!/usr/bin/env bash
# Public verification gate for baremetal.llm.
#
# Runs without OpenUnifiedNPU: the root workspace, platform/android, kernel and
# platform crates never resolve the private OUNPU repository, and this script
# never enters integrations/. Missing prerequisites (QEMU, Android NDK, model
# files, security hooks not yet provided) are reported as BLOCKED, never PASS.
#
# Stage output: PASS|FAIL|BLOCKED <stage> (<reason>)
# BMLLM_GATE_ONLY=REGEX runs only the stages whose name matches (extended
# regex), so that independent groups can run side by side. The groups together
# must cover every stage; without it all stages run.
#
# --candidate runs the entire suite plus long reliability, scanner history
# and Android dependency checks. Use a clean, single-branch public clone.
# Exit status: 0 all stages PASS, 1 any FAIL, 2 any BLOCKED and no FAIL.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
ROOT=$PWD
logs="$ROOT/target/verify-public"
mkdir -p "$logs" || exit 2

fail=0
blocked=0
recorded=0
candidate=0
if [ "$#" -gt 0 ]; then
    if [ "$#" -ne 1 ] || [ "$1" != --candidate ]; then
        echo "usage: tools/verify-public.sh [--candidate]" >&2
        exit 2
    fi
    candidate=1
    if [ -n "${BMLLM_GATE_ONLY:-}" ]; then
        echo "BLOCKED candidate (stage filtering is incompatible with --candidate)" >&2
        exit 2
    fi
    commit=$(git rev-parse --verify HEAD) || exit 2
    clean_candidate() {
        local status current
        current=$(git rev-parse --verify HEAD) || return 1
        status=$(git status --porcelain --untracked-files=normal) || return 1
        [ "$commit" = "$current" ] && [ -z "$status" ]
    }
    if ! clean_candidate || [ "$(git rev-parse --is-shallow-repository)" != false ]; then
        echo "BLOCKED candidate (use a clean checkout with full history)" >&2
        exit 2
    fi
    echo "Candidate $commit"
fi

clean_reason() {
    printf '%s' "$1" | tr '\r\n' '  ' | sed 's/  */ /g; s/^ //; s/ $//'
}

wanted() { # name
    [ -z "${BMLLM_GATE_ONLY:-}" ] || [[ "$1" =~ $BMLLM_GATE_ONLY ]]
}

record() { # result name reason
    local result="$1" name="$2" reason
    wanted "$name" || return 0
    recorded=$((recorded + 1))
    reason=$(clean_reason "${3:-}")
    if [ -z "$reason" ]; then reason=ok; fi
    printf '%s %s (%s)\n' "$result" "$name" "$reason"
    case "$result" in
        FAIL) fail=1 ;;
        BLOCKED) blocked=1 ;;
    esac
    return 0
}

slugify() {
    printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_' | sed 's/_*$//'
}

stage() { # name command...
    local name="$1"; shift
    wanted "$name" || return 0
    local log
    log="$logs/$(slugify "$name").log"
    if "$@" >"$log" 2>&1; then
        record PASS "$name" "ok"
    else
        local rc=$?
        record FAIL "$name" "exit $rc"
        echo "      log: $log" >&2
        tail -n 5 "$log" | sed 's/^/      /' >&2
    fi
}

script_stage() { # name command...
    local name="$1"; shift
    wanted "$name" || return 0
    local log
    log="$logs/$(slugify "$name").log"
    "$@" >"$log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        record FAIL "$name" "exit $rc"
        echo "      log: $log" >&2
        tail -n 5 "$log" | sed 's/^/      /' >&2
        return 0
    fi
    local skip
    skip=$(grep -iE '^[[:space:]]*skip([[:space:]]|:)' "$log" | head -n 1 || true)
    if [ -n "$skip" ]; then
        record BLOCKED "$name" "$skip"
    else
        record PASS "$name" "ok"
    fi
}

need_model() { # filename
    [ -s "$ROOT/models/$1" ] && return 0
    case "$1" in
        qwen3.5-0.8b-f16.gguf)
            [ -s "$ROOT/tools/models/.cache/models/$1" ] && return 0 ;;
    esac
    return 1
}

model_reason() { # stage name
    local name="$1"; shift
    local missing="" m
    for m in "$@"; do
        if ! need_model "$m"; then missing="${missing:+$missing, }$m"; fi
    done
    if [ -n "$missing" ]; then
        record BLOCKED "$name" "missing model(s): $missing"
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# Stage 1: OUNPU-free guard (deliverable 3). cargo metadata for the root
# workspace and platform/android must not resolve any OpenUnifiedNPU package,
# and every Cargo.lock outside integrations/ must not mention it.
# ---------------------------------------------------------------------------
ounpu_guard() {
    python3 - "$ROOT" <<'PY'
import json
import os
import subprocess
import sys

root = sys.argv[1]
os.chdir(root)
violations = []


def bad_text(value):
    if not isinstance(value, str):
        return False
    low = value.lower()
    return "openunifiednpu" in low or low == "ounpu" or low.startswith("ounpu-")


for manifest, label in (("Cargo.toml", "root workspace"),
                        ("platform/android/Cargo.toml", "platform/android")):
    proc = subprocess.run(
        # Not --offline: with an empty Cargo cache (any fresh checkout) that
        # fails before the first download. --locked still pins every source.
        ["cargo", "metadata", "--format-version", "1", "--locked",
         "--manifest-path", manifest],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        first = next((l for l in err if l.startswith("error")),
                     err[0] if err else f"exit {proc.returncode}")
        violations.append(f"cargo metadata failed for {label}: {first}")
        continue
    try:
        meta = json.loads(proc.stdout)
    except Exception as exc:
        violations.append(f"cargo metadata JSON parse failed for {label}: {exc}")
        continue
    for pkg in meta.get("packages", []):
        name = pkg.get("name")
        source = pkg.get("source")
        if bad_text(source) or bad_text(name):
            violations.append(
                f"{label} metadata resolves package name={name!r} source={source!r}"
            )

skip_dirs = {".git", "target", "integrations", "node_modules", "build", "dist"}
locks = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip_dirs]
    for name in filenames:
        if name == "Cargo.lock":
            rel = os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/")
            if rel == "integrations" or rel.startswith("integrations/"):
                continue
            locks.append(rel)
for rel in sorted(locks):
    with open(os.path.join(root, rel), "r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            low = line.lower()
            if "openunifiednpu" in low or "ounpu" in low:
                violations.append(f"{rel}:{lineno}: references OpenUnifiedNPU")
                break

if violations:
    for v in violations:
        print(v, file=sys.stderr)
    sys.exit(1)
print(f"ounpu-free guard: clean ({len(locks)} lockfiles checked, 2 metadata workspaces)")
PY
}

stage "ounpu-free guard" ounpu_guard

# ---------------------------------------------------------------------------
# Host Rust checks.
# ---------------------------------------------------------------------------
stage "device-write guard" python3 tools/ci/device-write-guard.py
stage "deployment safety mocks" bash tests/deploy/run.sh
stage "formatting" cargo fmt --all -- --check
stage "clippy" cargo clippy --workspace --all-targets -- -D warnings
# On an ARM host the stage above never compiles the code for other processors.
x86=x86_64-unknown-linux-gnu
if rustup target list --installed 2>/dev/null | grep -qx "$x86"; then
    if [ "$(uname -s)" = Darwin ]; then
        # `ring` has C to compile, and there is no Linux C library here.
        export CC_x86_64_unknown_linux_gnu=clang
        export CFLAGS_x86_64_unknown_linux_gnu="-ffreestanding -nostdlibinc -DRING_CORE_NOSTDLIBINC=1"
        export AR_x86_64_unknown_linux_gnu="$PWD/crates/net-tls/ar-elf.sh"
    fi
    stage "x86_64 Linux lints" cargo clippy --workspace --all-targets --target "$x86" -- -D warnings
else
    record BLOCKED "x86_64 Linux lints" "rustup target add $x86"
fi
stage "workspace tests" cargo test --workspace
app_screens() {
    cargo clippy -p tui -p platform-hosted --features tui/apps,tui/tune,platform-hosted/apps \
        --all-targets -- -D warnings &&
        cargo test -p tui --features apps,tune &&
        cargo test -p platform-hosted --features apps
}
stage "app screens" app_screens
stage "platform host tests" bash -c 'cd platform/qemu-virt && cargo test --quiet && cd ../alioth && cargo test --quiet && cd ../ipad-mini4 && cargo test --quiet'
stage "version consistency" tools/release/check-version.sh
release_tool_tests() {
    local t
    for t in tools/release/tests/test-*.sh; do
        echo "== $t"
        bash "$t" || return 1
    done
}
stage "release tool tests" release_tool_tests

# no_std / kernel / platform checks (alioth-kernel-clippy embeds a model path).
if model_reason "no_std builds" smollm2-135m-instruct-q4_0.gguf; then
    stage "no_std builds" tools/ci/nostd.sh all
fi

# ARM64 kernel build for QEMU (build only).
stage "ARM64 kernel build (QEMU)" tools/ci/nostd.sh kernel-build

# alioth kernel variant build (build only; embed-model needs a model file).
if model_reason "alioth kernel build" stories15M-q4_0.gguf; then
    stage "alioth kernel build" env BMLLM_MODEL_PATH="$ROOT/models/stories15M-q4_0.gguf" \
        bash -c 'cd kernel && cargo build --release --features alioth'
fi

# ---------------------------------------------------------------------------
# QEMU boot, inference and storage stages (the scripts tools/verify.sh calls).
# ---------------------------------------------------------------------------
qemu_ok=0
if command -v qemu-system-aarch64 >/dev/null 2>&1; then qemu_ok=1; fi

run_qemu_stage() { # name models... -- script args...
    local name="$1"; shift
    local models=()
    while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
        models+=("$1"); shift
    done
    if [ "$#" -gt 0 ] && [ "$1" = "--" ]; then shift; fi
    if [ "$qemu_ok" -ne 1 ]; then
        record BLOCKED "$name" "qemu-system-aarch64 not found"
        return 0
    fi
    if [ "${#models[@]}" -gt 0 ]; then
        if ! model_reason "$name" "${models[@]}"; then return 0; fi
    fi
    local script="" arg
    for arg in "$@"; do
        case "$arg" in
            tools/*.sh) script="$arg" ;;
        esac
    done
    if [ -z "$script" ] || [ ! -x "$script" ]; then
        record BLOCKED "$name" "${script:-qemu stage script} not executable"
        return 0
    fi
    script_stage "$name" "$@"
}

run_qemu_stage "qemu smoke" -- tools/qemu-smoke.sh
run_qemu_stage "qemu inference parity" stories15M-q4_0.gguf -- tools/qemu-infer.sh
run_qemu_stage "qemu disk selftest" -- tools/qemu-disk.sh
run_qemu_stage "qemu model switch lifecycle" stories260K-q4_0.gguf -- tools/qemu-disk-lifecycle.sh
run_qemu_stage "qemu model switch lifecycle (smollm2)" smollm2-135m-instruct-q4_0.gguf -- \
    env BMLLM_LIFECYCLE_MODEL=models/smollm2-135m-instruct-q4_0.gguf \
    BMLLM_LIFECYCLE_DISK_MIB=160 BMLLM_LIFECYCLE_ITERATIONS=3 tools/qemu-disk-lifecycle.sh
run_qemu_stage "qemu qwen3.5 infer + chat" qwen3.5-0.8b-q4_0.gguf -- tools/qemu-qwen35.sh
run_qemu_stage "qemu model switch lifecycle (qwen3.5)" qwen3.5-0.8b-q4_0.gguf -- \
    env BMLLM_LIFECYCLE_MODEL=models/qwen3.5-0.8b-q4_0.gguf \
    BMLLM_LIFECYCLE_DISK_MIB=600 BMLLM_LIFECYCLE_ITERATIONS=2 \
    BMLLM_QEMU_TIMEOUT=1200 tools/qemu-disk-lifecycle.sh
run_qemu_stage "qemu qwen3.5 Q4_K_M infer" qwen3.5-0.8b-q4_k_m.gguf -- tools/qemu-kquant.sh
run_qemu_stage "qemu model from disk (parity)" smollm2-135m-q4_0.gguf stories15M-q4_0.gguf -- \
    tools/qemu-disk-model.sh
run_qemu_stage "qemu model from exFAT disk (parity)" smollm2-135m-q4_0.gguf stories15M-q4_0.gguf -- \
    tools/qemu-exfat-model.sh
run_qemu_stage "qemu saved chats and settings" smollm2-135m-q4_0.gguf stories15M-q4_0.gguf -- \
    tools/qemu-tui-persist.sh
run_qemu_stage "qemu apps by touch" stories15M-q4_0.gguf -- tools/qemu-apps.sh

# ---------------------------------------------------------------------------
# Reference numerical parity (the release tests tools/verify.sh --strict runs).
# ---------------------------------------------------------------------------
parity_models=(
    qwen3.5-0.8b-q4_0.gguf
    qwen3.5-0.8b-q4_k_m.gguf
    qwen3.5-0.8b-f16.gguf
    smollm2-135m-q4_0.gguf
    smollm2-135m-q8_0.gguf
    smollm2-135m-instruct-q4_0.gguf
    stories15M-q4_0.gguf
    stories15M-f32.gguf
    stories260K-q4_0.gguf
    stories260K-f32.gguf
    tinyllama-1.1b-q4_0.gguf
)
if model_reason "reference numerical parity" "${parity_models[@]}"; then
    reference_parity() {
        export BMLLM_REQUIRE_MODELS=1
        cargo test --release -p inference-core --test qwen35_parity &&
            cargo test --release -p tui --test thinking_history &&
            cargo test --release -p tui --test parked_chat &&
            cargo test --release -p platform-hosted --test parity &&
            cargo test --release -p tokenizer --test parity &&
            tools/check-sampled-hash.sh
    }
    script_stage "reference numerical parity" reference_parity
fi

# ---------------------------------------------------------------------------
# Storage tests (host storage crates + file-vs-embedded model storage parity).
# ---------------------------------------------------------------------------
storage_models=(stories260K-q4_0.gguf smollm2-135m-q4_0.gguf smollm2-135m-q8_0.gguf)
if model_reason "storage tests" "${storage_models[@]}"; then
    storage_tests() {
        cargo test -p storage-api -p model-store -p block-device -p gpt \
            -p fs-fat32 -p fs-exfat -p fs-mount -p persist -p paged-weights &&
            env BMLLM_TEST_MODELS="$ROOT/models" BMLLM_REQUIRE_MODELS=1 \
                cargo test --release -p platform-hosted --test model_storage
    }
    script_stage "storage tests" storage_tests
fi

# ---------------------------------------------------------------------------
# Reliability / fault-injection suite (tools/validate.sh).
# ---------------------------------------------------------------------------
if [ "$qemu_ok" -ne 1 ]; then
    record BLOCKED "reliability and fault-injection suite" "qemu-system-aarch64 not found"
elif model_reason "reliability and fault-injection suite" \
        smollm2-135m-instruct-q4_0.gguf stories260K-q4_0.gguf; then
    reliability_suite() {
        if [ "$candidate" -eq 1 ]; then
            env RELIABILITY_MODEL_DIR="$ROOT/models" tools/validate.sh --long
        else
            env RELIABILITY_MODEL_DIR="$ROOT/models" tools/validate.sh
        fi
    }
    script_stage "reliability and fault-injection suite" reliability_suite
fi

# ---------------------------------------------------------------------------
# Standard Android JNI library build and symbol check.
# ---------------------------------------------------------------------------
find_ndk() {
    local cand base
    for cand in "${ANDROID_NDK_HOME:-}" "${ANDROID_NDK_ROOT:-}" "${ANDROID_NDK:-}"; do
        if [ -n "$cand" ] && [ -d "$cand" ]; then printf '%s\n' "$cand"; return 0; fi
    done
    for base in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" \
            "$HOME/Library/Android/sdk" "$HOME/Android/Sdk" "/usr/local/lib/android/sdk"; do
        [ -n "$base" ] || continue
        [ -d "$base/ndk" ] || continue
        cand=$(ls -d "$base"/ndk/* 2>/dev/null | sort | tail -n 1 || true)
        if [ -n "$cand" ] && [ -d "$cand" ]; then printf '%s\n' "$cand"; return 0; fi
    done
    return 1
}

ndk=""
if [ -f platform/android/Cargo.toml ]; then
    ndk=$(find_ndk || true)
fi
android_block=""
if [ ! -f platform/android/Cargo.toml ]; then
    android_block="platform/android/Cargo.toml missing"
elif [ -z "$ndk" ]; then
    android_block="Android NDK not found"
elif ! command -v cargo-ndk >/dev/null 2>&1; then
    android_block="cargo-ndk not found"
elif ! rustup target list --installed 2>/dev/null | grep -qx 'aarch64-linux-android'; then
    android_block="rust target aarch64-linux-android not installed"
fi

if ! wanted "android JNI library"; then
    : # Both Android stages go together.
elif [ -n "$android_block" ]; then
    record BLOCKED "android JNI library" "$android_block"
    record BLOCKED "android JNI symbols" "$android_block"
else
    export ANDROID_NDK_HOME="$ndk"
    android_lib="$ROOT/platform/android/target/aarch64-linux-android/release/libbmllm_android.so"
    if (cd platform/android && cargo ndk -t arm64-v8a build --release) \
            >"$logs/$(slugify "android JNI library").log" 2>&1; then
        record PASS "android JNI library" "ok"
        if [ -f "$android_lib" ]; then
            stage "android JNI symbols" tools/android-jni-symbols.sh "$android_lib"
        else
            record FAIL "android JNI symbols" "library not found at $android_lib"
        fi
    else
        rc=$?
        record FAIL "android JNI library" "exit $rc"
        echo "      log: $logs/$(slugify "android JNI library").log" >&2
        tail -n 5 "$logs/$(slugify "android JNI library").log" | sed 's/^/      /' >&2
        record BLOCKED "android JNI symbols" "JNI library build failed"
    fi
fi

# ---------------------------------------------------------------------------
# Security and supply-chain hooks (provided by other Phase 23 workstreams).
# ---------------------------------------------------------------------------
if [ -f tools/security/scan-repo.sh ]; then
    stage "security scan" bash tools/security/scan-repo.sh
else
    record BLOCKED "security scan" "not yet provided"
fi

if [ -f tools/security/unsafe_inventory.py ] && [ -f tools/security/unsafe-baseline.json ]; then
    stage "unsafe inventory drift" python3 tools/security/unsafe_inventory.py \
        --check tools/security/unsafe-baseline.json
else
    record BLOCKED "unsafe inventory drift" "not yet provided"
fi

if [ -f deny.toml ]; then
    if command -v cargo-deny >/dev/null 2>&1; then
        stage "cargo deny" cargo deny check
    else
        record BLOCKED "cargo deny" "cargo-deny not found"
    fi
else
    record BLOCKED "cargo deny" "not yet provided"
fi

if command -v cargo-audit >/dev/null 2>&1; then
    stage "cargo audit" cargo audit
else
    record BLOCKED "cargo audit" "cargo-audit not found"
fi

# ---------------------------------------------------------------------------
if [ "$candidate" -eq 1 ]; then
    stage "release workflow policy" python3 tools/release/check-workflow-policy.py
    stage "security regression tests" python3 -B -m unittest discover -s tools/security/tests
    stage "lifecycle and storage stress" env BMLLM_CYCLES=1000 cargo test --release --locked \
        -p reliability --test lifecycle_stress --test phase29_cycles
    if command -v gitleaks >/dev/null 2>&1; then
        stage "history scan" bash tools/security/scan-repo.sh --history
    else
        record BLOCKED "history scan" "gitleaks missing"
    fi
    if command -v cargo-deny >/dev/null 2>&1; then
        stage "android deny" cargo deny --manifest-path platform/android/Cargo.toml check
    fi
    if command -v cargo-audit >/dev/null 2>&1; then
        stage "android audit" cargo audit --file platform/android/Cargo.lock
    fi
    stage "candidate unchanged" clean_candidate
fi

# Summary.
# ---------------------------------------------------------------------------
if [ "$recorded" -eq 0 ]; then
    echo "verify-public: INCOMPLETE (no matching stages)" >&2
    exit 2
fi
if [ "$fail" -ne 0 ]; then
    echo "verify-public: FAIL" >&2
    exit 1
fi
if [ "$blocked" -ne 0 ]; then
    echo "verify-public: INCOMPLETE (one or more stages BLOCKED)" >&2
    exit 2
fi
echo "verify-public: PASS" >&2
exit 0
