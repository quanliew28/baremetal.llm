#!/usr/bin/env bash
# Check that every Kotlin `external fun` under apps/android has a matching
# exported JNI symbol in the given ARM64 shared library.
# Usage: tools/android-jni-symbols.sh SO_PATH
set -euo pipefail

SO_PATH="${1:-}"
if [ -z "$SO_PATH" ]; then
  echo "usage: $0 SO_PATH" >&2
  exit 2
fi
if [ ! -f "$SO_PATH" ]; then
  echo "error: shared library not found: $SO_PATH" >&2
  exit 2
fi
if [ -z "${ANDROID_NDK_HOME:-}" ] || [ ! -d "$ANDROID_NDK_HOME" ]; then
  echo "error: ANDROID_NDK_HOME is not set to an existing directory" >&2
  exit 2
fi

LLVM_NM=""
for candidate in "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin/llvm-nm; do
  if [ -x "$candidate" ]; then
    LLVM_NM="$candidate"
    break
  fi
done
if [ -z "$LLVM_NM" ]; then
  echo "error: llvm-nm not found under $ANDROID_NDK_HOME/toolchains/llvm/prebuilt" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KOTLIN_DIR="$ROOT/apps/android"

FUNS="$(grep -rhoE 'external[[:space:]]+fun[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' \
  "$KOTLIN_DIR" --include='*.kt' | awk '{print $NF}' | sort -u || true)"
if [ -z "$FUNS" ]; then
  echo "error: no Kotlin 'external fun' declarations found under $KOTLIN_DIR" >&2
  exit 1
fi

# Expected JNI surface. Keep in sync with NativeBridge.kt and the Rust
# `Java_*` exports (including `force_link_jni_symbols` in platform/android).
EXPECTED_FUNS="$(sort -u <<'EOF'
nativeOpenModel
nativeOpenModelWithBackend
nativeFreeModel
nativeModelInfo
nativeTokenize
nativeCreateSession
nativeFreeSession
nativeGenerate
nativeCancel
nativeReset
nativeSetThinking
nativeGetThinking
nativeSetTemplateHistory
nativeGetTemplateHistory
nativeStats
nativeMetrics
nativeRunBenchmark
nativeCancelBenchmark
nativeBackendCapabilities
nativeApplyContext
nativeContextPanel
nativeDeleteSession
nativeForgetContext
nativeListSessions
nativeOpenContextSession
nativeRestoreSession
nativeSaveSession
EOF
)"
if [ "$FUNS" != "$EXPECTED_FUNS" ]; then
  echo "error: Kotlin 'external fun' declarations differ from the expected JNI symbol list" >&2
  diff -u <(printf '%s\n' "$EXPECTED_FUNS") <(printf '%s\n' "$FUNS") >&2 || true
  exit 1
fi

NM_OUT="$("$LLVM_NM" -D --defined-only "$SO_PATH")"
EXPORTED="$(printf '%s\n' "$NM_OUT" | awk '{print $NF}')"

missing=0
total=0
while IFS= read -r name; do
  [ -n "$name" ] || continue
  total=$((total + 1))
  symbol="Java_org_baremetal_llm_engine_NativeBridge_${name}"
  if ! grep -Fxq -- "$symbol" <<< "$EXPORTED"; then
    echo "missing exported symbol: $symbol (Kotlin external fun $name)" >&2
    missing=$((missing + 1))
  fi
done <<< "$FUNS"

if [ "$missing" -ne 0 ]; then
  echo "FAIL: $missing of $total JNI symbol(s) missing in $SO_PATH" >&2
  exit 1
fi

echo "OK: all $total JNI symbol(s) exported in $SO_PATH"
