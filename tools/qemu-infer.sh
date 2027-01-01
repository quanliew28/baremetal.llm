#!/usr/bin/env bash
# Headless QEMU inference parity: builds the kernel with the embedded Q4_0
# stories15M model, runs `bmllm.mode=infer` with -smp 4 and -smp 1, and requires
# token IDs identical to both runs and tests/vectors/stories15M-q4_0.json.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

if ! command -v qemu-system-aarch64 >/dev/null 2>&1; then
    echo "qemu-infer: qemu-system-aarch64 not found" >&2
    exit 2
fi

model="${BMLLM_MODEL_PATH:-models/stories15M-q4_0.gguf}"
if [ ! -f "$model" ]; then
    tools/models/fetch.sh
fi
export BMLLM_MODEL_PATH="$model"

img=$("$root/kernel/mkimage.sh" --features embed-model | tail -n 1)
mkdir -p target
log4="target/qemu-infer-smp4.log"
log1="target/qemu-infer-smp1.log"
timeout_secs="${BMLLM_QEMU_TIMEOUT:-300}"

run_qemu() {
    local smp="$1" log="$2" extra="${3:-}"
    local qemu=(qemu-system-aarch64 -M virt,gic-version=3 -cpu cortex-a76
        -smp "$smp" -m 2G -nographic -kernel "$img"
        -append "bmllm.mode=infer bmllm.thermal=allow-nosensor $extra")
    if [ -n "${BMLLM_DISK_IMAGE:-}" ]; then
        if [ ! -f "$BMLLM_DISK_IMAGE" ]; then
            echo "qemu-infer: BMLLM_DISK_IMAGE not found: $BMLLM_DISK_IMAGE" >&2
            return 2
        fi
        qemu+=(-global virtio-mmio.force-legacy=false
            -drive "if=none,file=$BMLLM_DISK_IMAGE,format=raw,id=d0"
            -device virtio-blk-device,drive=d0)
    fi
    set +e
    if command -v timeout >/dev/null 2>&1; then
        timeout "$timeout_secs" "${qemu[@]}" </dev/null >"$log" 2>&1
        rc=$?
    else
        python3 - "$log" "$timeout_secs" "${qemu[@]}" <<'PY'
import subprocess, sys
log_path, timeout, cmd = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
try:
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    open(log_path, "wb").write(r.stdout + r.stderr)
    sys.exit(r.returncode)
except subprocess.TimeoutExpired as e:
    open(log_path, "wb").write((e.stdout or b"") + (e.stderr or b""))
    sys.exit(124)
PY
        rc=$?
    fi
    set -e
    return "$rc"
}

rc4=0
run_qemu 4 "$log4" || rc4=$?
rc1=0
run_qemu 1 "$log1" || rc1=$?

fit=target/qemu-infer-fit.log
run_qemu 4 "$fit" bmllm.fit=on || { echo "fit run failed: $fit" >&2; exit 1; }
python3 -B tools/phase58/compare.py "$log4" "$fit"

if ! python3 - "$log4" "$rc4" "$log1" "$rc1" tests/vectors/stories15M-q4_0.json <<'PY'
import json, re, sys

log4_path, rc4, log1_path, rc1, vec_path = sys.argv[1:6]
ref = json.load(open(vec_path, encoding="utf-8"))
expected = ref["generated"]
prompt_expected = ref["prompt_tokens"]

def parse(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"^BMLLM: TOKENS ([0-9,]+)\s*$", text, re.M)
    tokens = [int(x) for x in m.group(1).split(",")] if m else []
    p = re.search(r"^BMLLM: PROMPT_TOKENS ([0-9,]+)\s*$", text, re.M)
    prompt = [int(x) for x in p.group(1).split(",")] if p else []
    return text, tokens, prompt

text4, tokens4, prompt4 = parse(log4_path)
text1, tokens1, prompt1 = parse(log1_path)
ok = True
if int(rc4) != 0:
    print(f"FAIL: smp4 QEMU exit {rc4}")
    ok = False
if int(rc1) != 0:
    print(f"FAIL: smp1 QEMU exit {rc1}")
    ok = False
if prompt4 != prompt_expected or prompt1 != prompt_expected:
    print(f"FAIL: prompt tokens smp4={prompt4} smp1={prompt1} expected={prompt_expected}")
    ok = False
if tokens4 != expected:
    print(f"FAIL: smp4 token IDs differ from reference")
    for i, (a, b) in enumerate(zip(tokens4, expected)):
        if a != b:
            print(f"  first mismatch at {i}: got {a} expected {b}")
            break
    if len(tokens4) != len(expected):
        print(f"  length got {len(tokens4)} expected {len(expected)}")
    ok = False
if tokens1 != expected:
    print(f"FAIL: smp1 token IDs differ from reference")
    ok = False
if tokens1 != tokens4:
    print("FAIL: smp1 and smp4 token IDs differ")
    ok = False
if "BMLLM: SELFTEST PASS" in text4 or "BMLLM: INFER PASS" not in text4:
    # INFER PASS is expected; the old selftest marker must not be used here.
    if "BMLLM: INFER PASS" not in text4:
        print("FAIL: missing BMLLM: INFER PASS in smp4 log")
        ok = False
for label, text in (("smp4", text4), ("smp1", text1)):
    for line in text.splitlines():
        if line.startswith((
            "BMLLM: PROMPT_TOKENS ",
            "BMLLM: TEXT ",
            "BMLLM: TOKENS ",
            "BMLLM: MODEL ",
            "BMLLM: TIMINGS ",
            "BMLLM: INFER PASS",
        )):
            print(f"[{label}] {line}")
if not ok:
    sys.exit(1)
print("qemu-infer: PASS (smp4 == smp1 == llama.cpp reference vectors, 64 tokens)")
PY
then
    echo "qemu-infer: FAIL (logs: $log4 $log1)" >&2
    exit 1
fi
