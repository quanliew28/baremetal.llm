#!/usr/bin/env bash
# The stepper of a shared model's load in QEMU: the built-in model, as a file
# in memory, copied and hashed a turn at a time, with the flight recorder's
# longest turn. QEMU has no shared files, so the files' own reads and the
# screen are not in it.
#
# EMULATED (QEMU virt TCG): the times say nothing about the phone.
# usage: tools/phase29/qemu-load-split.sh [model.gguf]
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
command -v qemu-system-aarch64 >/dev/null || { echo "SKIP: qemu-system-aarch64 not found"; exit 0; }
model="${1:-models/smollm2-135m-instruct-q4_0.gguf}"
[ -f "$model" ] || { echo "SKIP: missing $model"; exit 0; }
work="$root/target/qemu-load-split"
rm -rf "$work"
mkdir -p "$work"
export BMLLM_MODEL_PATH="$model"
cp "$(kernel/mkimage.sh --features embed-model | tail -n 1)" "$work/kernel.img"
python3 -I - "$work" <<'PY'
import os, subprocess, sys, time

log = os.path.join(sys.argv[1], "serial.log")
qemu = subprocess.Popen(
    ["qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76", "-smp", "4",
     "-m", "2G", "-display", "none", "-device", "ramfb", "-monitor", "none",
     "-serial", f"file:{log}", "-kernel", os.path.join(sys.argv[1], "kernel.img"),
     "-append", "bmllm.mode=tui bmllm.thermal=allow-nosensor bmllm.load_split_test=1"],
    stdin=subprocess.DEVNULL)
try:
    deadline = time.time() + 600
    while time.time() < deadline:
        text = open(log, errors="replace").read() if os.path.exists(log) else ""
        found = [l for l in text.splitlines() if "TUI LOAD_SPLIT_TEST" in l]
        if found:
            print(found[-1])
            sys.exit(0 if " PASS " in found[-1] else 1)
        assert qemu.poll() is None, "QEMU exited"
        time.sleep(0.2)
    sys.exit(f"no result; see {log}")
finally:
    qemu.kill()
    qemu.wait()
PY
