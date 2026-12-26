#!/usr/bin/env bash
# Phase 31 scenario F (EMULATED QEMU): a small model, a larger one, one the
# engine cannot run and one that does not fit, twenty times round, through the
# interface's own model host. The two bad ones must be refused, and the heap
# must come back every time.
#
# usage: tools/qemu-model-switch-f.sh   (needs qemu-system-aarch64)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
command -v qemu-system-aarch64 >/dev/null || { echo "SKIP: qemu-system-aarch64 not found"; exit 0; }
small=models/stories260K-q4_0.gguf
larger=models/smollm2-135m-q4_0.gguf
# Larger than the whole memory of the machine below.
huge=models/tinyllama-1.1b-q4_0.gguf
for m in "$small" "$larger" "$huge"; do
  [ -f "$m" ] || { echo "SKIP: $m missing"; exit 0; }
done

work="$root/target/qemu-model-switch-f"
rm -rf "$work"
mkdir -p "$work"
# The same small model, naming an architecture there is no such thing as.
python3 -I - "$small" "$work/unsupported.gguf" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
key = b"general.architecture" + struct.pack("<IQ", 8, 5)
assert data.count(key + b"llama") == 1
open(sys.argv[2], "wb").write(data.replace(key + b"llama", key + b"llamz"))
PY
image="$work/disk.raw"
tools/mkdisk.sh "$image" --size-mib 768 \
  --add "$small" models/a-small.gguf \
  --add "$larger" models/b-larger.gguf \
  --add "$work/unsupported.gguf" models/c-unsupported.gguf \
  --add "$huge" models/d-oversized.gguf >/dev/null

img=$(kernel/mkimage.sh | tail -n 1)
log="$work/qemu.log"
rounds="${BMLLM_F_ROUNDS:-20}"
# One selection of each of the four files per round.
iterations=$((rounds * 4))
python3 -I - "$log" "$image" "$img" "$iterations" "${BMLLM_QEMU_TIMEOUT:-1500}" <<'PY'
import subprocess, sys, time
log_path, image, img, iterations, timeout = sys.argv[1:6]
cmd = [
    "qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76",
    "-smp", "4", "-m", "512M", "-nographic", "-kernel", img,
    "-global", "virtio-mmio.force-legacy=false",
    "-drive", f"if=none,file={image},format=raw,id=d0",
    "-device", "virtio-blk-device,drive=d0",
    "-append",
    "bmllm.mode=tui bmllm.thermal=allow-nosensor "
    f"bmllm.tui_model_switch_test={iterations} "
    "bmllm.tui_model_switch_refuse=c-unsupported.gguf,d-oversized.gguf",
]
with open(log_path, "wb") as log:
    qemu = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    deadline = time.time() + float(timeout)
    while qemu.poll() is None and time.time() < deadline:
        text = open(log_path, "rb").read()
        if b"MODEL_SWITCH_TEST PASS" in text or b"MODEL_SWITCH_TEST FAIL\r" in text or b"MODEL_SWITCH_TEST FAIL\n" in text:
            break
        time.sleep(1)
    qemu.kill()
    qemu.wait()
PY
python3 -I - "$log" "$iterations" "$rounds" <<'PY'
import re, sys
text = open(sys.argv[1], "rb").read().decode("utf-8", "replace")
iterations, rounds = int(sys.argv[2]), int(sys.argv[3])
def fail(why):
    print(f"FAIL: {why} (see {sys.argv[1]})", file=sys.stderr)
    for line in text.splitlines():
        if "MODEL_SWITCH_TEST" in line or "PANIC" in line:
            print(line, file=sys.stderr)
    sys.exit(1)
if "MODEL_SWITCH_TEST PASS" not in text:
    fail("no PASS")
rows = re.findall(r"MODEL_SWITCH_TEST iter=(\d+) model=(\S+) free=(\d+) .*?live=(\d+) live_baseline=(\d+) heap_lost=(\d+)", text)
if len(rows) != iterations:
    fail(f"{len(rows)} of {iterations} rounds")
refused = re.findall(r"MODEL_SWITCH_TEST refused iter=\d+ model=(\S+) reason=(.*)", text)
for name in ("c-unsupported.gguf", "d-oversized.gguf"):
    if sum(m == name for m, _ in refused) != rounds:
        fail(f"{name} was not refused {rounds} times")
if any(live != base or lost != "0" for _, _, _, live, base, lost in rows):
    fail("heap bytes left behind")
free = {}
for _, model, value, *_ in rows[4:]:
    free.setdefault(model, set()).add(int(value))
for model, values in sorted(free.items()):
    print(f"{model}: free heap after it, {len(values)} distinct value(s), spread {max(values) - min(values)} bytes")
words = "This phone cannot run a llamz model"
if any(words not in reason for m, reason in refused if m == "c-unsupported.gguf"):
    fail(f"c-unsupported.gguf was not refused with: {words}")
for name, reason in dict(refused).items():
    print(f"refused {name}: {reason.strip()}")
print(f"qemu-model-switch-f: PASS ({iterations} selections)")
PY
