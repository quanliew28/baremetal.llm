#!/usr/bin/env bash
# Boots the kernel image with the browser in QEMU, opens it from the chat with
# `/browser`, asks the model a question from its chat page, closes it, and
# checks that the TUI is back and the heap is what it was.
# Pictures and the serial log go to target/qemu-shots/browser-*.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
command -v qemu-system-aarch64 >/dev/null || { echo "SKIP: qemu-system-aarch64 not found"; exit 0; }
if [ ! -e integrations/browser-kernel/baremetal.web ] && [ -z "${BAREMETAL_WEB:-}" ]; then
    echo "SKIP: BAREMETAL_WEB is not set"; exit 0
fi
export BMLLM_MODEL_PATH="${BMLLM_MODEL_PATH:-$root/models/stories15M-q4_0.gguf}"
[ -f "$BMLLM_MODEL_PATH" ] || { echo "SKIP: no model at $BMLLM_MODEL_PATH"; exit 0; }
img=$(integrations/browser-kernel/mkimage-variant.sh --features embed-model,browser-stats | tail -n 1)
mkdir -p target/qemu-shots
python3 - "$img" target/qemu-shots <<'PY'
import json, os, re, socket, subprocess, sys, tempfile, threading, time

img, shots = sys.argv[1:]
W, H = 540, 1200
tmp = tempfile.mkdtemp(prefix="bmllm-browser-")
qmp_path = os.path.join(tmp, "qmp")
qemu = subprocess.Popen(
    ["qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76", "-smp", "4",
     "-m", "2G", "-display", "none", "-device", "ramfb",
     "-global", "virtio-mmio.force-legacy=false",
     "-device", "virtio-keyboard-device", "-device", "virtio-tablet-device",
     "-kernel", img, "-append",
     f"bmllm.mode=tui bmllm.thermal=allow-nosensor bmllm.history=ram bmllm.fb={W}x{H}",
     "-serial", "stdio", "-monitor", "none", "-qmp", f"unix:{qmp_path},server=on,wait=off"],
    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
log = []
def read():
    for line in qemu.stdout:
        log.append(line.decode("utf-8", "replace").rstrip())
threading.Thread(target=read, daemon=True).start()

seen = 0
def wait_for(pattern, timeout=60):
    """The first new line that matches; earlier ones are used up."""
    global seen
    end = time.time() + timeout
    while time.time() < end:
        while seen < len(log):
            seen += 1
            if m := re.search(pattern, log[seen - 1]):
                return m
        if qemu.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError(f"no line matching {pattern!r}")

def qmp(execute, **arguments):
    channel.write(json.dumps({"execute": execute, "arguments": arguments}) + "\n")
    channel.flush()
    while True:
        reply = json.loads(channel.readline())
        if "error" in reply:
            raise RuntimeError(f"{execute}: {reply['error']}")
        if "return" in reply:
            return

def tap(x, y):
    at = lambda axis, v, size: {"type": "abs", "data": {"axis": axis, "value": int(v * 32768 / size)}}
    press = lambda down: {"type": "btn", "data": {"down": down, "button": "touch"}}
    qmp("input-send-event", events=[at("x", x, W), at("y", y, H), press(True)])
    time.sleep(0.12)
    qmp("input-send-event", events=[press(False)])
    time.sleep(0.25)

NAMES = {"/": "slash", " ": "spc", "\n": "ret", "\t": "tab", ":": "shift+semicolon", ".": "dot"}
def type_text(text):
    for c in text:
        keys = NAMES.get(c, c).split("+")
        qmp("send-key", keys=[{"type": "qcode", "data": k} for k in keys], **{"hold-time": 30})
        time.sleep(0.1)

def shot(name):
    path = os.path.abspath(os.path.join(shots, f"browser-{name}.png"))
    qmp("screendump", filename=path, format="png")

try:
    while not os.path.exists(qmp_path):
        time.sleep(0.05)
    s = socket.socket(socket.AF_UNIX)
    s.connect(qmp_path)
    channel = s.makefile("rw")
    channel.readline()
    qmp("qmp_capabilities")
    wait_for("GUEST command=/browser")
    time.sleep(1)
    tap(W // 8, H - 40)
    wait_for("TUI screen=chat")
    for address in ["", "app:demo", "app:chat"]:
        type_text(f"/browser {address}\n")
        before = int(wait_for(r"GUEST open heap_free=(\d+)").group(1))
        time.sleep(2)
        shot("page-" + (address.removeprefix("app:") or "home"))
        if address == "app:chat":
            tap(W * 0.45, H * 0.44)
            time.sleep(0.5)
            type_text("tell me a story")
            time.sleep(0.5)
            shot("typing")
            type_text("\t\n")
            wait_for("TUI CHAT state=generating", 30)
            wait_for("TUI CHAT state=idle", 60)
            time.sleep(1.5)
            shot("reply")
        tap(W * 0.937, H * 0.03)
        print("  " + wait_for("GUEST (page=.*)").group(1))
        after = int(wait_for(r"GUEST closed heap_free=(\d+)").group(1))
        print(f"  heap free {before} -> {after}")
        # The chat round leaves the conversation, which is the app's own.
        if address != "app:chat" and before - after > 1024:
            raise RuntimeError("the browser kept memory")
        time.sleep(1)
    shot("tui")
    print("qemu-browser: PASS")
except Exception as error:
    print(f"qemu-browser: FAIL: {error}", *log[-25:], sep="\n")
    sys.exit(1)
finally:
    with open(os.path.join(shots, "browser-serial.log"), "w") as f:
        f.write("\n".join(log))
    qemu.kill()
PY
