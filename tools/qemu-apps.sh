#!/usr/bin/env bash
# Boots the kernel image with the apps in QEMU, on a new FAT32 disk made for
# this run. By touch: opens the launcher, calculates, writes a note, stops the
# stopwatch, reads the monitor. Then restarts on the same disk and finds the
# note again, and once more without the switch, where there is no such command.
# QEMU only; its speed says nothing about a phone.
# Pictures and the serial logs go to target/qemu-apps/.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
command -v qemu-system-aarch64 >/dev/null || { echo "SKIP: qemu-system-aarch64 not found"; exit 0; }
export BMLLM_MODEL_PATH="${BMLLM_MODEL_PATH:-$root/models/stories15M-q4_0.gguf}"
[ -f "$BMLLM_MODEL_PATH" ] || { echo "SKIP: no model at $BMLLM_MODEL_PATH"; exit 0; }
img=$(kernel/mkimage.sh --features embed-model,apps | tail -n 1)
case "$img" in /*) ;; *) img="$root/$img" ;; esac
out="$root/target/qemu-apps"
mkdir -p "$out"
rm -f "$out"/*
tools/mkdisk.sh "$out/disk.raw" --size-mib 64 >/dev/null
python3 -I - "$img" "$out" <<'PY'
import json, os, re, socket, subprocess, sys, tempfile, threading, time

img, out = sys.argv[1:]
W, H = 540, 1200


class Boot:
    def __init__(self, name, args):
        self.name, self.log, self.seen = name, [], 0
        path = os.path.join(tempfile.mkdtemp(prefix="bmllm-apps-"), "qmp")
        self.qemu = subprocess.Popen(
            ["qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76", "-smp", "4",
             "-m", "2G", "-display", "none", "-device", "ramfb",
             "-global", "virtio-mmio.force-legacy=false",
             "-device", "virtio-keyboard-device", "-device", "virtio-tablet-device",
             "-drive", f"if=none,file={out}/disk.raw,format=raw,id=d0",
             "-device", "virtio-blk-device,drive=d0", "-kernel", img, "-append",
             f"bmllm.mode=tui bmllm.thermal=allow-nosensor bmllm.fb={W}x{H} {args}",
             "-serial", "stdio", "-monitor", "none", "-qmp", f"unix:{path},server=on,wait=off"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=self.read, daemon=True).start()
        while not os.path.exists(path):
            time.sleep(0.05)
        s = socket.socket(socket.AF_UNIX)
        s.connect(path)
        self.channel = s.makefile("rw")
        self.channel.readline()
        self.qmp("qmp_capabilities")

    def read(self):
        for line in self.qemu.stdout:
            self.log.append(line.decode("utf-8", "replace").rstrip())

    def wait_for(self, pattern, timeout=60):
        """The first new line that matches; earlier ones are used up."""
        end = time.time() + timeout
        while time.time() < end:
            while self.seen < len(self.log):
                self.seen += 1
                if m := re.search(pattern, self.log[self.seen - 1]):
                    return m
            if self.qemu.poll() is not None:
                break
            time.sleep(0.05)
        raise RuntimeError(f"{self.name}: no line matching {pattern!r}")

    def qmp(self, execute, **arguments):
        self.channel.write(json.dumps({"execute": execute, "arguments": arguments}) + "\n")
        self.channel.flush()
        while True:
            reply = json.loads(self.channel.readline())
            if "error" in reply:
                raise RuntimeError(f"{execute}: {reply['error']}")
            if "return" in reply:
                return

    def tap(self, x, y):
        at = lambda axis, v, size: {"type": "abs", "data": {"axis": axis, "value": int(v * 32768 / size)}}
        press = lambda down: {"type": "btn", "data": {"down": down, "button": "touch"}}
        self.qmp("input-send-event", events=[at("x", x, W), at("y", y, H), press(True)])
        time.sleep(0.12)
        self.qmp("input-send-event", events=[press(False)])
        time.sleep(0.25)

    def type(self, text):
        names = {"/": "slash", " ": "spc", "\n": "ret"}
        for c in text:
            keys = [{"type": "qcode", "data": names.get(c, c)}]
            self.qmp("send-key", keys=keys, **{"hold-time": 30})
            time.sleep(0.1)

    def targets(self):
        """What the guest last said can be touched."""
        ends = [i for i, l in enumerate(self.log) if "GUEST HITS " in l]
        if not ends:
            return {}
        n = int(self.log[ends[-1]].split()[-1])
        found = {}
        for line in [l for l in self.log[:ends[-1]] if "GUEST HIT " in l][-n:] if n else []:
            x, y, w, h, label = line.split("GUEST HIT ")[1].split(" ", 4)
            found[label] = (int(x) + int(w) / 2, int(y) + int(h) / 2)
        return found

    def see(self, label, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            if at := self.targets().get(label):
                return at
            time.sleep(0.05)
        raise RuntimeError(f"{self.name}: nothing called {label!r}; there are {list(self.targets())}")

    def press(self, *labels):
        for label in labels:
            self.tap(*self.see(label))

    def shot(self, name):
        time.sleep(0.5)
        self.qmp("screendump", filename=f"{out}/{self.name}-{name}.png", format="png")

    def chat(self):
        self.wait_for("TUI POWER")
        time.sleep(1)
        self.tap(W // 8, H - 40)
        self.wait_for("TUI screen=chat")

    def apps(self, name=""):
        self.type(f"/apps {name}\n")
        return int(self.wait_for(r"GUEST open heap_free=(\d+)").group(1))

    def close(self):
        """Leaves the app and the launcher."""
        for _ in range(3):
            if "Button:More" not in self.targets():
                self.press(next(l for l in self.targets() if l.startswith("Close:")))
        self.press(next(l for l in self.targets() if l.startswith("Close:")))
        print("  " + self.wait_for("GUEST (apps=.*)").group(1))
        return int(self.wait_for(r"GUEST closed heap_free=(\d+)").group(1))

    def end(self):
        with open(f"{out}/{self.name}-serial.log", "w") as f:
            f.write("\n".join(self.log))
        self.qemu.kill()
        self.qemu.wait()


def run(name, args, steps):
    boot = Boot(name, args)
    try:
        boot.chat()
        steps(boot)
        if any("PANIC" in l or "panicked" in l for l in boot.log):
            raise RuntimeError("the kernel panicked")
    except Exception as error:
        try:
            boot.shot("failed")
        except Exception:
            pass
        print(f"qemu-apps: FAIL: {error}", *boot.log[-25:], sep="\n")
        sys.exit(1)
    finally:
        boot.end()
    print(f"  {name}: ok")


def first(b):
    b.apps()
    b.see("Button:Calculator")
    b.shot("launcher")
    b.press("Button:Calculator", "Button:2", "Button:+", "Button:3", "Button:*", "Button:4", "Button:=")
    b.see("Item:2+3*4 = 14")
    b.shot("calculator")
    b.press("Menu:", "Button:Stopwatch", "Button:Start", "Button:Stop")
    b.see("Button:Start")
    b.shot("stopwatch")
    b.press("Menu:", "Button:Monitor", "Button:Measure now")
    b.shot("monitor")
    b.press("Menu:", "Button:Notes")
    b.press(next(l for l in b.targets() if l.startswith("Input:")))
    b.type("buy milk")
    b.press("Button:Add")
    b.see("Item:buy milk")
    b.shot("notes")
    b.close()
    # Opened and closed again and again, the heap stays.
    free = []
    for _ in range(4):
        b.apps("notes")
        b.see("Item:buy milk")
        free.append(b.close())
    print(f"  heap free after each closing: {free}")
    if free[1] - free[-1] > 4096:
        raise RuntimeError("the launcher keeps memory")


def again(b):
    b.apps("notes")
    b.see("Item:buy milk")
    b.shot("notes")
    b.close()


def without(b):
    b.type("/apps\n")
    time.sleep(2)
    if any("GUEST" in l for l in b.log):
        raise RuntimeError("the apps are there without the switch")


run("first", "bmllm.apps=on", first)
run("restarted", "bmllm.apps=on", again)
run("switched-off", "", without)
print("qemu-apps: PASS")
PY
