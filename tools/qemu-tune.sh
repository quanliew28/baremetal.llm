#!/usr/bin/env bash
# Tuning while idle, on QEMU: experiments start when nothing happens, a key
# ends them before another token, the chat's replies are the same as without
# tuning, and the tuner's memory comes back.
#
# EMULATED (QEMU virt TCG; not physical hardware): its speeds mean nothing, and
# so does whichever plan this run picks. The temperature is SIMULATED.
# usage: tools/qemu-tune.sh
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

if ! command -v qemu-system-aarch64 >/dev/null 2>&1; then
    echo "SKIP: qemu-system-aarch64 not found"
    exit 0
fi
model="${BMLLM_MODEL_PATH:-models/stories15M-q4_0.gguf}"
if [ ! -f "$model" ]; then
    echo "SKIP: missing model $model"
    exit 0
fi
export BMLLM_MODEL_PATH="$model"

img=$(kernel/mkimage.sh --features embed-model,tune | tail -n 1)
work="$root/target/qemu-tune"
rm -rf "$work"
mkdir -p "$work"
cp "$img" "$work/kernel.img"

python3 - "$work" <<'PY'
import json, os, re, socket, subprocess, sys, tempfile, time

work = sys.argv[1]
QUIET_MS = 5000
PROMPT = "once upon a time"


class Boot:
    def __init__(self, name, quiet_ms):
        self.log = os.path.join(work, f"serial-{name}.log")
        qmp = os.path.join(tempfile.mkdtemp(prefix="bmllm-tune-"), "qmp")
        args = ("bmllm.mode=tui bmllm.thermal=allow-nosensor bmllm.history=ram "
                "bmllm.fb=768x1024 bmllm.tune=idle bmllm.tune.sim_temp=30000 "
                f"bmllm.tune.echo=1 bmllm.tune.quiet_ms={quiet_ms}")
        self.qemu = subprocess.Popen(
            ["qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76",
             "-smp", "4", "-m", "2G", "-display", "none", "-device", "ramfb",
             "-global", "virtio-mmio.force-legacy=false",
             "-device", "virtio-keyboard-device", "-device", "virtio-tablet-device",
             "-kernel", os.path.join(work, "kernel.img"), "-append", args,
             "-serial", f"file:{self.log}", "-qmp", f"unix:{qmp},server=on,wait=off",
             "-monitor", "none"],
            stdin=subprocess.DEVNULL)
        deadline = time.time() + 30
        while not os.path.exists(qmp):
            assert time.time() < deadline, "no QMP socket"
            time.sleep(0.05)
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(qmp)
        self.replies = self.sock.makefile("r")
        self.replies.readline()
        self.cmd("qmp_capabilities")

    def cmd(self, execute, arguments=None):
        msg = {"execute": execute, **({"arguments": arguments} if arguments else {})}
        self.sock.sendall(json.dumps(msg).encode() + b"\n")
        while True:
            reply = json.loads(self.replies.readline())
            assert "error" not in reply, reply
            if "return" in reply:
                return reply["return"]

    def lines(self):
        with open(self.log, errors="replace") as f:
            return [l.rstrip() for l in f]

    def wait(self, text, timeout=120, after=0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            found = [l for l in self.lines()[after:] if text in l]
            if found:
                return found[0]
            assert self.qemu.poll() is None, "QEMU exited"
            time.sleep(0.05)
        raise AssertionError(f"no line with {text!r}; see {self.log}")

    def events(self, events):
        self.cmd("input-send-event", {"events": events})

    def tap(self, x, y):
        self.events([
            {"type": "abs", "data": {"axis": "x", "value": x * 32768 // 768}},
            {"type": "abs", "data": {"axis": "y", "value": y * 32768 // 1024}},
            {"type": "btn", "data": {"down": True, "button": "touch"}}])
        time.sleep(0.05)
        self.events([{"type": "btn", "data": {"down": False, "button": "touch"}}])

    def key(self, qcode):
        for down in (True, False):
            self.events([{"type": "key", "data": {
                "down": down, "key": {"type": "qcode", "data": qcode}}}])
        time.sleep(0.05)

    def type(self, text):
        for ch in text:
            self.key({" ": "spc", "/": "slash"}.get(ch, ch))

    def open_chat(self):
        self.wait("TUI HOME RENDERED")
        x, y, w, h = map(int, self.wait("TUI HIT nav_chat ").split()[-4:])
        self.tap(x + w // 2, y + h // 2)
        self.wait("TUI screen=chat")

    def ask(self, text):
        mark = len(self.lines())
        self.type(text)
        self.key("ret")
        line = self.wait("TUNE chat_reply=", timeout=300, after=mark)
        return line.split("chat_reply=", 1)[1]

    def close(self):
        self.qemu.kill()
        self.qemu.wait()


def number(line, name):
    return int(re.search(rf"{name}=(\d+)", line).group(1))


# Without tuning: the quiet time is never reached.
boot = Boot("off", 10**9)
try:
    boot.open_chat()
    expected = boot.ask(PROMPT)
    assert not any("TUNE experiment" in l for l in boot.lines())
finally:
    boot.close()
assert expected.startswith("Some("), expected

boot = Boot("on", QUIET_MS)
try:
    boot.open_chat()
    boot.wait("TUNE experiment ", timeout=300)
    print("experiments started")

    # A key while an experiment runs.
    mark = len(boot.lines())
    sent = time.time()
    boot.key("a")
    paused = boot.wait("TUNE paused ", after=mark)
    boot.key("backspace")
    resumed = boot.wait("TUNE resume ", timeout=60, after=mark)
    waited = time.time() - sent
    assert number(paused, "tokens") == number(resumed, "tokens"), (paused, resumed)
    assert waited >= QUIET_MS / 1000, waited
    lines = boot.lines()
    between = lines[lines.index(paused, mark) + 1:lines.index(resumed, mark)]
    for line in between:
        if "BMLLM: TUNE" in line:
            assert re.search(r"TUNE (wait|memory after)", line), line
    print(f"paused and resumed at tokens={number(paused, 'tokens')} after {waited:.1f} s")

    # A chat in the middle of it: the same reply as without tuning.
    mark = len(boot.lines())
    reply = boot.ask(PROMPT)
    assert reply == expected, (reply, expected)
    print("reply during tuning is the same")

    boot.wait("TUNE result ", timeout=900)
    result = boot.wait("TUNE result ")
    boot.wait("TUNE kept=")
    print(result)
    for line in boot.lines():
        if "TUNE record " in line or "TUNE refused " in line:
            print(line)
    assert not any("TUNE refused " in l for l in boot.lines())

    # The session is freed: what was free before it is free after it.
    memory = [l for l in boot.lines() if "TUNE memory " in l]
    pairs = list(zip(memory[::2], memory[1::2]))
    assert pairs, memory
    for before, after in pairs:
        assert "before" in before and "after" in after, (before, after)
        lost = number(before, "free") - number(after, "free")
        assert abs(lost) < 64 * 1024, (before, after)
    lost = number(memory[0], "free") - number(memory[-1], "free")
    print(f"sessions={len(pairs)}; free memory first to last differs by {lost} bytes "
          "(the chat's own included)")

    # With whatever plan was chosen, a new chat replies the same.
    boot.type("/new")
    boot.key("ret")
    time.sleep(1)
    assert boot.ask(PROMPT) == expected
    print("reply after tuning is the same")

    boot.type("/tune off")
    mark = len(boot.lines())
    boot.key("ret")
    boot.wait("TUNE command=/tune off=true", after=mark)
    time.sleep(2 * QUIET_MS / 1000)
    assert not any("TUNE experiment" in l for l in boot.lines()[mark:])
finally:
    boot.close()
print("qemu-tune: PASS (EMULATED; speeds mean nothing)")
PY
