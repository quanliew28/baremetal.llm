#!/usr/bin/env python3
"""Several devices, one AI: an iPad mini 4, an Android phone and this Mac.

  devices.py check  [MODEL]                 each device: link, heat, speed
  devices.py ask    MODEL [QUESTION ...]    shares questions (or lines of the
                                            input): each device has the whole model
  devices.py split  MODEL [QUESTION ...]    one model in parts: each device has
                                            some layers
  devices.py clean                          deletes what is on the phone

The Mac only carries messages unless `--mac-helps` is given. Everything goes
over USB. On the iPad all is in memory; on the phone in one folder that
`clean` deletes. `--devices ipad,metal` starts the phone without Android, from
memory only. See README.md.
"""
import argparse
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import threading
import time

import split as cutter
import wire
from wire import Gone, Refused

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "/data/local/tmp/bmllm-devices"
HOT, COOL = 80_000, 70_000  # thousandths of a degree
LOW = 3500  # millivolts
BATCH = 16


def say(text):
    print(text, file=sys.stderr, flush=True)


class Phone:
    name = "phone"

    def __init__(self, options):
        self.adb = ["adb"] + (["-s", options.serial] if options.serial else [])
        self.binary = options.phone_worker

    def shell(self, *words):
        return subprocess.run([*self.adb, "shell", *words], check=True, capture_output=True, text=True).stdout

    def push(self, path):
        to = f"{FOLDER}/{path.name}"
        size = self.shell(f"stat -c %s {to} 2>/dev/null || true").strip()
        if size != str(path.stat().st_size) or path == self.binary:
            subprocess.run([*self.adb, "push", str(path), to], check=True, capture_output=True)
        return to

    def start(self, model, context):
        self.shell(f"mkdir -p {FOLDER}")
        worker, file = self.push(self.binary), self.push(model)
        self.shell(f"chmod 755 {worker}")
        return wire.program(self.name, [*self.adb, "shell", "-T", worker, file, str(context), "4"])

    def clean(self):
        self.shell(f"rm -r {FOLDER} 2>/dev/null || true")


class Metal:
    """The phone without Android: our kernel, started from memory, and then the model.

    Nothing is written to the phone; it is back in Android after a restart."""
    name = "phone"

    def __init__(self, options):
        self.serial, self.image = options.serial, options.phone_kernel
        self.has = None

    def start(self, model, context):
        want = (model, model.stat().st_mtime, context)
        if self.has == want:
            return wire.phone(5)
        self.leave()
        # It checks the image and that the phone is one, and only ever starts from memory.
        # The port is opened here, so it must not wait for one.
        env = dict(os.environ, ALIOTH_PORT_GLOB="/dev/none*", ALIOTH_RUN_PORT_WAIT_S="1")
        serial = ["--serial", self.serial] if self.serial else []
        run = subprocess.run([str(ROOT / "tools/alioth-run.sh"), str(self.image), "--hold", *serial],
                             capture_output=True, text=True, env=env)
        if run.returncode:
            raise Gone(f"{self.name}: did not start: {(run.stderr or run.stdout).strip()[-300:]}")
        worker = wire.phone(60)
        self.has = want
        worker.load(model)
        room = worker.info(60)["ctx"]
        if context > room:
            raise Refused(f"{self.name}: its kernel was built for a context of {room}")
        return worker

    def leave(self):
        """Back to Android."""
        if self.has:
            self.has = None
            worker = wire.phone(5)
            worker.send(wire.RESTART)
            time.sleep(0.5)
            worker.close()


class Mac:
    name = "Mac"

    def __init__(self, options):
        self.binary = options.mac_worker

    def start(self, model, context):
        return wire.program(self.name, [str(self.binary), str(model), str(context), "4"])


class IPad:
    name = "iPad"

    def __init__(self, options):
        self.kernel = options.ipad_kernel
        self.has = None

    def start(self, model, context):
        """The kernel keeps one model until it is started again, so that comes first."""
        want = (model, model.stat().st_mtime, context)
        if self.has != want:
            tool = [sys.executable, str(wire.TOOLS / "ipad-mini4.py")]
            quiet = {"check": True, "stdout": subprocess.DEVNULL, "timeout": 200}
            args = f"bmllm.mode=work bmllm.thermal=allow-nosensor bmllm.ctx={context} bmllm.beside=off"
            try:
                subprocess.run([*tool, "kernel", str(self.kernel), args], **quiet)
                time.sleep(4)
                subprocess.run([*tool, "model", str(model)], **quiet)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                raise Gone("iPad: did not take the kernel and the model") from None
            self.has = want
        return wire.ipad()


def start(devices, models, context):
    """Workers for `models`, one for each device, started side by side."""
    workers = [None] * len(devices)

    def one(i):
        try:
            worker = devices[i].start(models[i], context)
            worker.facts = worker.info(120)
            worker.rewind()
            if 0 < worker.facts.get("battery_mv", 0) < LOW:
                say(f"{worker.name}: the battery is low ({worker.facts['battery_mv'] / 1000:.2f} V); "
                    "it may switch off under load. Charge it in iPadOS first")
            workers[i] = worker
        except (Gone, Refused, OSError, subprocess.SubprocessError, SystemExit) as error:
            say(f"{devices[i].name}: not used: {error}")

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(devices))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return workers


# ---- A: whole models, shared questions ----


class Pool:
    """Hands out questions. A slow device gets none at the end that the others would finish sooner."""

    def __init__(self, workers, questions, most):
        self.questions, self.most = questions, most
        self.waiting = list(range(len(questions)))
        self.answers = [None] * len(questions)
        self.lock = threading.Condition()
        self.rate = {w.name: 0.0 for w in workers}
        self.busy = {}
        self.gone = {}
        self.stats = {w.name: dict(questions=0, tokens=0, seconds=0.0, hottest=0) for w in workers}
        self.workers = workers

    def should_take(self, name):
        """Whether `name` would be done before the others had done all that is left."""
        mine = self.rate[name]
        others = [r for n, r in self.rate.items() if n != name and n not in self.gone]
        if not others or not mine or not all(others):
            return True
        now = time.monotonic()
        left = len(self.waiting) * self.most
        for other, begin in self.busy.items():
            left += max(0, self.most - self.rate[other] * (now - begin))
        return self.most / mine <= left / sum(others)

    def next(self, name):
        with self.lock:
            while True:
                if self.waiting and self.should_take(name):
                    self.busy[name] = time.monotonic()
                    return self.waiting.pop(0)
                if not self.waiting and not self.busy:
                    return None
                # Another may still drop out and give its question back.
                self.lock.wait(0.5)

    def serve(self, worker):
        name, stats = worker.name, self.stats[worker.name]
        index = None
        try:
            while True:
                heat = worker.info().get("temp_mc", 0)
                stats["hottest"] = max(stats["hottest"], heat)
                while heat >= HOT:
                    say(f"{name}: {heat / 1000:.0f} °C, rests")
                    while heat > COOL:
                        time.sleep(2)
                        heat = worker.info().get("temp_mc", 0)
                index = self.next(name)
                if index is None:
                    return
                begin = time.monotonic()
                *parts, end = worker.ask(self.most, self.questions[index])
                took = time.monotonic() - begin
                rate = end["tokens"] / took
                with self.lock:
                    self.answers[index] = (name, b"".join(parts).decode("utf-8", "replace"), end)
                    self.rate[name] = (self.rate[name] + rate) / 2 if self.rate[name] else rate
                    stats["questions"] += 1
                    stats["tokens"] += end["tokens"]
                    stats["seconds"] += took
                    index = None
                    del self.busy[name]
                    self.lock.notify_all()
        except (Gone, Refused) as error:
            with self.lock:
                self.busy.pop(name, None)
                if index is not None:
                    self.waiting.insert(0, index)
                self.lock.notify_all()
            again = isinstance(error, Gone) and wire.reach(worker)
            if again:
                say(f"{error}; it is back")
                self.workers[self.workers.index(worker)] = again
                return self.serve(again)
            say(f"{error}; the others go on")
            with self.lock:
                self.gone[name] = str(error)
                self.lock.notify_all()

    def run(self):
        begin = time.monotonic()
        threads = [threading.Thread(target=self.serve, args=(w,)) for w in self.workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return time.monotonic() - begin


def ask(devices, options, questions):
    model = Path(options.model)
    workers = [w for w in start(devices, [model] * len(devices), options.context) if w]
    if not workers:
        sys.exit("no device answers")
    pool = Pool(workers, questions, options.tokens)
    took = pool.run()
    for question, answer in zip(questions, pool.answers):
        print(f"\n> {question}")
        print(f"[{answer[0]}] {answer[1].strip()}" if answer else "(no device was left for this)")
    total = sum(s["tokens"] for s in pool.stats.values())
    say(f"\n{total} tokens in {took:.1f} s: {total / took:.1f} a second together")
    for name, s in pool.stats.items():
        heat = f", up to {s['hottest'] / 1000:.0f} °C" if s["hottest"] else ""
        say(f"  {name}: {s['questions']} questions, {100 * s['tokens'] / max(total, 1):.0f}% of the words, "
            f"{s['tokens'] / max(s['seconds'], 1e-9):.1f} a second{heat}"
            + (f", dropped out ({pool.gone[name]})" if name in pool.gone else ""))
    for w in pool.workers:
        w.close()
    return pool, took


# ---- B: one model in parts ----


class Chain:
    """Parts of one model, in order. Knows all tokens so far, so that a part can start again elsewhere."""

    def __init__(self, devices, parts, context, spare=()):
        self.devices, self.parts, self.context = list(devices), parts, context
        self.spare = list(spare)
        self.workers = start(self.devices, parts, context)
        self.history = []
        self.times = {}
        self.check = 0
        self.mend()

    def mend(self):
        """Finds another device for each part that has none, and begins anew."""
        for i, worker in enumerate(self.workers):
            while worker is None:
                if not self.spare:
                    raise Gone("a part of the model has no device left")
                device = self.spare.pop(0)
                say(f"{device.name} takes over part {i + 1}")
                self.devices[i] = device
                worker, = start([device], [self.parts[i]], self.context)
            self.workers[i] = worker

    def pieces(self, tokens, position):
        """Runs `tokens`; chunks overlap: each device begins the next while the one behind it is busy."""
        chunks = [tokens[i:i + BATCH] for i in range(0, len(tokens), BATCH)]
        count = len(self.workers)
        results = [[None] * len(chunks) for _ in range(count)]
        errors = []
        ready = [threading.Semaphore(0) for _ in range(count)]

        def stage(i):
            worker, last = self.workers[i], i == count - 1
            try:
                at = position
                for c, chunk in enumerate(chunks):
                    if i:
                        ready[i].acquire()
                        if errors:
                            return
                        data = results[i - 1][c]
                    else:
                        data = struct.pack(f"<{len(chunk)}I", *chunk)
                    begin = time.monotonic()
                    worker.start_step(at, len(chunk), data, int(i > 0), int(last))
                    results[i][c], us = worker.end_step(at, last)
                    spent = self.times.setdefault(worker.name, [0, 0, 0.0])
                    spent[0] += 1
                    spent[1] += us
                    spent[2] += time.monotonic() - begin
                    at += len(chunk)
                    if not last:
                        ready[i + 1].release()
            except (Gone, Refused) as error:
                errors.append((i, error))
                if not last:
                    ready[i + 1].release(len(chunks))

        if len(chunks) == 1:
            for i in range(count):
                ready[i].release()
                stage(i)
                if errors:
                    break
        else:
            threads = [threading.Thread(target=stage, args=(i,)) for i in range(count)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        if errors:
            raise Lost(errors)
        return results[-1][-1]

    def run(self, tokens):
        """The likeliest token after `tokens`, a checksum of its logits, and whether the reply ends."""
        self.history += tokens
        todo, position = tokens, len(self.history) - len(tokens)
        while True:
            try:
                answer = self.pieces(todo, position)
                self.check = answer[1]
                return answer
            except Lost as lost:
                for i, error in lost.errors:
                    if isinstance(error, Gone):
                        self.lose(i, error)
                    else:
                        say(str(error))
                        time.sleep(5)
                self.rewind()
                todo, position = self.history, 0

    def lose(self, i, error):
        """Part `i` goes on with the same device if only its link broke, or with another."""
        say(str(error))
        again = wire.reach(self.workers[i])
        if again:
            say(f"{again.name}: it is back")
        else:
            self.workers[i].close()
        self.workers[i] = again
        self.mend()

    def call(self, i, request):
        """A request that needs nothing of the conversation."""
        while True:
            try:
                return request(self.workers[i])
            except Gone as error:
                self.lose(i, error)

    def rewind(self):
        for i in range(len(self.workers)):
            self.call(i, lambda worker: worker.rewind())

    def reply(self, question, most):
        self.history = []
        self.rewind()
        prompt = self.call(0, lambda worker: worker.tokens(question))
        begin = time.monotonic()
        token, _, ends = self.run(prompt)
        read = time.monotonic() - begin
        out, checks = [], [self.check]
        begin = time.monotonic()
        while not ends and len(out) < most:
            out.append(token)
            if len(out) == most or len(self.history) >= self.context - 1:
                break
            token, _, ends = self.run([token])
            checks.append(self.check)
        return dict(tokens=out, checks=checks, prompt=len(prompt), read=read,
                    write=time.monotonic() - begin,
                    text=self.call(0, lambda worker: worker.text(out)).decode("utf-8", "replace"))

    def close(self):
        for worker in self.workers:
            if worker:
                worker.close()


class Lost(Exception):
    def __init__(self, errors):
        super().__init__(str(errors))
        self.errors = errors


def parts_of(options, count):
    model = Path(options.model)
    _, _, layers, period = cutter.look(model)
    cuts = options.cut or [max(period, layers * (i + 1) // count // period * period) for i in range(count - 1)]
    if len(cuts) != count - 1:
        sys.exit(f"{count} devices need {count - 1} cuts")
    return cutter.split(model, options.parts, cuts), [0, *cuts, layers]


def split(devices, options, questions):
    parts, ends = parts_of(options, len(devices))
    spare = [d for d in (Mac(options),) if options.mac_helps and d.name not in [x.name for x in devices]]
    chain = Chain(devices, parts, options.context, spare)
    for i, device in enumerate(chain.devices):
        say(f"{device.name}: layers {ends[i] + 1} to {ends[i + 1]}, {parts[i].stat().st_size >> 20} MB")
    replies = []
    for question in questions:
        r = chain.reply(question, options.tokens)
        replies.append(r)
        print(f"\n> {question}\n{r['text'].strip()}")
        n = len(r["tokens"])
        say(f"\n{r['prompt']} tokens read in {r['read']:.2f} s ({r['prompt'] / r['read']:.1f} a second), "
            f"{n} written at {(n - 1) / max(r['write'], 1e-9):.1f} a second")
    for name, (steps, us, seconds) in chain.times.items():
        say(f"  {name}: {us / steps / 1000:.1f} ms a step, and {(seconds * 1e6 - us) / steps / 1000:.1f} ms on the way")
    chain.close()
    return replies


def check(devices, options):
    model = Path(options.model)
    for device, worker in zip(devices, start(devices, [model] * len(devices), options.context)):
        if not worker:
            continue
        facts = worker.facts
        heat = f", {facts['temp_mc'] / 1000:.0f} °C" if "temp_mc" in facts else ""
        print(f"{device.name}: {facts['name']}, {facts['layers']} layers{heat}")
        for size in (16, 4096, 65536):
            data, times = os.urandom(size), []
            for _ in range(20 if size > 9999 else 100):
                begin = time.perf_counter()
                if worker.call(wire.ECHO, data) != data:
                    raise Gone(f"{device.name}: bytes changed on the way")
                times.append(1000 * (time.perf_counter() - begin))
            print(f"  {size:6} bytes there and back: {statistics.median(times):.2f} ms")
        *_, end = worker.ask(options.tokens, "Write a short story about a lighthouse.")
        print(f"  reads {1e6 * end['prompt'] / end['read_us']:.1f} and writes "
              f"{1e6 * (end['tokens'] - 1) / max(end['write_us'], 1):.1f} tokens a second")
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "ask", "split", "clean"))
    p.add_argument("model", nargs="?", default=str(ROOT / "models/smollm2-135m-instruct-q4_0.gguf"))
    p.add_argument("questions", nargs="*", metavar="QUESTION")
    p.add_argument("--devices", default="ipad,phone", help="in this order (default: ipad,phone)")
    p.add_argument("--mac-helps", action="store_true", help="the Mac answers too, or takes over for a lost device")
    p.add_argument("--tokens", type=int, default=100, help="longest reply")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--cut", type=lambda v: [int(x) for x in v.split(",")],
                   help="split: layers before each device but the first, as 8 or 8,16")
    p.add_argument("--parts", type=Path, default=ROOT / "target/devices", help="where a split model's files go")
    p.add_argument("--serial", help="the phone, if adb sees several")
    p.add_argument("--mac-worker", type=Path, default=ROOT / "target/release/bmllm-worker")
    p.add_argument("--phone-worker", type=Path,
                   default=ROOT / "target/aarch64-linux-android/release/bmllm-worker")
    p.add_argument("--phone-kernel", type=Path, default=ROOT / "target/alioth/work.img",
                   help="metal: the boot image, see README.md")
    p.add_argument("--ipad-kernel", type=Path, default=ROOT / "target/ipad-mini4/images/work.img")
    options = p.parse_intermixed_args()
    if options.what == "clean":
        return Phone(options).clean()
    kinds = {"ipad": IPad, "phone": Phone, "metal": Metal, "mac": Mac}
    names = options.devices.split(",")
    if set(names) - set(kinds) or len(set(names)) != len(names) or {"phone", "metal"} <= set(names):
        p.error("--devices takes ipad, mac and either phone or metal, each once")
    if options.mac_helps and options.what != "split" and "mac" not in names:
        names.append("mac")
    devices = [kinds[n](options) for n in names]
    questions = []
    if options.what != "check":
        questions = options.questions or [line.strip() for line in sys.stdin if line.strip()]
        if not questions:
            p.error("no question")
    try:
        if options.what == "check":
            check(devices, options)
        else:
            {"ask": ask, "split": split}[options.what](devices, options, questions)
    finally:
        for device in devices:
            if isinstance(device, Metal):
                device.leave()


if __name__ == "__main__":
    try:
        main()
    except (Gone, Refused, cutter.gg.Bad) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
