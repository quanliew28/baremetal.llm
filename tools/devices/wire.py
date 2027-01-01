"""Frames to and from a worker (crates/device-worker), over a program's pipe or the iPad's port."""
import importlib.util
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import time
import zlib

MARK = b"BMWK"
INFO, REWIND, ASK, PART, TOKENS, TEXT, STEP, ECHO, RESTART, MODEL, ERROR = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255
TOOLS = Path(__file__).resolve().parents[1]


class Gone(Exception):
    """The device does not answer any more."""


class Refused(Exception):
    """The device answered that it cannot."""


def tool(file):
    spec = importlib.util.spec_from_file_location(file.replace("-", "_"), TOOLS / f"{file}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(kind, payload=b""):
    body = struct.pack("<B3xI", kind, len(payload)) + payload
    frame = MARK + body + struct.pack("<I", zlib.crc32(body))
    return frame.replace(b"\x1d", b"\x1d\x3d").replace(b"\x1e", b"\x1d\x3e")


class Worker:
    def __init__(self, name, read_fd, write_fd, close=lambda: None):
        self.name, self.read_fd, self.write_fd = name, read_fd, write_fd
        self.again = None  # how to reach it after its cable was out; it keeps its model
        self.breaks = 0
        self.close, self.buffer, self.half, self.log = close, b"", b"", b""
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)

    def send(self, kind, payload=b""):
        view = memoryview(pack(kind, payload))
        while view:
            if not select.select([], [self.write_fd], [], 20)[1]:
                raise Gone(f"{self.name}: stopped reading")
            try:
                view = view[os.write(self.write_fd, view[:65536]):]
            except BlockingIOError:
                pass
            except OSError:
                raise Gone(f"{self.name}: unplugged or ended") from None

    def more(self, end):
        left = end - time.monotonic()
        if left <= 0 or not select.select([self.read_fd], [], [], left)[0]:
            raise Gone(f"{self.name}: no answer")
        try:
            data = os.read(self.read_fd, 1 << 18)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            raise Gone(f"{self.name}: unplugged or ended")
        data = self.half + data
        self.half = b"\x1d" if len(data) - len(data.rstrip(b"\x1d")) & 1 else b""
        data = data[:len(data) - len(self.half)]
        self.buffer += re.sub(rb"\x1d(.)", lambda m: bytes([m[1][0] ^ 0x20]), data, flags=re.S)

    def receive(self, timeout=60):
        """The next frame's kind and payload."""
        end = time.monotonic() + timeout
        while True:
            at = self.buffer.find(MARK)
            if at < 0:
                keep = len(self.buffer) - 3
                if keep > 0:
                    self.log, self.buffer = (self.log + self.buffer[:keep])[-65536:], self.buffer[keep:]
            else:
                self.log, self.buffer = (self.log + self.buffer[:at])[-65536:], self.buffer[at:]
                if len(self.buffer) >= 12:
                    kind, size = struct.unpack_from("<B3xI", self.buffer, 4)
                    if size > 1 << 20:
                        raise Gone(f"{self.name}: a damaged frame")
                    if len(self.buffer) >= size + 16:
                        body = self.buffer[4:12 + size]
                        crc, = struct.unpack_from("<I", self.buffer, 12 + size)
                        self.buffer = self.buffer[size + 16:]
                        if crc != zlib.crc32(body):
                            raise Gone(f"{self.name}: a damaged frame")
                        if kind == ERROR:
                            raise Refused(f"{self.name}: " + body[8:].decode("utf-8", "replace"))
                        return kind, body[8:]
            self.more(end)

    def call(self, kind, payload=b"", timeout=60):
        self.send(kind, payload)
        got, answer = self.receive(timeout)
        if got != kind:
            raise Gone(f"{self.name}: answered something else")
        return answer

    def info(self, timeout=60):
        text = self.call(INFO, timeout=timeout).decode("utf-8", "replace")
        words, _, name = text.partition(" name=")
        info = {k: int(v) if re.fullmatch(r"-?\d+", v) else v
                for k, v in (w.split("=", 1) for w in words.split())}
        return dict(info, name=name)

    def rewind(self, keep=0):
        self.call(REWIND, struct.pack("<I", keep))

    def load(self, path):
        """Gives a device that waits for it its model. Two pieces are on the way at a time."""
        size, piece, there = path.stat().st_size, 48 << 10, 0
        self.call(MODEL, struct.pack("<I", size))
        with open(path, "rb") as file:
            self.send(MODEL, file.read(piece))
            while there < size:
                if data := file.read(piece):
                    self.send(MODEL, data)
                kind, answer = self.receive(20)
                last, there = there, struct.unpack("<I", answer)[0]
                if kind != MODEL or there != min(last + piece, size):
                    raise Gone(f"{self.name}: lost a piece of the model")

    def tokens(self, text):
        raw = self.call(TOKENS, text.encode())
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))

    def text(self, tokens):
        return self.call(TEXT, struct.pack(f"<{len(tokens)}I", *tokens))

    def start_step(self, position, count, data, rows, last):
        self.send(STEP, struct.pack("<4I", position, count, rows, last) + data)

    def end_step(self, position, last, timeout=60):
        """What the step gave (rows, or token, checksum, whether the reply ends) and its microseconds."""
        kind, raw = self.receive(timeout)
        at, _, us = struct.unpack_from("<3I", raw)
        if kind != STEP or at != position:
            raise Gone(f"{self.name}: answered something else")
        return (struct.unpack_from("<3I", raw, 12) if last else raw[12:]), us

    def ask(self, most, question, timeout=60):
        """Parts of the reply as they come, then a dictionary."""
        self.send(ASK, struct.pack("<I", most) + question.encode())
        while True:
            kind, raw = self.receive(timeout)
            if kind == PART:
                yield raw
            elif kind == ASK:
                yield {k: int(v) if v.isdigit() else v
                       for k, v in (w.split("=", 1) for w in raw.decode().split())}
                return
            else:
                raise Gone(f"{self.name}: answered something else")


def reach(worker):
    """The same device again if only its link broke, or `None`."""
    if not worker.again or worker.breaks == 5:
        return None
    worker.close()
    worker.close = lambda: None
    try:
        again = worker.again()
    except (Gone, OSError, SystemExit):
        return None
    again.breaks = worker.breaks + 1
    return again


def program(name, command):
    """A worker that is a program: here, or on a phone through adb."""
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def close():
        p.stdin.close()
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()

    return Worker(name, p.stdout.fileno(), p.stdin.fileno(), close)


def ipad():
    return kernel("iPad", tool("ipad-mini4").port)


def phone(wait):
    """The worker of a phone that runs our kernel."""
    link = tool("alioth_link")
    try:
        return kernel("phone", lambda seconds: link.open_port(wait=min(seconds, wait)), wait)
    except link.NoPort as error:
        raise Gone(f"phone: {error}") from None


def kernel(name, port, wait=20, timeout=40):
    """A worker that is our kernel, at a serial port. It may still be preparing its model."""
    fd = port(wait)
    worker = Worker(name, fd, fd, lambda: os.close(fd))
    worker.again = lambda: kernel(name, port, 5)
    end = time.monotonic() + timeout
    os.write(fd, b"\x1d\x1d")  # the last host may have left within a message
    while True:
        try:
            worker.info(1)
            break
        except Gone:
            if time.monotonic() > end:
                raise
    # Answers to the questions before that one.
    while select.select([fd], [], [], 0.3)[0]:
        worker.more(time.monotonic() + 1)
    worker.buffer = b""
    return worker
