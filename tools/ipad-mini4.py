#!/usr/bin/env python3
"""Talks to baremetal.llm on an iPad mini 4 over its USB serial port.

  ipad-mini4.py chat                 what it prints, and lines you type
  ipad-mini4.py log [SECONDS]        only what it prints
  ipad-mini4.py say TEXT [SECONDS]   one line, then what it prints
  ipad-mini4.py model FILE.gguf      sends a model
  ipad-mini4.py kernel IMAGE [ARGS]  starts another kernel, with new boot arguments
  ipad-mini4.py touch J97.mtprops    turns the touch screen on, with Apple's firmware
                                     from the iPad's own restore image
  ipad-mini4.py gpu FIRMWARE BORDER  turns the GPU on, with Apple's two files
                                     ("check" behind them compares it
                                     with the processor instead)
  ipad-mini4.py screen FILE.png      a picture of its screen
  ipad-mini4.py rescue               leaves a program that hangs; then send a kernel
  ipad-mini4.py restart              back to iPadOS

Everything goes to the iPad's memory; its storage is never written.
"""
import glob, os, plistlib, select, struct, sys, termios, time, tty, zlib

NAME = "BMLLM_IPAD"  # macOS writes the dash as an underscore
LINK = b"\x1e"


def port(wait=30):
    """Opens the port; macOS names it after the device's serial number."""
    end = time.time() + wait
    while time.time() < end:
        for path in glob.glob("/dev/cu.usbmodem*"):
            if NAME not in path.replace("-", "_"):
                continue
            try:
                fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            except OSError:
                continue
            tty.setraw(fd)
            return fd
        time.sleep(0.2)
    sys.exit("no iPad with baremetal.llm on USB")


def read(fd, seconds):
    if not select.select([fd], [], [], seconds)[0]:
        return b""
    try:
        data = os.read(fd, 65536)
    except BlockingIOError:
        return b""
    except OSError:
        data = b""
    if not data:
        raise EOFError
    return data


def write(fd, data):
    view = memoryview(data)
    while view:
        if not select.select([], [fd], [], 10)[1]:
            sys.exit("the iPad stopped reading")
        try:
            view = view[os.write(fd, view[:65536]):]
        except BlockingIOError:
            pass


def show(data):
    sys.stdout.buffer.write(data)
    sys.stdout.flush()


def until(fd, words, seconds):
    """Prints until one of `words` came; the text so far."""
    seen, end = b"", time.time() + seconds
    while time.time() < end:
        data = read(fd, 0.2)
        show(data)
        seen += data
        for word in words:
            # A whole line, so that numbers in it are complete.
            at = seen.rfind(word)
            if at >= 0 and b"\n" in seen[at:]:
                return seen[at:]
    return b""


def listen(fd, seconds):
    end = time.time() + seconds
    while time.time() < end:
        show(read(fd, 0.2))


def send(fd, kind, path, border=None):
    with open(path, "rb") as f:
        data = f.read()
    if kind == b"touch" and path.endswith(".mtprops"):
        data = next(v["Constructed Firmware"] for v in plistlib.loads(data).values()
                    if isinstance(v, dict) and "Constructed Firmware" in v)
    if border:
        with open(border, "rb") as f:
            data += f.read()
    # What is still in the port belongs to an earlier time.
    listen(fd, 0.5)
    write(fd, LINK + b"load %s %d %08x %s\n" % (
        kind, len(data), zlib.crc32(data), os.path.basename(path).encode()[:64]))
    answer = until(fd, [b"LOAD ready", b"LOAD refused"], 30)
    if b"ready" not in answer:
        sys.exit("the iPad did not take the file")
    start = time.time()
    write(fd, data)
    answer = until(fd, [b"LOAD ok", b"LOAD refused", b"LOAD stopped"], 120)
    if b"LOAD ok" not in answer:
        sys.exit("the file did not arrive")
    took = time.time() - start
    print("sent %d MiB in %.1f s" % (len(data) >> 20, took))


def screen(fd, path):
    """Rows of runs, `length:colour`; `=` for the row above once more."""
    listen(fd, 0.2)
    write(fd, LINK + b"screen\n")
    text, end = b"", time.time() + 60
    while b"PICTURE end" not in text:
        if time.time() > end:
            sys.exit("no picture came")
        text += read(fd, 0.2)
    rows = text[text.index(b"PICTURE "):text.index(b"PICTURE end")].split(b"\n")
    width, height, bits = map(int, rows[0].split()[1:4])
    raw, row = b"", b""
    for line in rows[1:height + 1]:
        if line != b"=":
            row = b""
            for run in line.split():
                n, c = (int(v, 16) for v in run.split(b":"))
                row += bytes(c >> (i * bits + bits - 8) & 255 for i in (2, 1, 0)) * n
        raw += b"\0" + row
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def chat(fd):
    print("(Ctrl-C ends this; the iPad goes on)")
    while True:
        ready = select.select([fd, sys.stdin], [], [])[0]
        if fd in ready:
            show(read(fd, 0))
        if sys.stdin in ready:
            line = sys.stdin.readline()
            if not line:
                return
            write(fd, line.encode())


def main(args):
    if not args or args[0] not in ("chat", "log", "say", "model", "kernel", "touch", "gpu", "screen", "restart", "rescue"):
        sys.exit(__doc__)
    if len(args) < 3 and args[0] == "gpu":
        sys.exit(__doc__)
    if len(args) < 2 and args[0] in ("say", "model", "kernel", "touch", "gpu", "screen"):
        sys.exit(__doc__)
    fd = port()
    try:
        if args[0] == "chat":
            chat(fd)
        elif args[0] == "log":
            listen(fd, float(args[1]) if len(args) > 1 else 1e9)
        elif args[0] == "say":
            write(fd, args[1].encode() + b"\n")
            listen(fd, float(args[2]) if len(args) > 2 else 30)
        elif args[0] == "model":
            send(fd, b"model", args[1])
        elif args[0] == "kernel":
            if len(args) > 2:
                write(fd, LINK + b"args " + args[2].encode() + b"\n")
                until(fd, [b"LOAD args"], 10)
            send(fd, b"kernel", args[1])
        elif args[0] == "screen":
            screen(fd, args[1])
        elif args[0] == "gpu":
            send(fd, b"gpucheck" if args[3:] == ["check"] else b"gpu", args[1], args[2])
            until(fd, [b"GPU ready", b"GPU failed"], 30)
        elif args[0] == "touch":
            send(fd, b"touch", args[1])
            until(fd, [b"TOUCH ready", b"TOUCH failed", b"TOUCH refused"], 10)
        else:
            write(fd, LINK + args[0].encode() + b"\n")
            listen(fd, 2)
    except EOFError:
        print("\n(the iPad left the port)")
    except KeyboardInterrupt:
        print()
    finally:
        try:
            termios.tcflush(fd, termios.TCIOFLUSH)
        except termios.error:
            pass
        os.close(fd)


if __name__ == "__main__":
    main(sys.argv[1:])
