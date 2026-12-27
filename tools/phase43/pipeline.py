"""Split a dense Llama GGUF and run two ordered stages on token IDs."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import shutil
import signal
import re
import struct
import subprocess
import sys
import tempfile
import shard_cache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/phase26"))
import truncate_gguf as gg

BINARY = ROOT / "target/release/examples/shard"


def split(path, directory, cut):
    with path.open("rb") as source:
        version, kv, tensors, start, align = gg.read_header(source, path.stat().st_size)
        if gg.value(kv, "general.architecture", gg.STRING) != gg.pack_string("llama"):
            raise gg.Bad("expected dense llama")
        count = struct.unpack("<I", gg.value(kv, "llama.block_count", gg.UINT32))[0]
        if cut is None:
            cut = count // 2
        if not 0 < cut < count <= 1024 or align > 65536:
            raise gg.Bad("invalid split or alignment")
        layers = {gg.layer_of(t[0]) for t in tensors}
        if layers - {None} != set(range(count)):
            raise gg.Bad("non-contiguous layers")
        paths = []
        for lo, hi in ((0, cut), (cut, count)):
            selected = []
            for name, *rest in tensors:
                layer = gg.layer_of(name)
                if layer is not None:
                    if not lo <= layer < hi:
                        continue
                    name = f"blk.{layer - lo}." + name.split(".", 2)[2]
                selected.append((name, *rest))
            metadata = [(k, t, struct.pack("<I", hi - lo) if k == "llama.block_count" else raw)
                        for k, t, raw in kv]
            dest = directory / f"{lo}-{hi}.gguf"
            gg.write(source, start, version, metadata, selected, align, str(dest))
            paths.append(dest)
        return paths


TIMEOUT = 60


class TransportError(RuntimeError):
    pass


@contextmanager
def deadline():
    """Bound one blocking operation in the POSIX coordinator main thread."""
    def expired(*_):
        raise TransportError("worker deadline expired")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@contextmanager
def stage(mode, path, host=None):
    # Stream the exact partition into the worker. No persistent remote files.
    command = [str(BINARY), mode, "-"]
    if isinstance(host, tuple):
        serial, binary = host
        command = ["adb", "-s", serial, "shell", "-T", binary, mode, "-"]
    elif host:
        command = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
                   "--", host, "shard", mode, "-"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            with deadline():
                proc.stdin.write(struct.pack("<Q", path.stat().st_size))
                with path.open("rb") as f:
                    shutil.copyfileobj(f, proc.stdin)
                proc.stdin.flush()
            yield proc
            with deadline():
                proc.stdin.write(struct.pack("<I", 0xffffffff))
                proc.stdin.flush()
                if proc.wait(timeout=10):
                    raise RuntimeError("worker failed")
        finally:
            if proc.poll() is None:
                proc.kill()


@deadline()
def step(proc, pos, payload):
    proc.stdin.write(struct.pack("<I", pos) + payload)
    proc.stdin.flush()
    header = proc.stdout.read(8)
    if len(header) != 8:
        raise TransportError("worker disconnected")
    index, size = struct.unpack("<II", header)
    if index != pos or not 1 <= size <= 1 << 20:
        raise RuntimeError("invalid worker frame")
    data = proc.stdout.read(4 * size)
    if len(data) != 4 * size:
        raise TransportError("truncated frame")
    return data


def shared_prefix(cached, prompt):
    # Replay the final prompt token if a complete hit needs fresh logits.
    for i, (a, b) in enumerate(zip(cached, prompt[:-1])):
        if a != b:
            return i
    return min(len(cached), len(prompt) - 1)


@deadline()
def rewind(workers, old, keep):
    if not 0 <= keep <= old <= 256:
        raise RuntimeError("invalid cache cursor")
    cursor = struct.pack("<II", old, keep)
    for proc in workers:
        proc.stdin.write(struct.pack("<I", 0xfffffffe) + cursor)
        proc.stdin.flush()
    for proc in workers:
        ack = proc.stdout.read(8)
        if len(ack) < 8:
            raise TransportError("worker disconnected during rewind")
        if ack != cursor:
            raise RuntimeError("cache acknowledgement failed")


@deadline()
def snapshot(proc, pos):
    proc.stdin.write(struct.pack("<I", 0xfffffffd))
    proc.stdin.flush()
    header = proc.stdout.read(8)
    if len(header) != 8:
        raise TransportError("snapshot disconnected")
    cursor, words = struct.unpack("<II", header)
    if cursor != pos or not 1 <= words <= shard_cache.MAX_WORDS:
        raise RuntimeError("invalid snapshot frame")
    data = proc.stdout.read(words * 4)
    if len(data) != words * 4:
        raise TransportError("short snapshot")
    return data


@deadline()
def restore(proc, pos, data):
    header = struct.pack("<II", pos, len(data) // 4)
    proc.stdin.write(struct.pack("<I", 0xfffffffc) + header)
    proc.stdin.write(data)
    proc.stdin.flush()
    ack = proc.stdout.read(8)
    if len(ack) != 8:
        raise TransportError("restore disconnected")
    if ack != header:
        raise RuntimeError("invalid restore acknowledgement")


def run(first, last, ref, cached, prompt, generate, fresh_ref=False):
    keep = shared_prefix(cached, prompt)
    if cached:
        rewind((first, last), len(cached), keep)
        if ref and not fresh_ref:
            rewind((ref,), len(cached), 0)
    tokens = list(prompt)
    for pos in range(len(prompt) + generate - 1):
        token = struct.pack("<I", tokens[pos])
        expected = step(ref, pos, token) if ref else None
        if pos < keep:
            continue
        hidden = step(first, pos, token)
        logits = step(last, pos, hidden)
        if ref and logits != expected:
            raise RuntimeError(f"logits differ at position {pos}")
        if pos >= len(prompt) - 1:
            values = [v for v, in struct.iter_unpack("<f", logits)]
            tokens.append(values.index(max(values)))
    # The last prediction has not yet been decoded into either cache.
    return tokens[:-1], {"generated": tokens[len(prompt):], "reused_positions": keep,
                         "activation_bytes_per_step": len(hidden)}


def supervise(paths, args, prompts):
    """Restart the pair on transport loss. Only completed prompts are emitted."""
    index = retries = attempts = 0
    fallback = getattr(args, "fallback_local", False)
    sizes = [p.stat().st_size for p in paths]
    checkpoint = getattr(args, "checkpoint", None)
    key = shard_cache.identity(paths) if checkpoint else None
    saved = getattr(args, "resume", False)
    local = False
    while index < len(prompts):
        state = shard_cache.load(checkpoint, key) if saved else None
        try:
            with ExitStack() as stack:
                first = stack.enter_context(stage("first", paths[0]))
                last = stack.enter_context(stage("last", paths[1], None if local else args.last_host))
                ref = stack.enter_context(stage("full", args.model)) if args.verify else None
                workers = (first, last)
                cached = []
                if state:
                    cached, rows = state
                    for worker, data in zip(workers, rows):
                        restore(worker, len(cached), data)
                    del state, rows, data
                restored = len(cached)
                while index < len(prompts):
                    cached, report = run(first, last, ref, cached, prompts[index], args.generate,
                                         fresh_ref=bool(restored))
                    if checkpoint:
                        pair = [snapshot(worker, len(cached)) for worker in workers]
                        shard_cache.save(checkpoint, key, cached, pair, saved)
                        saved = True
                        del pair
                    placement = "local" if local or not args.last_host else "remote"
                    print(json.dumps(dict(report, verified=args.verify, shard_bytes=sizes,
                                          restarts=retries, restored_positions=restored,
                                          last_stage=placement)), flush=True)
                    index += 1
                    if fallback:
                        attempts = 0
                    restored = 0
                    if local:
                        # Probe the original worker again at the next prompt boundary.
                        local = False
                        break
        except (TransportError, BrokenPipeError, ConnectionResetError):
            if attempts >= args.retries or index == len(prompts):
                raise
            retries += 1
            attempts += 1
            local = fallback
            print("Restarting shard pair" + (" locally" if local else ""), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cut", type=int)
    parser.add_argument("--ids", nargs="+", type=int, default=[1, 42, 123])
    parser.add_argument("--next", action="append", nargs="+", type=int, default=[],
                        help="another prompt sharing this pipeline's KV cache")
    parser.add_argument("--generate", type=int, default=3)
    remote = parser.add_mutually_exclusive_group()
    remote.add_argument("--adb", nargs=2, metavar=("SERIAL", "SHARD_BINARY"))
    remote.add_argument("--last-host", help="trusted SSH destination with shard in PATH")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--retries", type=int, choices=range(4), default=1)
    parser.add_argument("--checkpoint", type=Path, help="new private host file for both KV partitions")
    parser.add_argument("--resume", action="store_true", help="restore and update an existing checkpoint")
    parser.add_argument("--fallback-local", action="store_true", help="move a failed remote stage to this host")
    global TIMEOUT
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be 1..600 seconds")
    TIMEOUT = args.timeout
    if args.adb:
        if not re.fullmatch(r"/data/local/tmp/[A-Za-z0-9_.-]+/shard", args.adb[1]) or ".." in args.adb[1]:
            parser.error("expected a staged shard executable in a temporary Android directory")
        args.last_host = tuple(args.adb)
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint and not args.resume and args.checkpoint.exists():
        parser.error("checkpoint already exists, use --resume or a new path")
    if args.fallback_local and not args.last_host:
        parser.error("--fallback-local requires a remote worker")
    prompts = [args.ids] + args.next
    for ids in prompts:
        if (args.generate < 1 or len(ids) + args.generate - 1 > 256
                or any(not 0 <= t < 2**32 for t in ids)):
            parser.error("use u32 IDs and 1..256 total decode steps")
    with tempfile.TemporaryDirectory() as tmp:
        supervise(split(args.model, Path(tmp), args.cut), args, prompts)


if __name__ == "__main__":
    try:
        main()
    except (gg.Bad, RuntimeError, OSError) as error:
        sys.exit(str(error))
