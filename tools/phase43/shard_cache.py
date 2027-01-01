"""Paired F32 KV snapshots. Only load files in a trusted local directory."""
import hashlib
import os
import struct
import tempfile

HEADER = struct.Struct("<8s32sIII")
MAGIC = b"SHARDKV1"
MAX_WORDS = 1 << 26


def identity(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(struct.pack("<Q", path.stat().st_size))
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
    return digest.digest()


def save(path, key, tokens, rows, replace):
    header = HEADER.pack(MAGIC, key, len(tokens), *(len(r) // 4 for r in rows))
    digest = hashlib.sha256()
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    name = tmp.name
    try:
        with tmp as out:
            for data in (header, struct.pack(f"<{len(tokens)}I", *tokens), *rows):
                digest.update(data)
                out.write(data)
            out.write(digest.digest())
            out.flush()
            os.fsync(out.fileno())
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load(path, key):
    with path.open("rb") as src:
        header = src.read(HEADER.size)
        if len(header) != HEADER.size:
            raise RuntimeError("short checkpoint")
        magic, model, pos, first, last = HEADER.unpack(header)
        if (magic != MAGIC or model != key or not 1 <= pos <= 256
                or not all(1 <= n <= MAX_WORDS for n in (first, last))
                or os.fstat(src.fileno()).st_size != HEADER.size + 4 * (pos + first + last) + 32):
            raise RuntimeError("checkpoint model, partition or size mismatch")
        digest = hashlib.sha256(header)
        ids = src.read(pos * 4)
        digest.update(ids)
        rows = [src.read(n * 4) for n in (first, last)]
        for data in rows:
            digest.update(data)
        if digest.digest() != src.read(32):
            raise RuntimeError("checkpoint checksum mismatch")
        return list(struct.unpack(f"<{pos}I", ids)), rows
