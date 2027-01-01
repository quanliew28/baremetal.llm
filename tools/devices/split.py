"""Cuts a GGUF model into files with some layers each, for several devices."""
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase26"))
import truncate_gguf as gg


def look(path):
    """Header, number of layers that run, and where a cut may be: every so many layers."""
    with open(path, "rb") as f:
        head = gg.read_header(f, Path(path).stat().st_size)
    kv = head[1]
    arch = gg.value(kv, "general.architecture", gg.STRING)[8:].decode()
    if arch not in ("llama", "qwen35"):
        raise gg.Bad(f"cannot split {arch}")
    count = struct.unpack("<I", gg.value(kv, arch + ".block_count", gg.UINT32))[0]
    period = 1
    if arch == "qwen35":
        # The last ones only guess words ahead; they are left out.
        ahead = [v for k, _, v in kv if k == "qwen35.nextn_predict_layers"]
        count -= struct.unpack("<I", ahead[0])[0] if ahead else 0
        raw = gg.value(kv, "qwen35.attention.recurrent_layers", gg.ARRAY)
        period = raw[12:12 + count].index(0) + 1
    if {gg.layer_of(t[0]) for t in head[2]} < set(range(count)):
        raise gg.Bad("layers are missing")
    return head, arch, count, period


def split(path, folder, cuts):
    """Files for the layers between the cuts; made once and then found again."""
    path, folder = Path(path), Path(folder)
    (version, kv, tensors, start, align), arch, count, period = look(path)
    ends = [0, *cuts, count]
    if any(a >= b for a, b in zip(ends, ends[1:])) or any(c % period for c in cuts):
        raise gg.Bad(f"cuts must rise, be multiples of {period} and below {count}: {cuts}")
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for lo, hi in zip(ends, ends[1:]):
        to = folder / f"{path.stem}.{lo}-{hi}.gguf"
        out.append(to)
        if to.exists() and to.stat().st_mtime >= path.stat().st_mtime:
            continue
        chosen = []
        for name, *rest in tensors:
            layer = gg.layer_of(name)
            if layer is None:
                # Every part keeps the words' table, as the loader wants it. The
                # way back to words is only for the last; without it the loader
                # takes the table for both.
                if name == "output.weight" and hi != count:
                    continue
            elif lo <= layer < hi:
                name = f"blk.{layer - lo}." + name.split(".", 2)[2]
            else:
                continue
            chosen.append((name, *rest))
        meta = []
        for key, kind, raw in kv:
            if key == arch + ".block_count":
                raw = struct.pack("<I", hi - lo)
            elif key == "qwen35.nextn_predict_layers":
                raw = struct.pack("<I", 0)
            elif key == "qwen35.attention.recurrent_layers":
                raw = struct.pack("<IQ", gg.BOOL, hi - lo) + raw[12 + lo:12 + hi]
            meta.append((key, kind, raw))
        to.unlink(missing_ok=True)
        with open(path, "rb") as source:
            gg.write(source, start, version, meta, chosen, align, str(to))
    return out
