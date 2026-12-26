#!/usr/bin/env python3
"""A sensor's module file (com.qti.sensormodule.alioth_*.bin of the phone's
own Android, "Parameter Parser V2.0.0") to the table drivers/camera reads
(format: drivers/camera/src/table.rs). The module files are the vendor's and
so is what comes out: neither goes into the repository.

usage: python3 -I camtable.py --sensor wide|front|ultra|macro MODULE.bin OUT.tab
"""

import argparse
import struct
import sys

# name: (number in the table, 7-bit I2C address, chip ID)
SENSORS = {
    "wide": (0, 0x10, 0x0582),
    "front": (1, 0x10, 0x3142),
    "ultra": (2, 0x1A, 0x0355),
    "macro": (3, 0x2D, 0x559B),
}
RAW10 = 0x2B
MAX_FILE = 8 << 20
MAX_MODES = 16
# The module's colour order (BGGR, GBRG, GRBG, RGGB) in the table's numbers.
CFA = {0: 3, 1: 2, 2: 1, 3: 0}


class Bad(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Bad(why)


class Module:
    def __init__(self, data):
        need(len(data) <= MAX_FILE, "the file is too large")
        need(data.startswith(b"QTI Chromatix Header"), "not a module file")
        need(b"Parameter Parser V2.0.0" in data[:0x80], "not parser V2.0.0")
        self.data = data
        directory, count = struct.unpack("<II", self.slice(0x98, 8))
        need(count == 3, "not three sections")
        sections = {}
        for i in range(count):
            kind, at, size = struct.unpack("<3Q", self.slice(directory + 24 * i, 24))
            sections[kind] = (at, size)
        need(0 in sections and 1 in sections, "a section is missing")
        at, size = sections[0]
        need(size % 72 == 0, "the symbol table is cut")
        self.pool, pool_size = sections[1]
        self.slice(self.pool, pool_size)
        self.symbols = {}
        for i in range(size // 72):
            raw = self.slice(at + 72 * i, 72)
            sid = struct.unpack_from("<Q", raw)[0]
            name = raw[8:48].split(b"\0")[0].decode("latin-1")
            _, ref, length = struct.unpack_from("<3Q", raw, 48)
            need(sid not in self.symbols, "a symbol twice")
            need(ref + length <= pool_size, "a symbol outside the data")
            self.symbols[sid] = (name, ref, length)

    def slice(self, at, length):
        need(0 <= at and at + length <= len(self.data), "the file is cut short")
        return self.data[at : at + length]

    def value(self, sid, name):
        need(sid in self.symbols and self.symbols[sid][0] == name, "no " + name)
        _, ref, length = self.symbols[sid]
        return self.data[self.pool + ref : self.pool + ref + length]

    def records(self, sid, name, words):
        blob = self.value(sid, name)
        need(len(blob) % (8 * words) == 0, name + " has an unknown layout")
        return list(struct.iter_unpack("<%dQ" % words, blob))

    def named(self, name):
        return [sid for sid, s in self.symbols.items() if s[0] == name]

    def one(self, name):
        found = self.named(name)
        need(len(found) == 1, "not exactly one " + name)
        return found[0]

    def is_a(self, word, name):
        return word in self.symbols and self.symbols[word][0] == name

    def writes(self, sid, count=None):
        """A register table: (register, value, value bytes, delay us)."""
        out = []
        records = self.records(sid, "regSetting", 10)
        need(count is None or count == len(records), "a table's count is wrong")
        for r in records:
            other, _, at, n, data, at_bytes, value_bytes, operation, delayed, delay = r
            need(not other and operation == 0, "an operation not known here")
            need(at_bytes == 2 and value_bytes in (1, 2), "an unknown width")
            values = self.records(data, "registerData", 1)
            need(n <= len(values), "register data is short")
            us = self.records(delay, "delayUs", 1)[0][0] if delayed else 0
            for i in range(n):
                value = values[i][0]
                need(at <= 0xFFFF and value < 1 << (8 * value_bytes), "too wide")
                out.append((at, value, value_bytes, us))
        return out


def convert(data, sensor):
    number, slave, chip = SENSORS[sensor]
    m = Module(data)
    driver_id = m.named("sensorDriverData")
    need(driver_id, "no sensorDriverData")
    driver = [w for (w,) in m.records(driver_id[0], "sensorDriverData", 1)]
    names = set(m.named("sensorName"))
    name_at = next((i for i, w in enumerate(driver) if w in names), None)
    need(name_at is not None and name_at + 11 < len(driver), "no sensor probe")
    first = name_at + 1
    wide_slave, at_bytes, id_bytes, id_at, found_id, id_mask = driver[first : first + 6]
    need(wide_slave >> 1 == slave and found_id == chip, "another sensor's module")
    need(at_bytes == 2 and id_bytes == 2, "an unknown probe width")

    def array(name, words):
        refs = [i for i, w in enumerate(driver) if m.is_a(w, name)]
        need(len(refs) == 1 and refs[0] > 0, "not one " + name)
        records = m.records(driver[refs[0]], name, words)
        need(driver[refs[0] - 1] == len(records), name + ": wrong count")
        return records

    variants = {}
    for has_version, version, count, resolution in array("resolutionInfo", 4):
        key = m.records(version, "sensorVersion", 1)[0][0] if has_version else 0
        need(key not in variants, "a sensor version twice")
        variants[key] = (count, resolution)
    need(variants, "no modes")
    version = min(variants)
    count, resolution = variants[version]
    records = m.records(resolution, "resolutionData", 38)
    need(count == len(records), "wrong number of modes")

    modes, tables = [], []
    for r in records:
        streams = m.records(r[2], "streamConfiguration", 8)
        need(r[1] == len(streams) and streams, "wrong number of streams")
        _, data_type, _, _, width, height = streams[0][:6]
        lanes, settle, cphy = r[11], r[14], r[15]
        if data_type != RAW10 or width % 4 or height % 2 or len(modes) == MAX_MODES:
            continue
        need(cphy in (0, 1) and r[0] in CFA, "an unknown PHY or colour order")
        need(settle <= 0xFFFF and r[7] < 1 << 32, "a mode value is too large")
        modes.append(
            struct.pack(
                "<HHBBHBBHIHHI",
                width, height, lanes, cphy, settle, CFA[r[0]], RAW10, 0,
                r[7], r[3] & 0xFFFF, r[4] & 0xFFFF, 0,
            )
        )
        tables.append(m.writes(r[19], r[18]))
    need(modes, "no RAW10 mode")

    inits = [(n, s) for v, n, s in array("initSettings", 3) if v == version]
    need(len(inits) == 1, "not one initialisation table")
    gain = [i for i, w in enumerate(driver) if m.is_a(w, "regToRealGain")]
    need(len(gain) == 1 and gain[0] + 4 < len(driver), "no stream tables")
    stream = []
    for i in (0, 1):
        n, sid = driver[gain[0] + 1 + 2 * i : gain[0] + 3 + 2 * i]
        need(n, "a stream table is empty")
        stream.append(m.writes(sid, n))

    steps = []
    n, sid = driver[first + 7 : first + 9]
    power = m.records(sid, "powerSetting", 3)
    need(n == len(power), "wrong number of power steps")
    for kind, value, delay_ms in power:
        # Xiaomi's numbering has CUSTOM3 at 8, then RESET and STANDBY.
        need(kind != 8 and kind <= 10, "a power step not known here")
        kind -= kind >= 9
        if kind == 0:
            need(value % 1000 == 0, "MCLK is not a whole number of kHz")
            value //= 1000
        need(value <= 0xFFFF and delay_ms <= 100, "a power step is too large")
        steps.append(struct.pack("<BBHI", kind, 0, value, delay_ms * 1000))

    lanes = m.records(m.one("laneAssign"), "laneAssign", 1)[0][0]
    need(lanes <= 0xFFFF and len(steps) <= 24, "too large")
    # The files give the mask as 32 bits of ones for a 16-bit ID.
    id_mask &= 0xFFFF

    out = bytearray(b"BMCAM001")
    out += struct.pack("<4B", number, slave, id_bytes, 0)
    out += struct.pack("<5H", id_at, found_id, id_mask or 0xFFFF, 0, lanes)
    out += struct.pack("<2BII", len(modes), len(steps), 0, 0)
    out += b"".join(modes) + b"".join(steps)
    for table in [m.writes(inits[0][1], inits[0][0]), *stream, *tables]:
        out += struct.pack("<I", len(table))
        for at, value, value_bytes, us in table:
            need(us <= 100_000, "a delay is too long")
            out += struct.pack("<HHBBHI", at, value, 2, value_bytes, 0, us)
    out[24:28] = struct.pack("<I", len(out))
    need(len(out) <= 256 << 10, "the table is too large")
    return bytes(out), version, len(modes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sensor", required=True, choices=SENSORS)
    ap.add_argument("module")
    ap.add_argument("out")
    args = ap.parse_args()
    try:
        with open(args.module, "rb") as f:
            data = f.read(MAX_FILE + 1)
        table, version, modes = convert(data, args.sensor)
        with open(args.out, "xb") as f:
            f.write(table)
    except (Bad, OSError, struct.error) as e:
        sys.exit("camtable: %s" % e)
    print("sensor version %d, %d modes, %d bytes" % (version, modes, len(table)))


if __name__ == "__main__":
    main()
