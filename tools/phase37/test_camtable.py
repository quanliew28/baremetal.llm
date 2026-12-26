#!/usr/bin/env python3
"""camtable.py on a made-up module file. `--write` renews testdata/, which
drivers/camera's tests read with the phone's own parser.

usage: python3 test_camtable.py [--write]
"""

import pathlib
import struct
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import camtable  # noqa: E402

GOLDEN = HERE / "testdata" / "made-up-wide.tab"


def words(*values):
    return struct.pack("<%dQ" % len(values), *values)


def module(slave=0x20, chip=0x0582, data_type=0x2B, stream_on=1):
    """A module with one 64x32 mode, built symbol by symbol."""
    symbols, pool = [], bytearray()

    def add(name, blob):
        sid = len(symbols) + 1
        symbols.append((sid, name, len(pool), len(blob)))
        pool.extend(blob)
        return sid

    def table(*writes):
        records = b""
        for at, value, width in writes:
            data = add("registerData", words(value))
            records += words(0, 0, at, 1, data, 2, width, 0, 0, 0)
        return add("regSetting", records), len(writes)

    name = add("sensorName", b"made-up\0")
    streams = add("streamConfiguration", words(0, data_type, 0, 0, 64, 32, 10, 0))
    res_table, res_count = table((0x0340, 0x0C00, 2))
    mode = [0] * 38
    mode[0], mode[1], mode[2], mode[3], mode[4] = 3, 1, streams, 800, 750
    mode[7], mode[11], mode[14], mode[15] = 100_000_000, 2, 20, 0
    mode[18], mode[19] = res_count, res_table
    resolution = add("resolutionData", words(*mode))
    info = add("resolutionInfo", words(0, 0, 1, resolution))
    init, init_count = table((0x0103, 1, 1), (0x0136, 0x1333, 2))
    inits = add("initSettings", words(0, init_count, init))
    on, on_count = table((0x0100, stream_on, 1))
    off, off_count = table((0x0100, 0, 1))
    gain = add("regToRealGain", words(0))
    # RESET low, VANA, CUSTOM1, VDIG, VIO, MCLK, RESET high, as the wide one.
    steps = [(9, 0, 1), (1, 1, 0), (6, 1, 0), (2, 1, 0), (3, 1, 1),
             (0, 19_200_000, 1), (9, 1, 2)]
    power = add("powerSetting", b"".join(words(*s) for s in steps))
    add("laneAssign", words(0x3210))
    add(
        "sensorDriverData",
        words(name, slave, 2, 2, 0x0016, chip, 0xFFFF_FFFF, 0, len(steps), power, 0, 0,
              1, info, 1, inits, gain, on_count, on, off_count, off),
    )

    head = bytearray(b"QTI Chromatix Header".ljust(0x20, b"\0"))
    head += b"Parameter Parser V2.0.0"
    head = head.ljust(0x98, b"\0")
    head += struct.pack("<II", 0xA0, 3)
    table_bytes = b"".join(
        words(sid) + n.encode().ljust(40, b"\0") + words(0, at, size)
        for sid, n, at, size in symbols
    )
    start = 0xA0 + 3 * 24
    head += words(0, start, len(table_bytes))
    head += words(1, start + len(table_bytes), len(pool))
    head += words(2, 0, 0)
    return bytes(head) + table_bytes + bytes(pool)


class Convert(unittest.TestCase):
    def test_the_golden_table(self):
        table, version, modes = camtable.convert(module(), "wide")
        self.assertEqual((version, modes), (0, 1))
        self.assertEqual(table, GOLDEN.read_bytes())

    def test_another_sensors_module_is_refused(self):
        for bad in (module(slave=0x34), module(chip=0x0355)):
            with self.assertRaises(camtable.Bad):
                camtable.convert(bad, "wide")

    def test_no_raw10_mode(self):
        with self.assertRaises(camtable.Bad):
            camtable.convert(module(data_type=0x2C), "wide")

    def test_cut_or_damaged_files_are_refused_not_crashed_on(self):
        good = module()
        for n in range(0, len(good), 7):
            with self.assertRaises((camtable.Bad, struct.error)):
                camtable.convert(good[:n], "wide")
        for at in range(0x80, len(good), 3):
            bad = bytearray(good)
            bad[at] ^= 0xFF
            try:
                camtable.convert(bytes(bad), "wide")
            except (camtable.Bad, struct.error):
                pass


if __name__ == "__main__":
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_bytes(camtable.convert(module(), "wide")[0])
    else:
        unittest.main()
