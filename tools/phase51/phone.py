"""Temporary Android benchmark staging on a selected Alioth."""
import contextlib
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import device_guard


def readings(sensors):
    def read(key):
        result = re.search(r"(?m)^\s*" + key + r":\s*(-?\d+)\s*$", sensors)
        if not result:
            raise RuntimeError("missing " + key)
        return int(result[1])
    return read("temperature"), read("Thermal Status")


@contextlib.contextmanager
def stage(serial, files, outputs=()):
    serial = device_guard.resolve_serial(serial, "benchmark")
    device_guard.verify_android_device(serial, "benchmark")
    names = [*files, *outputs]
    if not all(re.fullmatch(r"[A-Za-z0-9_]+(?:\.\w+)?", n) for n in names):
        raise ValueError("invalid remote filename")

    def adb(*args, timeout=30):
        return subprocess.check_output(["adb", "-s", serial, *args], timeout=timeout,
                                       text=True, stderr=subprocess.STDOUT).strip()

    folder = adb("shell", "mktemp -d /data/local/tmp/bench.XXXXXX")
    if not re.fullmatch(r"/data/local/tmp/bench\.[A-Za-z0-9]{6}", folder):
        raise RuntimeError("unexpected temporary directory")

    def shell(command):
        return adb("shell", f"cd {folder} && {command}")

    try:
        for name, source in files.items():
            adb("push", str(source.resolve()), folder + "/" + name, timeout=180)
        shell("chmod 700 engine")
        yield shell
    finally:
        paths = " ".join(folder + "/" + name for name in names)
        adb("shell", f"rm -f {paths} && rmdir {folder}")


def check_temperature(shell):
    temp, status = readings(shell("dumpsys battery; dumpsys thermalservice"))
    if not 0 <= temp < 400 or not 0 <= status < 3:
        raise RuntimeError("battery or thermal stop")
    return temp / 10
