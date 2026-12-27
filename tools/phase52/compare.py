"""Rotate CPU and two Adreno Q4 load strategies on Android."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase51"))
from phone import check_temperature, stage

MODES = {"cpu": "", "global": "--gpu-all --gpu-loads global",
         "texel": "--gpu-all --gpu-loads q4-texel"}


def measure(shell, mode, check=False):
    temp = check_temperature(shell)
    output = shell("./engine run --model model --prompt 'Tell me a short story about a small dog in the park.' "
                   "-n 32 --temp 0 --workers 4 --backend aarch64 --context 128 --print-token-ids "
                   + MODES[mode] + (" --gpu-check" if check else ""))
    checked = 0
    if mode != "cpu":
        match = re.search(r"gpu: calls=[1-9]\d* .*checked_words=(\d+) off=false", output)
        if not match or (check and not int(match[1])):
            raise RuntimeError(output)
        checked = int(match[1])
    ids = json.loads(re.search(r"(?m)^\[[\d, ]+\]$", output)[0])
    rates = {key: float(re.search(key + r": ([\d.]+) tok/s", output)[1])
             for key in ("prefill", "decode")}
    print(json.dumps(dict(mode=mode, battery_c=temp, checked=checked, **rates)), flush=True)
    return ids, rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with stage(args.serial, {"engine": args.binary, "model": args.model}) as shell:
        reference, _ = measure(shell, "cpu")
        if len(reference) != 32 or measure(shell, "texel", True)[0] != reference:
            raise RuntimeError("GPU check token mismatch")
        results = {mode: [] for mode in MODES}
        modes = list(MODES)
        for i in range(8):
            for mode in modes:
                ids, rates = measure(shell, mode)
                if ids != reference:
                    raise RuntimeError("token mismatch")
                if i >= 3:
                    results[mode].append(rates)
            modes = modes[1:] + modes[:1]
        check_temperature(shell)
        for mode, runs in results.items():
            print(mode, {key: median(r[key] for r in runs) for key in runs[0]})


if __name__ == "__main__":
    main()
