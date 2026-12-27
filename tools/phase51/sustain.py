"""Paced Android CLI inference on an explicitly selected Alioth, JSON lines."""
import argparse
import json
from pathlib import Path
import re
import time
from phone import stage, readings


def policy(temp, status, profile, cooling):
    if not 0 <= temp < 400 or not 0 <= status < 3:
        raise RuntimeError("battery or thermal stop")
    if temp >= 383 or status >= 2 or (cooling and temp > 365):
        return 0, 10
    if profile == "efficiency" or temp >= 370 or status:
        return 2, 6
    if profile == "balanced" and temp >= 355:
        return 3, 3
    return 4, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--profile", choices=["performance", "balanced", "efficiency"], default="balanced")
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("duration must be positive")
    with stage(args.serial, {"engine": args.binary, "model": args.model}) as shell:
        started = time.monotonic()
        cooling = False
        expected = None
        total = active = 0
        while True:
            temp, status = readings(shell("dumpsys battery; dumpsys thermalservice"))
            elapsed = time.monotonic() - started
            print(json.dumps(dict(seconds=round(elapsed, 2), battery_c=temp/10,
                                  thermal=status, tokens=total, active_s=active)), flush=True)
            workers, pause = policy(temp, status, args.profile, cooling)
            if elapsed >= args.seconds:
                break
            cooling = not workers
            if workers:
                output = shell("./engine run --model model --prompt hello "
                             f"-n 32 --temp 0 --context 128 --workers {workers} --backend aarch64 "
                             "--print-token-ids --soak 5")
                ids = json.loads(re.search(r"(?m)^\[[\d, ]+\]$", output)[0])
                if len(ids) != 32 or (expected is not None and ids != expected):
                    raise RuntimeError("token mismatch")
                expected = ids
                match = re.search(r"soak: t=(\d+) s decode=([\d.]+) tok/s \((\d+) tokens\)", output)
                if not match:
                    raise RuntimeError("missing soak result")
                active += int(match[1])
                total += int(match[3])
                print(json.dumps(dict(workers=workers, decode=float(match[2]), pause=pause)), flush=True)
            time.sleep(min(pause, max(0, args.seconds - (time.monotonic()-started))))


if __name__ == "__main__":
    main()
