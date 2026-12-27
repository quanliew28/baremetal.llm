"""Run OpenUnifiedNPU's prepared INT8 benchmark and require verified HVX execution."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase51"))
from phone import check_temperature, stage


def verified(row):
    num = row.get("numerics") or {}
    return (row.get("requested_backend") == "dsp" and row.get("backend") == "qualcomm-hexagon"
            and (row.get("kernel") or "").startswith("hvx-") and row.get("contract") == "i8"
            and not any(row.get(key) for key in ("fallback", "error", "skipped"))
            and row.get("timed_calls") == 10 and num.get("exact") is True
            and num.get("checked") == 32 * 256 and not num.get("mismatch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("cli", type=Path)
    parser.add_argument("module", type=Path)
    args = parser.parse_args()
    files = {"engine": args.cli, "libounpu_skel_v66.so": args.module}
    with stage(args.serial, files, ["report.json"]) as shell:
        print("Battery C before", check_temperature(shell))
        print(shell("OUNPU_DSP_ISA=v66 ./engine bench-fp --mode warm --reps 10 "
                    "--contracts i8 --shapes 32x256x256 --backends cpu,dsp --json report.json"))
        print("Battery C after", check_temperature(shell))
        rows = json.loads(shell("cat report.json"))["rows"]
        for row in rows:
            print(json.dumps(row))
        if not any(verified(row) for row in rows):
            raise SystemExit("no verified HVX result")


if __name__ == "__main__":
    main()
