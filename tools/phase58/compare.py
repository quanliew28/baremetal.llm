"""Compare fixed Stories15M reference and fitted CPU inference logs."""
import argparse
import json
from pathlib import Path
import re


def field(text, pattern):
    matches = re.findall("^BMLLM: " + pattern + "$", text, re.M)
    if len(matches) != 1:
        raise ValueError("missing or repeated " + pattern)
    return matches[0]


def inspect(path, reference, fitted):
    log = path.read_text(errors="replace")
    field(log, "INFER PASS")
    for name, key in [("PROMPT_TOKENS", "prompt_tokens"), ("TOKENS", "generated")]:
        ids = field(log, name + " ([0-9,]+)")
        if list(map(int, ids.split(","))) != reference[key]:
            raise ValueError(name + " differs from reference")
    if fitted:
        field(log, "FIT context=68 limit=128 prompt=5 predictions=64 small_batch=true")
        field(log, "INFER prefill_batch=16")
    elif "BMLLM: FIT " in log:
        raise ValueError("expected an unfitted baseline")
    kv, scratch, workers = field(log, r"MODEL .* kv_cache=(\d+) scratch=(\d+) .* workers=(\d+) .*")
    label, rate = field(log, r'TIMINGS label="([^"]+)" .* decode_tok_s=([0-9.]+) .*')
    if label.startswith("Physical"):
        field(log, r"THERMAL summary mode=infer .* invalid=0 .* termination=RunEnded")
    return dict(label=label, workers=int(workers), kv=int(kv), scratch=int(scratch),
                decode_tok_s=float(rate))


def check_soak(path, reference, fitted, seconds=120):
    log = path.read_text(errors="replace")
    field(log, "SOAK PASS")
    field(log, "FIT context=68 limit=128 prompt=5 predictions=64 small_batch=true")
    field(log, f"SOAK context=68 prefill_batch=16 kv_cache={fitted['kv']}")
    field(log, f"SOAK start seconds={seconds} workers={fitted['workers']} tokens/iter=64")
    ids = field(log, "SOAK_TOKENS ([0-9,]+)")
    if list(map(int, ids.split(","))) != reference["generated"]:
        raise ValueError("soak reference mismatch")
    count, best, worst = field(log, r"SOAK done iters=(\d+) decode_tok_s best=([0-9.]+) worst=([0-9.]+) mismatches=0")
    peak, samples, throttles = field(
        log, r"THERMAL summary mode=soak .* max=(\d+) samples=(\d+) invalid=0 throttle_events=(\d+) termination=RunEnded")
    trace = re.findall(r"^BMLLM: SOAK t=([0-9.]+)s iter=(\d+) decode_tok_s=([0-9.]+) mismatches=0 guard_temp=(\d+)C", log, re.M)
    if (len(trace) < 2 or int(samples) < 2 or int(count) < 2
            or float(trace[-1][0]) < seconds or trace[-1][1] != count):
        raise ValueError("incomplete soak")
    return dict(iterations=int(count), seconds=float(trace[-1][0]), best=float(best),
                worst=float(worst), peak_mc=int(peak), samples=int(samples),
                throttle_events=int(throttles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("--soak", type=Path, help="optional fitted hardware run")
    parser.add_argument("--soak-seconds", type=int, help="expected duration (default 120)")
    args = parser.parse_args()
    if args.soak_seconds is not None and (not args.soak or args.soak_seconds < 1):
        parser.error("--soak-seconds requires --soak and a positive duration")
    reference = json.loads((Path(__file__).resolve().parents[2] /
                            "tests/vectors/stories15M-q4_0.json").read_text())
    before = inspect(args.baseline, reference, False)
    after = inspect(args.fitted, reference, True)
    if before["label"] != after["label"] or before["workers"] != after["workers"]:
        raise ValueError("use the same environment and worker count")
    if after["kv"] * 128 != before["kv"] * 68 or after["scratch"] >= before["scratch"]:
        raise ValueError("unexpected session allocation")
    report = dict(baseline=before, fitted=after, tokens=len(reference["generated"]))
    if args.soak:
        report["soak"] = check_soak(args.soak, reference, after, args.soak_seconds or 120)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
