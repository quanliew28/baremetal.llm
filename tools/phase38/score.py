#!/usr/bin/env python3
"""Score a single greedy run. A partial file must never pass a release check."""
import argparse
from collections import Counter
from pathlib import Path


def score(requests, results):
    cases = {}
    for line in requests.splitlines():
        if line.startswith("request "):
            _, key, group, _ = line.split()
            if key in cases:
                raise ValueError(f"duplicate request {key}")
            cases[key] = group
    if len(cases) != 100:
        raise ValueError("expected 100 requests")
    counts = {group: Counter() for group in sorted(set(cases.values()))}
    for line in results.splitlines():
        row = line.split("\t")
        if row[0] not in ("PASS", "FAIL", "MORE"):
            continue
        verdict, group, seed, key = row[:4]
        if seed != "0" or cases.pop(key, None) != group:
            raise ValueError(f"unexpected result {key}")
        counts[group][verdict] += 1
    if cases:
        raise ValueError(f"missing {len(cases)} results")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--gate", action="store_true", help="require 85 strict passes")
    args = parser.parse_args()
    groups = score(Path(__file__).with_name("requests.txt").read_text(), args.results.read_text())
    groups["total"] = sum(groups.values(), Counter())
    print("group pass more fail")
    for name, counts in groups.items():
        print(name, counts["PASS"], counts["MORE"], counts["FAIL"])
    if args.gate and groups["total"]["PASS"] < 85:
        raise SystemExit("below 85 strict passes")
