#!/usr/bin/env python3
"""Run the development matrix in restartable ten-case rounds."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from cases import cases


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def score(requests, rows):
    expected = [s.split()[1:3] for s in requests.splitlines() if s.startswith("request ")]
    answers = rows.splitlines()
    if not rows.endswith("\n") or len(expected) != 10 or len(answers) != len(expected):
        raise ValueError("expected ten results for this round")
    totals = Counter()
    for (name, group), row in zip(expected, answers):
        verdict, actual, seed, key, _, metrics, _ = row.split("\t", 6)
        if " replies," not in metrics:
            raise ValueError(f"incomplete result for {name}")
        if verdict not in ("PASS", "FAIL", "MORE") or [key, actual, seed] != [name, group, "0"]:
            raise ValueError(f"unexpected result for {name}")
        totals[verdict] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--out", type=Path, default=Path("target/phase39"))
    parser.add_argument("--gate", action="store_true", help="require 180 passes on 200 cases")
    args = parser.parse_args()
    binary = Path("target/release/bmllm")
    manifest = {"model": fingerprint(args.model), "binary": fingerprint(binary),
                "cases": fingerprint(Path(__file__).with_name("cases.py")), "workers": 4}
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "manifest.json"
    if record.exists():
        if json.loads(record.read_text()) != manifest:
            parser.error("run inputs changed, select a fresh --out directory")
    elif any(args.out.iterdir()):
        parser.error("nonempty output without a manifest")
    else:
        record.write_text(json.dumps(manifest, indent=2) + "\n")
    blocks = "\n".join(cases(args.rounds)).split("\nrequest ")[1:]
    counts = Counter()
    for index in range(args.rounds):
        folder = args.out / str(index)
        folder.mkdir(exist_ok=True)
        request = folder / "requests.txt"
        results = folder / "results.tsv"
        text = "".join("\nrequest " + block for block in blocks[index * 10:index * 10 + 10])
        if results.exists():
            rows = results.read_text()
        else:
            request.write_text(text)
            rows = subprocess.run([binary, "app-trial", args.model, request, "--workers", "4",
                                   "--out", folder], check=True, stdout=subprocess.PIPE, text=True).stdout
        counts.update(score(text, rows))
        if not results.exists():
            temporary = results.with_suffix(".tmp")
            temporary.write_text(rows)
            temporary.replace(results)
        print(f"{index+1} rounds: {counts['PASS']} passed, {counts['MORE']} extra, {counts['FAIL']} failed", flush=True)
    if args.gate and (args.rounds != 20 or counts["PASS"] < 180):
        raise SystemExit("requires 180 strict passes across all 20 rounds")


if __name__ == "__main__":
    main()
