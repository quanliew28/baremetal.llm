#!/usr/bin/env python3
"""Roofline from `bmllm-micro` output: what bounds each GEMV and GEMM.

  tools/bench/roofline.py micro.json [--ghz 2.42]

For every case: bytes per token (weights once per batch, plus each token's
activations and outputs), the time that traffic needs at the measured read
bandwidth for that working set and thread count, the time the same
multiply-adds take at the one-thread rate of the small matrix that stays in\ncache, times the threads (the compute roof; it assumes equal cores),
and the cost of one worker round. The bound is `waiting` if the round is at
least a quarter of the measured time, else `memory` or `compute`, whichever
roof is closer. These are estimates of roofs, not a trace: a case well below
both roofs has a loss that neither explains.
"""
import argparse
import json
import sys

WAITING_SHARE = 0.25


def bandwidth_for(table, nbytes, threads):
    """Read bandwidth (GB/s = bytes/ns) measured at the closest working set."""
    rows = [r for r in table if r["op"] == "read" and r["threads"] == threads]
    if not rows:
        rows = [r for r in table if r["op"] == "read"]
    if not rows:
        return None
    return min(rows, key=lambda r: abs(r["bytes"] - nbytes))["gb_s"]


def analyse(micro, ghz=None):
    rounds = {r["workers"]: r["warm_ns"] for r in micro["rounds"]}
    # Per-core peak from the one-thread hot case, which pays no worker round.
    peak = {}
    for k in micro["kernels"]:
        if k["size"] == "hot" and k["threads"] == 1:
            peak[k["type"], k["tokens"]] = k["rows"] * k["cols"] * k["tokens"] / k["ns"]
    out = []
    for k in micro["kernels"]:
        traffic = k["weight_bytes"] + k["tokens"] * (k["activation_bytes"] + k["output_bytes"])
        bw = bandwidth_for(micro["bandwidth"], k["weight_bytes"], k["threads"])
        macs = k["rows"] * k["cols"] * k["tokens"]
        mem_ns = traffic / bw if bw else None
        roof = peak.get((k["type"], k["tokens"]), 0) * k["threads"]
        compute_ns = macs / roof if roof else None
        wait_ns = rounds.get(k["threads"], 0.0) if k["threads"] > 1 else 0.0
        share = {"memory_share": None if mem_ns is None else mem_ns / k["ns"],
                 "compute_share": None if compute_ns is None else compute_ns / k["ns"],
                 "waiting_share": wait_ns / k["ns"]}
        if share["waiting_share"] >= WAITING_SHARE:
            bound = "waiting"
        elif (share["memory_share"] or 0) >= (share["compute_share"] or 0):
            bound = "memory"
        else:
            bound = "compute"
        row = {**{x: k[x] for x in ("type", "size", "tokens", "threads")},
               "bytes_per_token": traffic / k["tokens"], "ns": k["ns"],
               "gb_s_reached": traffic / k["ns"], "gmac_s": macs / k["ns"], **share, "bound": bound}
        if ghz:
            row["cycles"] = k["ns"] * ghz
            row["bytes_per_cycle"] = traffic / row["cycles"]
        out.append(row)
    return out


def markdown(rows):
    def pct(v):
        return "n/a" if v is None else f"{v:.0%}"

    lines = ["| type | size | tokens | threads | bytes/token | GB/s | GMAC/s | memory | compute | waiting | bound |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['type']} | {r['size']} | {r['tokens']} | {r['threads']} | {r['bytes_per_token']:.0f} "
                     f"| {r['gb_s_reached']:.2f} | {r['gmac_s']:.2f} | {pct(r['memory_share'])} "
                     f"| {pct(r['compute_share'])} | {pct(r['waiting_share'])} | {r['bound']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("micro")
    ap.add_argument("--ghz", type=float, help="clock for cycles; default: the fastest clock in the record")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    with open(a.micro) as f:
        micro = json.load(f)
    khz = [v for v in micro.get("cpu_khz", []) if v]
    ghz = a.ghz or (max(khz) / 1e6 if khz else None)
    rows = analyse(micro, ghz)
    if a.json:
        print(json.dumps({"ghz": ghz, "cases": rows}, indent=1))
    else:
        print(f"Clock used for cycles: {f'{ghz:.3f} GHz' if ghz else 'unknown'}\n")
        print(markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
