#!/usr/bin/env python3
"""Energy and heat per run, from phone-energy.sh: energy.py LOG SAMPLES [--json F]

Power is battery current times voltage, integrated over each run. The idle
power of the same session is given apart, never subtracted from the totals.
"""
import json
import re
import sys


def runs(path):
    out, now = [], None
    for line in open(path):
        w = line.split()
        if line.startswith("start "):
            now = {"mode": w[2], "start": int(w[1])}
        elif line.startswith("end ") and now:
            now["end"] = int(w[1])
            out.append(now)
            now = None
        elif now and (m := re.match(r"(prefill|decode): ([\d.]+) tok/s \((\d+) tokens", line)):
            now[m[1] + "_tok_s"], now[m[1] + "_tokens"] = float(m[2]), int(m[3])
    return out


def main():
    log, samples = sys.argv[1:3]
    rows = [list(map(int, l.split())) for l in open(samples) if len(l.split()) == 6]
    result = []
    for r in runs(log):
        s = [x for x in rows if r["start"] <= x[0] <= r["end"]]
        if len(s) < 5:
            continue
        joules = sum(
            (a[1] * a[2] + b[1] * b[2]) / 2e12 * (b[0] - a[0]) for a, b in zip(s, s[1:])
        )
        seconds = s[-1][0] - s[0][0]
        r.update(
            samples=len(s),
            watts=round(joules / seconds, 3),
            cpu_c_start=s[0][3] / 1000,
            cpu_c_max=max(x[3] for x in s) / 1000,
            battery_c_start=s[0][4] / 10,
            battery_c_max=max(x[4] for x in s) / 10,
            percent=[s[0][5], s[-1][5]],
        )
        if "decode_tokens" in r:
            total = joules / seconds * (r["end"] - r["start"])
            r["joules"] = round(total, 1)
            r["mj_per_token"] = round(1000 * total / r["decode_tokens"], 1)
        result.append(r)
        print(
            f"{r['mode']:<10} {r['end'] - r['start']:>4} s {r['watts']:6.2f} W "
            f"{r.get('decode_tok_s', 0):6.1f} tok/s {r.get('mj_per_token', 0):6.1f} mJ/tok "
            f"cpu {r['cpu_c_start']:.1f}->{r['cpu_c_max']:.1f} C "
            f"battery {r['battery_c_start']:.1f}->{r['battery_c_max']:.1f} C"
        )
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
            json.dump(result, f, indent=1)


main()
