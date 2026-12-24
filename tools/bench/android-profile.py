#!/usr/bin/env python3
"""Where each engine's cycles go on the phone, per prompt token, with simpleperf.

Each engine is recorded twice with everything equal but the prompt length
(`--prompt-tokens` and `--short`), one reply token and four workers on cores 4
to 7. Model loading, hashing and set-up are in both recordings and cancel in
the difference, which divided by the extra tokens is cycles per prompt token,
by function and by thread. The counters are measured the same way. Counters the
phone or its simpleperf does not have are listed as unavailable.

  tools/bench/android-profile.py --serial S --dir /data/local/tmp/fcpu \\
    --ours ours=bmllm --llama llamacpp-tokens --model /data/local/tmp/m.gguf --out DIR

Changes no setting (run it at held clocks from another tool if wanted). The raw
reports are kept in DIR; `--reparse DIR` reads them again without a phone.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perfparse  # noqa: E402
import phonelib as pl  # noqa: E402

# name -> simpleperf event. Groups of at most five fit the A77's six counters.
GROUPS = [
    ["cpu-cycles", "instructions", "stalled-cycles-frontend", "stalled-cycles-backend"],
    ["raw-l1d-cache-refill", "raw-l2d-cache-refill", "raw-l3d-cache-refill"],
    ["raw-stall-frontend", "raw-stall-backend"],
]


def record_command(command, data):
    return f"simpleperf record -e cpu-cycles:u -f 1000 -o {data} taskset f0 {command}"


def report_command(data):
    return f"simpleperf report -i {data} --sort tid,comm,symbol -n --raw-period --csv"


def stat_command(events, command):
    return f"simpleperf stat -e {','.join(e + ':u' for e in events)} taskset f0 {command}"


def counters(adb, work_dir, command):
    """{event: count} and {event: reason} for those not available. A group
    that fails is tried event by event."""
    got, missing = {}, {}

    def stat(events):
        # simpleperf writes its table to stdout on some versions, stderr on others.
        text = adb.sh(f"cd {shlex.quote(work_dir)} && {stat_command(events, command)} 2>&1; echo RC=$?", check=False)
        ok = text.rstrip().endswith("RC=0")
        return ok, perfparse.parse_stat(text), text

    for group in GROUPS:
        ok, values, _ = stat(group)
        tries = [(e, ok, values, "") for e in group]
        if not ok:
            tries = []
            for e in group:
                ok_one, values_one, text = stat([e])
                tries.append((e, ok_one, values_one, text.strip().splitlines()[0][:200] if text.strip() else ""))
        for e, ok_e, values_e, why in tries:
            if ok_e and e in values_e:
                got[e] = values_e[e][0]
            else:
                missing[e] = why or "simpleperf did not count it"
    return got, missing


def profile_engine(adb, a, out, name, kind, spec):
    lengths = {"long": a.prompt_tokens, "short": a.short}
    q = shlex.quote
    reports, counts, missing = {}, {}, {}
    ctx = pl.context_for(a.prompt_tokens, 1)
    for size, n in lengths.items():
        if kind == "ours":
            cmd = pl.ours_command(spec, a.model, n, 1, ctx)
        else:
            cmd = pl.llama_command(spec, a.model, f"p{n}.ids", 1, ctx)
        data = f"{name}-{size}.data"
        pl.wait_cool(lambda: pl.read_state(adb), a.start_below)
        adb.sh(f"cd {q(a.dir)} && {record_command(cmd, data)} >o.out 2>e.txt")
        text = adb.sh(f"cd {q(a.dir)} && {report_command(data)}")
        (out / f"{name}-{size}.report.csv").write_text(text)
        reports[size] = perfparse.parse_report(text)
        adb.sh(f"rm -f {q(a.dir)}/{data}")
        pl.wait_cool(lambda: pl.read_state(adb), a.start_below)
        counts[size], missing = counters(adb, a.dir, cmd)
    (out / f"{name}-counters.json").write_text(json.dumps({"counts": counts, "unavailable": missing}))
    return reports, counts, missing


def summarize(reports, counts, missing, extra):
    s = perfparse.per_token(reports["long"], reports["short"], extra)
    s["counters_per_token"] = {e: (counts["long"][e] - counts["short"][e]) / extra
                               for e in counts.get("long", {}) if e in counts.get("short", {})}
    s["counters_unavailable"] = missing
    return s


def markdown(results, extra, top=25):
    lines = ["# Cycles per prompt token", "",
             f"Difference of two runs over {extra} extra prompt tokens. Load-time symbols are left out.", ""]
    for name, s in results.items():
        lines += [f"## {name}", "", f"Total: {s['total_per_token']:.0f} cycles per token.", "",
                  "| function | cycles/token | share |", "|---|---|---|"]
        total = s["total_per_token"] or 1
        lines += [f"| `{k}` | {v:.0f} | {100 * v / total:.1f} % |" for k, v in list(s["by_symbol"].items())[:top]]
        lines += ["", "| thread | cycles/token |", "|---|---|"]
        lines += [f"| {k} | {v:.0f} |" for k, v in s["by_thread"].items()]
        lines += ["", "| counter | per token |", "|---|---|"]
        lines += [f"| {k} | {v:.0f} |" for k, v in s["counters_per_token"].items()]
        lines += [f"| {k} | unavailable: {v} |" for k, v in s["counters_unavailable"].items()]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial")
    ap.add_argument("--dir")
    ap.add_argument("--ours", action="append", default=[], metavar="NAME=FILE[ ARGS]")
    ap.add_argument("--llama", metavar="FILE")
    ap.add_argument("--model")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--short", type=int, default=1, help="prompt length of the run that is subtracted")
    ap.add_argument("--start-below", type=float, default=45.0)
    ap.add_argument("--su", default="/debug_ramdisk/su")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reparse", metavar="DIR", help="summarise the reports already in DIR")
    a = ap.parse_args(argv)
    extra = a.prompt_tokens - a.short
    if extra <= 0 or a.short < 1:
        ap.error("need 1 <= --short < --prompt-tokens")
    if a.reparse:
        out, results = Path(a.reparse), {}
        for f in sorted(out.glob("*-counters.json")):
            name = f.name[: -len("-counters.json")]
            reports = {s: perfparse.parse_report((out / f"{name}-{s}.report.csv").read_text())
                       for s in ("long", "short")}
            c = json.loads(f.read_text())
            results[name] = summarize(reports, c["counts"], c["unavailable"], extra)
        print(markdown(results, extra))
        return 0
    engines = [(o.split("=", 1)[0], "ours", o.split("=", 1)[1]) for o in a.ours if "=" in o]
    if len(engines) != len(a.ours) or not engines:
        ap.error("at least one --ours NAME=FILE: the token ids come from it")
    if a.llama:
        engines.append(("llama", "llama", a.llama))
    if a.dry_run:
        for name, kind, spec in engines:
            for n in (a.prompt_tokens, a.short):
                ctx = pl.context_for(a.prompt_tokens, 1)
                cmd = (pl.ours_command(spec, a.model or "MODEL", n, 1, ctx) if kind == "ours"
                       else pl.llama_command(spec, a.model or "MODEL", f"p{n}.ids", 1, ctx))
                print(record_command(cmd, f"{name}.data"))
                print(report_command(f"{name}.data"))
                for g in GROUPS:
                    print(stat_command(g, cmd))
        return 0
    if not all((a.serial, a.dir, a.model, a.out)):
        ap.error("--serial, --dir, --model and --out are needed")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adb = pl.Adb(a.serial, a.su)
    q = shlex.quote
    # The token ids of both lengths, from our own tokenizer, for llama.cpp.
    if a.llama:
        first = engines[0][2]
        for n in (a.prompt_tokens, a.short):
            pl.wait_cool(lambda: pl.read_state(adb), a.start_below)
            adb.sh(f"cd {q(a.dir)} && rm -f o.json && taskset f0 "
                   f"{pl.ours_command(first, a.model, n, 1, pl.context_for(a.prompt_tokens, 1))} >/dev/null 2>e.txt")
            _, record = pl.parse_ours(adb.sh(f"cat {q(a.dir)}/o.json"))
            adb.sh(f"echo {' '.join(map(str, record['config']['prompt_tokens']))} > {q(a.dir)}/p{n}.ids")
    results = {}
    for name, kind, spec in engines:
        reports, counts, missing = profile_engine(adb, a, out, name, kind, spec)
        results[name] = summarize(reports, counts, missing, extra)
        print(f"{name}: {results[name]['total_per_token']:.0f} cycles per prompt token", flush=True)
    (out / "profile.json").write_text(json.dumps(results, indent=1))
    md = markdown(results, extra)
    (out / "profile.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (pl.PhoneError, perfparse.ProfileError, KeyboardInterrupt) as e:
        sys.exit(f"stopped: {e}")
