#!/usr/bin/env python3
"""Speed, temperature and clocks per minute over a long run on the phone.

One engine runs the same benchmark again and again until the time is up.
Temperatures and clocks are only read; no limit is changed. A run is killed at
`--abort-above` and the measurement ends there, keeping what it has. Each run
loads the model again, so the cores rest briefly between runs; the `busy`
column says what share of a minute was spent reading or writing tokens.

  tools/bench/android-sustained.py --serial S --dir /data/local/tmp/fcpu \\
    --ours ours=bmllm --model /data/local/tmp/m.gguf --minutes 10 --out DIR
  (or --llama llamacpp-tokens --ids p512.ids)
"""
import argparse
import csv
import json
import shlex
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchstats  # noqa: E402
import phonelib as pl  # noqa: E402


def per_minute(runs, samples, minutes):
    """Runs count in the minute they ended in; state samples in the minute
    they were taken. Seconds are from the start."""
    out = []
    for m in range(minutes):
        lo, hi = m * 60, (m + 1) * 60
        r = [x for x in runs if lo <= x["end_s"] < hi or (m == minutes - 1 and x["end_s"] >= hi)]
        s = [x for x in samples if lo <= x["at_s"] < hi]
        hot = [x["hottest_c"] for x in s if x["hottest_c"] is not None]
        hot += [x["max_c"] for x in r if x.get("max_c") is not None]
        clocks = {}
        for x in s:
            for k, v in x["clocks"].items():
                clocks.setdefault(k, []).append(v)
        out.append({
            "minute": m + 1, "runs": len(r),
            "read_tok_s": benchstats.summarize([x["prefill_tok_s"] for x in r])["median"],
            "write_tok_s": benchstats.summarize([x["decode_tok_s"] for x in r])["median"],
            "hottest_c": max(hot) if hot else None,
            "clocks_median": {k: benchstats.summarize(v)["median"] for k, v in clocks.items()},
            "busy": sum(x["busy_s"] for x in r) / 60,
        })
    return out


def markdown(rows):
    def f(v, d=1):
        return "n/a" if v is None else f"{v:.{d}f}"

    lines = ["| minute | runs | read tok/s | write tok/s | hottest C | cpu4 MHz | cpu7 MHz | busy |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mhz = [None if r["clocks_median"].get(k) is None else r["clocks_median"][k] / 1000 for k in ("cpu4", "cpu7")]
        lines.append(f"| {r['minute']} | {r['runs']} | {f(r['read_tok_s'], 2)} | {f(r['write_tok_s'], 2)} "
                     f"| {f(r['hottest_c'])} | {f(mhz[0], 0)} | {f(mhz[1], 0)} | {r['busy']:.0%} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial")
    ap.add_argument("--dir")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--ours", metavar="NAME=FILE[ ARGS]")
    who.add_argument("--llama", metavar="FILE")
    ap.add_argument("--ids", help="token-id file in --dir, for --llama")
    ap.add_argument("--model")
    ap.add_argument("--minutes", type=int, choices=[1, 5, 10, 30], default=1)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--start-below", type=float, default=45.0)
    ap.add_argument("--abort-above", type=float, default=85.0)
    ap.add_argument("--pace", type=float, default=0.0,
                    help="seconds from the start of one run to the next, so that two engines do the "
                         "same work per minute; 0 starts the next at once")
    ap.add_argument("--sample-every", type=float, default=10.0, help="seconds between state reads")
    ap.add_argument("--su", default="/debug_ramdisk/su")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    ctx = pl.context_for(a.prompt_tokens, a.gen)
    model = a.model or "MODEL"
    if a.ours:
        name, sep, spec = a.ours.partition("=")
        if not sep:
            ap.error("--ours wants NAME=FILE")
        cmd = pl.ours_command(spec, model, a.prompt_tokens, a.gen, ctx)
    else:
        if not a.ids:
            ap.error("--llama needs --ids")
        name, cmd = "llama", pl.llama_command(a.llama, model, shlex.quote(a.ids), a.gen, ctx)
    if a.dry_run:
        print(f"dry run: {a.minutes} min of: taskset f0 {cmd}\nstart below {a.start_below} C, "
              f"kill at {a.abort_above} C; no setting is changed")
        return 0
    if not all((a.serial, a.dir, a.model, a.out)):
        ap.error("--serial, --dir, --model and --out are needed")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adb = pl.Adb(a.serial, a.su)
    q = shlex.quote
    # Read without root: this tool needs none and writes nothing to sysfs.
    read = lambda: pl.read_state(adb, use_root=False)  # noqa: E731
    pl.wait_cool(read, a.start_below)
    runs, samples, stopped, late = [], [], None, 0
    start = time.monotonic()
    done = threading.Event()

    def sampler():
        while not done.is_set():
            try:
                s = read()
                samples.append({**s, "at_s": time.monotonic() - start})
            except Exception as e:  # a lost sample is not a lost run
                print(f"state read failed: {e}", file=sys.stderr)
            done.wait(a.sample_every)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    try:
        with pl.interruptible():
            while time.monotonic() - start < a.minutes * 60:
                if a.pace:
                    if len(runs) * a.pace >= a.minutes * 60:
                        break
                    wait = start + len(runs) * a.pace - time.monotonic()
                    late += wait < -1
                    time.sleep(max(wait, 0))
                adb.sh(f"rm -f {q(a.dir)}/o.json {q(a.dir)}/o.out")
                sample = pl.run_sampled(adb, a.dir, cmd, a.abort_above)
                text = adb.sh(f"cat {q(a.dir)}/{'o.json' if a.ours else 'o.out'}")
                run, _ = (pl.parse_ours if a.ours else pl.parse_llama)(text)
                lat = run["token_latencies_ns"]
                runs.append({"end_s": time.monotonic() - start, "max_c": sample["max_c"],
                             "prefill_tok_s": a.prompt_tokens * 1e9 / run["prefill_ns"],
                             "decode_tok_s": len(lat) * 1e9 / sum(lat) if lat else None,
                             "busy_s": (run["prefill_ns"] + sum(lat)) / 1e9})
                print(f"{runs[-1]['end_s']:6.0f} s read {runs[-1]['prefill_tok_s']:.2f} "
                      f"max {sample['max_c']} C", flush=True)
    except (pl.PhoneError, KeyboardInterrupt) as e:
        stopped = str(e) or "interrupted"
    finally:
        done.set()
        thread.join(timeout=30)
    rows = per_minute(runs, samples, a.minutes)
    (out / "sustained.json").write_text(json.dumps(
        {"engine": name, "command": cmd, "minutes": a.minutes, "stopped_early": stopped,
         "pace_s": a.pace, "late_starts": late,
         "per_minute": rows, "runs": runs, "samples": samples}, indent=1))
    with open(out / "sustained.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({**r, "clocks_median": json.dumps(r["clocks_median"])} for r in rows)
    md = markdown(rows) + (f"\nStopped early: {stopped}\n" if stopped else "")
    if a.pace:
        md += f"\nOne run every {a.pace:g} s; {len(runs)} runs, {late} started late.\n"
    (out / "sustained.md").write_text(md)
    print(md)
    return 1 if stopped else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except pl.PhoneError as e:
        sys.exit(f"stopped: {e}")
