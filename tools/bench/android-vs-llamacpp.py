#!/usr/bin/env python3
"""Compare bmllm builds with llama.cpp on an Android phone over adb.

Every engine gets the same model file, the same prompt token ids, the same
context, four threads on cores 4 to 7 (`taskset f0`), and no warm-up run. The
order rotates each round. By default the CPU clocks are held at 614/1056/1190
MHz through sysfs (needs root; restored at the end, after errors and Ctrl-C
too, and a restart clears them), so heat does not decide the result;
`--free-clocks` writes nothing and leaves Android in charge. L3 and memory
clocks stay Android's own and are recorded with the temperatures around each
run. Every run waits for the big cores to be below `--start-below`.

  tools/bench/android-vs-llamacpp.py --serial S --dir /data/local/tmp/fcpu \\
    --ours base=bmllm-base --ours new=bmllm-new --llama llamacpp-tokens \\
    --model /data/local/tmp/m.gguf --prompts 32,512,2048 --gen 32,128 --out DIR

All engine names are files in --dir on the phone; nothing is pushed. DIR gets
results.json, runs.csv, summary.csv, summary.md and each run's own record.
`--dry-run` prints the plan without a phone. `--restore DIR/limits.json` puts
the clock limits back after a run that was killed.
"""
import argparse
import csv
import json
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchstats  # noqa: E402
import phonelib as pl  # noqa: E402

METRICS = ("prefill_tok_s", "decode_tok_s", "ttft_ms", "p95_token_ms", "peak_mib")
HIGHER_IS_BETTER = {"prefill_tok_s", "decode_tok_s"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial")
    ap.add_argument("--dir")
    ap.add_argument("--ours", action="append", default=[], metavar="NAME=FILE[ ARGS]")
    ap.add_argument("--llama", metavar="FILE")
    ap.add_argument("--model")
    ap.add_argument("--prompts", default="32,128,512,2048,4096")
    ap.add_argument("--gen", default="32,128,512")
    ap.add_argument("--rounds", type=int, default=5)
    clocks = ap.add_mutually_exclusive_group()
    clocks.add_argument("--clock", choices=["low", "free"], default="low")
    clocks.add_argument("--free-clocks", dest="clock", action="store_const", const="free")
    ap.add_argument("--start-below", type=float, default=45.0, help="C, hottest big-core sensor")
    ap.add_argument("--abort-above", type=float, default=85.0, help="C, kill the run at this")
    ap.add_argument("--su", default="/debug_ramdisk/su")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", metavar="LIMITS_JSON", help="only write these clock limits back")
    a = ap.parse_args(argv)
    if a.restore:
        if not a.serial:
            ap.error("--restore needs --serial")
        return a
    missing = [n for n in ("serial", "dir", "model", "out") if not getattr(a, n)]
    if missing and not a.dry_run:
        ap.error("missing " + ", ".join("--" + n for n in missing))
    try:
        a.prompts = [int(x) for x in a.prompts.split(",")]
        a.gen = [int(x) for x in str(a.gen).split(",")]
    except ValueError:
        ap.error("--prompts and --gen are comma-separated integers")
    if min(a.prompts + a.gen + [a.rounds]) < 1:
        ap.error("--prompts, --gen and --rounds must be positive")
    a.engines = []
    for o in a.ours:
        name, sep, spec = o.partition("=")
        if not sep or not name or not spec:
            ap.error(f"--ours wants NAME=FILE, got {o!r}")
        a.engines.append((name, "ours", spec))
    if not a.engines:
        ap.error("at least one --ours: the token ids come from it")
    if a.llama:
        a.engines.append(("llama", "llama", a.llama))
    if len({e[0] for e in a.engines}) != len(a.engines):
        ap.error("engine names must differ")
    return a


def plan(a):
    """Every run in order: (prompt, gen, round, name, kind, spec). The order
    rotates each round; the first run of a new prompt length is one of ours,
    because it gives the token ids."""
    runs, have_ids = [], set()
    for n in a.prompts:
        for g in a.gen:
            for r in range(a.rounds):
                k = r % len(a.engines)
                order = a.engines[k:] + a.engines[:k]
                if n not in have_ids:
                    order.sort(key=lambda e: e[1] != "ours")
                    have_ids.add(n)
                runs += [(n, g, r, *e) for e in order]
    return runs


def row_of(name, prompt, gen, rnd, run, peak_kb):
    lat = run["token_latencies_ns"]
    return {
        "engine": name, "prompt": prompt, "gen": gen, "round": rnd,
        "prefill_tok_s": prompt * 1e9 / run["prefill_ns"],
        "decode_tok_s": len(lat) * 1e9 / sum(lat) if lat else None,
        "ttft_ms": run["ttft_ns"] / 1e6,
        "p95_token_ms": benchstats.percentile(lat, 0.95) / 1e6 if lat else None,
        "peak_mib": peak_kb / 1024 if peak_kb else None,
        "latencies_ns": lat,
        "generated": run["generated"],
    }


def aggregate(rows):
    """One entry per (prompt, gen, engine). `p95_token_ms` is over the token
    latencies of all rounds together; the other figures are over rounds."""
    groups = {}
    for x in rows:
        groups.setdefault((x["prompt"], x["gen"], x["engine"]), []).append(x)
    out = []
    for (prompt, gen, engine), g in groups.items():
        lat = [t for x in g for t in x["latencies_ns"]]
        e = {"prompt": prompt, "gen": gen, "engine": engine, "rounds": len(g),
             "p95_token_ms_pooled": benchstats.percentile(lat, 0.95) / 1e6 if lat else None}
        for m in METRICS:
            e[m] = benchstats.summarize([x[m] for x in g])
        out.append(e)
    return out


def ratios(rows, base="llama"):
    """Per (prompt, gen, engine): the engine's speed over `base`, round by
    round, so that drift between rounds cancels."""
    at = {(x["prompt"], x["gen"], x["round"], x["engine"]): x for x in rows}
    out = {}
    for (prompt, gen, rnd, engine), x in at.items():
        b = at.get((prompt, gen, rnd, base))
        if engine == base or b is None:
            continue
        for m in HIGHER_IS_BETTER:
            if x[m] and b[m]:
                out.setdefault((prompt, gen, engine, m), []).append(x[m] / b[m])
    return {k: benchstats.summarize(v) for k, v in out.items()}


def token_checks(rows):
    """Per (prompt, gen): do our runs agree, and do they match llama.cpp?"""
    cases = {}
    for x in rows:
        cases.setdefault((x["prompt"], x["gen"]), {}).setdefault(x["engine"] == "llama", []).append(x["generated"])
    out = []
    for (prompt, gen), c in cases.items():
        ours, theirs = c.get(False, []), c.get(True, [])
        out.append({"prompt": prompt, "gen": gen,
                    "ours_agree": all(t == ours[0] for t in ours),
                    "matches_llama": (ours[0] == theirs[0]) if ours and theirs else None})
    return out


def num(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def markdown(meta, summary, ratio, checks):
    lines = ["# Phone comparison", "",
             f"Clocks: {meta['clock']}. Model sha256 `{meta.get('model_sha256', 'unavailable')}`. "
             f"Rounds: {meta['rounds']}. Speeds are medians; the range is min to max over rounds.", "",
             "K/V cache type: " + ", ".join(f"{name} {e.get('kv_type') or 'unknown'}"
                                            for name, e in sorted(meta["engines"].items())) + ".", "",
             "| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(summary, key=lambda e: (e["prompt"], e["gen"], e["engine"])):
        p, d = e["prefill_tok_s"], e["decode_tok_s"]
        lines.append(f"| {e['prompt']} | {e['gen']} | {e['engine']} | {num(p['median'])} | {num(p['min'])}-{num(p['max'])} "
                     f"| {num(d['median'])} | {num(d['min'])}-{num(d['max'])} | {num(e['ttft_ms']['median'], 0)} "
                     f"| {num(e['p95_token_ms_pooled'])} | {num(e['peak_mib']['median'], 0)} |")
    if ratio:
        lines += ["", "Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).", "",
                  "| prompt | reply | engine | what | mean ratio | 95 % interval | n |", "|---|---|---|---|---|---|---|"]
        for (prompt, gen, engine, m), s in sorted(ratio.items()):
            ci = "n/a" if s["ci95_low"] is None else f"{s['ci95_low']:.3f}-{s['ci95_high']:.3f}"
            lines.append(f"| {prompt} | {gen} | {engine} | {m.split('_')[0]} | {s['mean']:.3f} | {ci} | {s['n']} |")
    lines += ["", "Generated tokens:", ""]
    for c in checks:
        llama = {None: "no llama.cpp run", True: "same as llama.cpp", False: "DIFFERENT from llama.cpp"}[c["matches_llama"]]
        lines.append(f"- {c['prompt']}/{c['gen']}: our runs {'agree' if c['ours_agree'] else 'DISAGREE'}; {llama}")
    return "\n".join(lines) + "\n"


def write_outputs(out, meta, rows):
    summary, ratio, checks = aggregate(rows), ratios(rows), token_checks(rows)
    (out / "results.json").write_text(json.dumps(
        {"meta": meta, "runs": rows, "summary": summary,
         "ratios": [dict(zip(("prompt", "gen", "engine", "metric"), k), **v) for k, v in ratio.items()],
         "token_checks": checks}, indent=1))
    skip = {"latencies_ns", "generated", "before", "after"}
    with open(out / "runs.csv", "w", newline="") as f:
        fields = [k for k in (rows[0] if rows else {}) if k not in skip]
        fields += ["temp_before_c", "temp_after_c", "clocks_before", "clocks_after"]
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for x in rows:
            b, after = x.get("before") or {}, x.get("after") or {}
            w.writerow({**x, "temp_before_c": b.get("hottest_c"), "temp_after_c": after.get("hottest_c"),
                        "clocks_before": json.dumps(b.get("clocks")), "clocks_after": json.dumps(after.get("clocks"))})
    with open(out / "summary.csv", "w", newline="") as f:
        stats = ("n", "median", "mean", "stdev", "min", "max", "ci95_low", "ci95_high")
        w = csv.writer(f)
        w.writerow(["prompt", "gen", "engine", "metric", *stats])
        for e in summary:
            for m in METRICS:
                w.writerow([e["prompt"], e["gen"], e["engine"], m, *(e[m][s] for s in stats)])
    md = markdown(meta, summary, ratio, checks)
    (out / "summary.md").write_text(md)
    return md, checks


def file_facts(adb, a):
    """Checksums of the model and engine binaries, and the clang version each
    binary (and llama.cpp's libraries) says it was built with."""
    q = shlex.quote

    def sha(path):
        got = adb.sh(f"cd {q(a.dir)} && sha256sum {q(path)}", check=False).split()
        return got[0] if got else "unavailable"

    def compiler(path):
        got = adb.sh(f"cd {q(a.dir)} && grep -a -o 'clang version [0-9][0-9.]*' {q(path)} | sort -u",
                     check=False).split("\n")
        return "; ".join(x for x in got if x) or "unavailable"

    files = {name: spec.partition(" ")[0] for name, _, spec in a.engines}
    if a.llama:
        libs = adb.sh(f"cd {q(a.dir)} && ls libllama.so libggml*.so 2>/dev/null", check=False).split()
        files.update({lib: lib for lib in libs})
    return {"model_sha256": sha(a.model),
            "binaries": {n: {"file": f, "sha256": sha(f), "clang": compiler(f)} for n, f in files.items()},
            "android": adb.sh("getprop ro.build.fingerprint", check=False).strip()}


def campaign(a, adb, out, meta, rows):
    q = shlex.quote
    ids = {}
    for prompt, gen, rnd, name, kind, spec in plan(a):
        ctx = pl.context_for(prompt, gen)
        before = pl.wait_cool(lambda: pl.read_state(adb), a.start_below)
        adb.sh(f"rm -f {q(a.dir)}/o.json {q(a.dir)}/o.out")
        if kind == "ours":
            cmd = pl.ours_command(spec, a.model, prompt, gen, ctx)
        else:
            cmd = pl.llama_command(spec, a.model, f"p{prompt}.ids", gen, ctx)
        sample = pl.run_sampled(adb, a.dir, cmd, a.abort_above)
        after = pl.read_state(adb)
        result = adb.sh(f"cat {q(a.dir)}/{'o.json' if kind == 'ours' else 'o.out'}")
        run, record = (pl.parse_ours if kind == "ours" else pl.parse_llama)(result)
        if kind == "ours":
            tok = record["config"]["prompt_tokens"]
            if ids.setdefault(prompt, tok) != tok:
                raise pl.PhoneError(f"{name}: another prompt")
            adb.sh(f"echo {' '.join(map(str, tok))} > {q(a.dir)}/p{prompt}.ids")
            engine = {k: record.get(k) for k in
                      ("git_commit", "build_id", "compiler", "target_features", "backend")}
            # Records from before they named it: what the command asked for.
            engine["kv_type"] = record.get("kv_type") or pl.ours_kv(spec)
            meta["engines"].setdefault(name, engine)
        else:
            meta["engines"].setdefault(name, {k: record.get(k) for k in
                                              ("llama_cpp_commit", "llama_cpp_version", "system_info",
                                               "batch_size", "ubatch_size", "flash_attn_type", "kv_type")})
        row = row_of(name, prompt, gen, rnd, run, sample["vmhwm_kb"])
        row.update(before=before, after=after, max_during_c=sample["max_c"])
        rows.append(row)
        (out / f"{name}-p{prompt}-g{gen}-r{rnd}.json").write_text(result)
        print(f"p{prompt} g{gen} r{rnd} {name:8} read {num(row['prefill_tok_s'])} write {num(row['decode_tok_s'])} "
              f"C {before['hottest_c']}->{after['hottest_c']} peak {num(row['peak_mib'], 0)} MiB", flush=True)


def main(argv=None):
    a = parse_args(argv)
    if a.restore:
        was = {p: tuple(v) for p, v in json.loads(Path(a.restore).read_text()).items()}
        pl.restore_limits(pl.Adb(a.serial, a.su), was)
        return 0
    if a.rounds < 5:
        print(f"note: {a.rounds} rounds; use 5 or more for a result to report", file=sys.stderr)
    if a.dry_run:
        held = "held at 614/1056/1190 MHz, restored at the end" if a.clock == "low" else "left to Android"
        print(f"dry run: clocks {held}; start below {a.start_below} C, kill at {a.abort_above} C")
        for prompt, gen, rnd, name, kind, spec in plan(a):
            ctx = pl.context_for(prompt, gen)
            cmd = (pl.ours_command(spec, a.model or "MODEL", prompt, gen, ctx) if kind == "ours"
                   else pl.llama_command(spec, a.model or "MODEL", f"p{prompt}.ids", gen, ctx))
            print(f"r{rnd} {name}: taskset f0 {cmd}")
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adb = pl.Adb(a.serial, a.su)
    meta = {"clock": a.clock, "rounds": a.rounds, "start_below_c": a.start_below, "abort_above_c": a.abort_above,
            "model": a.model, "prompts": a.prompts, "gen": a.gen, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engines": {}, "complete": False}
    rows = []
    try:
        meta.update(file_facts(adb, a))
        meta["state_before"] = pl.read_state(adb)
        with pl.held_clocks(adb, a.clock == "low", out / "limits.json"):
            campaign(a, adb, out, meta, rows)
        meta["state_after"] = pl.read_state(adb)
        meta["complete"] = True
    finally:
        # A stopped campaign still keeps what it measured.
        md, checks = write_outputs(out, meta, rows)
    print("\n" + md)
    return 0 if all(c["ours_agree"] for c in checks) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (pl.PhoneError, KeyboardInterrupt) as e:
        sys.exit(f"stopped: {e}")
