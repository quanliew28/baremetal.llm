"""Reads simpleperf's report and stat output (standard library only).

The formats were taken from the NDK r28 simpleperf options; if a phone's
version prints something else, the parse fails loudly and the raw text is kept
so that it can be read again with `android-profile.py --reparse`.
"""
import csv
import io
import re

# Load-time work that does not count towards a token.
LOAD_SYMBOLS = re.compile(r"sha256|sha2::|Sha256|repack|Gguf::parse|gguf_init|llama_model_load|from_gguf", re.I)
PERIOD_COLUMNS = ("period", "eventcount", "event count", "overhead")


class ProfileError(Exception):
    pass


def parse_report(text):
    """Rows of `report --csv --raw-period -n --sort tid,comm,symbol`:
    {tid, comm, symbol, samples, period}."""
    lines = text.splitlines()
    head = next((i for i, line in enumerate(lines)
                 if {"tid", "symbol"} <= {c.strip().lower() for c in line.split(",")}), None)
    if head is None:
        raise ProfileError("no header with Tid and Symbol in the report")
    reader = csv.reader(io.StringIO("\n".join(lines[head:])))
    names = [c.strip().lower() for c in next(reader)]

    def column(*wanted):
        for w in wanted:
            for i, n in enumerate(names):
                if n == w or n.startswith(w + "("):
                    return i
        raise ProfileError(f"no {wanted[0]} column in {names}")

    tid, sym = column("tid"), column("symbol")
    comm, samples = column("command", "comm"), column("sample", "samples")
    period = column(*PERIOD_COLUMNS)
    rows = []
    for r in reader:
        if len(r) != len(names):
            continue
        if "%" in r[period]:
            raise ProfileError("the report holds percentages, not periods: use --raw-period")
        rows.append({"tid": int(r[tid]), "comm": r[comm], "symbol": r[sym],
                     "samples": int(r[samples]), "period": int(r[period])})
    if not rows:
        raise ProfileError("the report has no rows")
    return rows


def thread_names(rows):
    """Threads get names that match between runs: their comm, numbered by
    cycles when several share it."""
    total = {}
    for r in rows:
        total[r["tid"], r["comm"]] = total.get((r["tid"], r["comm"]), 0) + r["period"]
    names, seen = {}, {}
    for (tid, comm), _ in sorted(total.items(), key=lambda kv: -kv[1]):
        seen[comm] = seen.get(comm, 0) + 1
        names[tid] = f"{comm}#{seen[comm]}"
    return names


def by_key(rows, key):
    out = {}
    for r in rows:
        out[key(r)] = out.get(key(r), 0) + r["period"]
    return out


def per_token(rows_long, rows_short, extra_tokens):
    """Cycles per prompt token from two runs that differ only in prompt
    length: load, hashing and set-up are in both and cancel. Load symbols are
    also reported apart and left out. Negative differences are noise and are
    kept as they are, so that totals stay honest."""
    if extra_tokens <= 0:
        raise ProfileError("the long prompt must be longer than the short one")

    def split(rows):
        work = [r for r in rows if not LOAD_SYMBOLS.search(r["symbol"])]
        load = sum(r["period"] for r in rows) - sum(r["period"] for r in work)
        return work, load

    (a, load_a), (b, load_b) = split(rows_long), split(rows_short)
    out = {"load_symbol_cycles_long": load_a, "load_symbol_cycles_short": load_b}
    for what, key_a, key_b in (
            ("by_symbol", lambda r: r["symbol"], lambda r: r["symbol"]),
            ("by_thread", None, None)):
        if what == "by_thread":
            na, nb = thread_names(a), thread_names(b)
            x, y = by_key(a, lambda r: na[r["tid"]]), by_key(b, lambda r: nb[r["tid"]])
        else:
            x, y = by_key(a, key_a), by_key(b, key_b)
        diff = {k: (x.get(k, 0) - y.get(k, 0)) / extra_tokens for k in set(x) | set(y)}
        out[what] = dict(sorted(diff.items(), key=lambda kv: -kv[1]))
    out["total_per_token"] = sum(out["by_symbol"].values())
    return out


STAT_LINE = re.compile(r"^\s*([\d,]+)\s+([A-Za-z0-9_.:-]+)(?:\s*#.*?)?(?:\s*\(([\d.]+)%\))?\s*$")


def parse_stat(text):
    """{event: (count, percent of the time it was counted or None)} from
    `simpleperf stat`. Events that were not counted are left out."""
    out = {}
    for line in text.splitlines():
        m = STAT_LINE.match(line)
        if m:
            event = m.group(2).split(":")[0]
            out[event] = (int(m.group(1).replace(",", "")), float(m.group(3)) if m.group(3) else None)
    return out
