#!/usr/bin/env python3
"""The tables of docs/CONTEXT-BENCHMARKS.md, from the JSON reports only.

usage: tools/context/tables.py   (run from the repository root)
Replaces the text between the two markers in the document.
"""
import glob
import json

DOC = "docs/CONTEXT-BENCHMARKS.md"
BEGIN = "<!-- tables: begin (tools/context/tables.py) -->"
END = "<!-- tables: end -->"
MODES = ["full", "sliding", "quantized", "paged", "horizon", "hybrid", "auto"]
MIB = 1 << 20
# Modes whose fidelity records are older than the code; left out of the table.
OUTDATED = []


def load(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            out.append((path, json.load(f)))
    return out


def records(pattern):
    return [r for _, d in load(pattern) for r in d["records"]]


def mean(values, fmt="{:.0f}"):
    v = [x for x in values if x is not None]
    return fmt.format(sum(v) / len(v)) if v else "-"


def recall(rs):
    asked = sum(r["recall"]["total"]["asked"] for r in rs)
    right = sum(r["recall"]["total"]["right"] for r in rs)
    return f"{right}/{asked}" if asked else "-"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def unique(items):
    return list(dict.fromkeys(items))


def ran(rs):
    return [r for r in rs if "refused" not in r]


def group(rs, length, mode):
    return [r for r in rs if r["length"] == length and r["mode"] == mode]


def pairs(rs):
    return [(n, m) for n in sorted({r["length"] for r in rs}) for m in MODES if group(rs, n, m)]


def oracle():
    files = load("docs/phase71/oracle-*.json")
    if not files:
        return ""
    names = [p.split("oracle-")[1][:-5] for p, _ in files]
    kinds = unique(r["workload"] for _, d in files for r in d["records"])
    rows = [
        [k] + [recall([r for r in ran(d["records"]) if r["workload"] == k]) for _, d in files]
        for k in kinds
    ]
    return "### Full KV cache at 512 tokens (what the model can do at all)\n\n" + table(
        ["workload"] + names, rows
    )


def one_needle(prefix, columns, title):
    rs = records(f"docs/phase71/{prefix}-*.json")
    if not rs:
        return ""
    good = ran(rs)
    rows = []
    for n, m in pairs(good):
        g = group(good, n, m)
        cells = [n, m]
        if prefix == "fidelity" and m in OUTDATED:
            rows.append(cells + ["pending"] * (len(columns) + 1))
            continue
        for _, key, scale, fmt in columns:
            cells.append(mean((None if r[key] is None else r[key] / scale for r in g), fmt))
        rows.append(cells + [recall(g)])
    head = ["length", "mode"] + [c[0] for c in columns] + ["recall"]
    return f"### {title}\n\n" + table(head, rows)


def fidelity():
    return one_needle(
        "fidelity",
        [
            ("resident MiB", "resident_total_bytes", MIB, "{:.1f}"),
            ("peak heap MiB", "peak_heap_bytes", MIB, "{:.1f}"),
            ("page hits", "page_hit_rate", 1, "{:.2f}"),
            ("NLL", "nll", 1, "{:.3f}"),
            ("max logit diff", "max_logit_diff", 1, "{:.2f}"),
            ("mean logit diff", "mean_logit_diff", 1, "{:.3f}"),
        ],
        "Memory and difference to full KV (one needle, three seeds)",
    )


def speed():
    title = "Speed (one needle, three seeds, run alone)"
    text = one_needle(
        "speed",
        [
            ("prefill tok/s", "prefill_tok_s", 1, "{:.0f}"),
            ("decode tok/s", "decode_tok_s", 1, "{:.0f}"),
            ("TTFT ms", "ttft_ms", 1, "{:.0f}"),
            ("p50 ms", "p50_ms", 1, "{:.2f}"),
            ("p95 ms", "p95_ms", 1, "{:.2f}"),
            ("p99 ms", "p99_ms", 1, "{:.2f}"),
        ],
        title,
    )
    if not text:
        return f"### {title}\n\nPending: not measured yet (`tools/context/bench.sh speed`).\n"
    loads = unique(
        f"{d['load_average_before']} -> {d['load_average_after']}"
        for _, d in load("docs/phase71/speed-*.json")
    )
    return text + "\nLoad average before and after each file: " + "; ".join(loads) + ".\n"


def by_workload(title, rs):
    if not rs:
        return ""
    good = ran(rs)
    kinds = unique(r["workload"] for r in good)
    rows = [
        [n, m]
        + [recall([r for r in group(good, n, m) if r["workload"] == k]) for k in kinds]
        + [recall(group(good, n, m))]
        for n, m in pairs(good)
    ]
    return f"### {title}\n\n" + table(["length", "mode"] + kinds + ["all"], rows)


def by_depth(rs):
    good = ran(rs)
    if not good:
        return ""
    keys = ["le-512", "le-2048", "le-8192", "le-32768", "gt-32768"]
    keys = [k for k in keys if any(k in r["recall"] for r in good)]
    rows = []
    for m in [m for m in MODES if any(r["mode"] == m for r in good)]:
        row = [m]
        for k in keys:
            cells = [r["recall"][k] for r in good if r["mode"] == m and k in r["recall"]]
            row.append(
                f"{sum(c['right'] for c in cells)}/{sum(c['asked'] for c in cells)}"
                if cells else "-"
            )
        rows.append(row)
    return "### Recall by how far back the evidence was (tokens)\n\n" + table(["mode"] + keys, rows)


def long_runs():
    rs = records("docs/phase71/long-*.json")
    if not rs:
        return ""
    head = [
        "length", "mode", "cold pages", "seeds", "recall", "resident MiB", "storage MiB", "dropped tokens",
    ]
    keys = unique(
        (r["length"], r["mode"], r.get("config", {}).get("context-storage", "-")) for r in ran(rs)
    )
    rows = []
    for n, m, where in sorted(keys, key=lambda k: (k[0], MODES.index(k[1]), k[2])):
        g = [
            r for r in ran(rs)
            if (r["length"], r["mode"], r["config"].get("context-storage", "-")) == (n, m, where)
        ]
        rows.append([
            n, m, where, len(g), recall(g),
            mean((r["resident_total_bytes"] / MIB for r in g), "{:.1f}"),
            mean((r["storage_bytes"] / MIB for r in g), "{:.1f}"),
            mean(r["dropped_tokens"] for r in g),
        ])
    text = "### Past the trained context of 8192 tokens (four needles)\n\n" + table(head, rows)
    refused = unique(f"- {r['mode']} at {r['length']}: {r['refused']}" for r in rs if "refused" in r)
    if refused:
        text += "\nDid not run:\n\n" + "\n".join(refused) + "\n"
    return text


def stability():
    rs = records("docs/phase76/stability-*.json")
    if not rs:
        return ""
    head = [
        "tokens", "mode", "resident bytes at quarters",
        "dropped tokens", "logits finite",
    ]
    rows = []
    for r in ran(rs):
        c = r["config"]
        at = ", ".join(v for k, v in c.items() if k.startswith("resident-at-"))
        rows.append([
            r["length"], r["mode"], at, r["dropped_tokens"], c.get("logits-finite", "-"),
        ])
    text = "### Memory stability over random tokens (stories260K; not comprehension)\n\n"
    text += table(head, rows)
    refused = [f"- {r['mode']} at {r['length']}: {r['refused']}" for r in rs if "refused" in r]
    if refused:
        text += "\nDid not run:\n\n" + "\n".join(refused) + "\n"
    return text


def main():
    recall_runs = records("docs/phase71/recall-*.json")
    parts = [
        oracle(),
        fidelity(),
        speed(),
        by_workload("Recall by workload, three seeds", recall_runs),
        by_depth(recall_runs),
        long_runs(),
        stability(),
    ]
    with open(DOC) as f:
        doc = f.read()
    head, rest = doc.split(BEGIN)
    tail = rest.split(END)[1]
    with open(DOC, "w") as f:
        f.write(head + BEGIN + "\n\n" + "\n".join(p for p in parts if p) + "\n" + END + tail)


if __name__ == "__main__":
    main()
