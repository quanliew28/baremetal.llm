#!/usr/bin/env python3
"""RULER (github.com/NVIDIA/RULER, Apache 2.0) on this engine, on the host.

  ruler.py prepare RULER_DIR OUT TOKENIZER --length N --samples N [--tasks a,b]
  ruler.py run     OUT MODEL --modes full,horizon [--workers N] [--tasks a,b]
  ruler.py score   RULER_DIR OUT [--json F]

RULER's own generator makes the prompts and RULER's own metric scores the
answers. Between them `bmllm context-lab --prompts` answers: the prompt is the
user's turn in the model's chat form, `answer_prefix` starts the reply, greedy.
RULER's official runs have 500 samples a task; a run with fewer has to say so.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# What the chat form of the supported models adds, with some room.
CHAT_TOKENS = 64
BMLLM = os.environ.get("BMLLM", Path(__file__).resolve().parents[2] / "target/release/bmllm")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def tasks_of(ruler):
    import yaml

    base = load(ruler / "scripts/data/synthetic/constants.py", "ruler_tasks").TASKS
    tasks = yaml.safe_load(open(ruler / "scripts/synthetic.yaml"))
    return {name: (t["task"], base[t["task"]]["tokens_to_generate"]) for name, t in tasks.items()}


def prepare(a):
    ruler, out = Path(a.ruler).resolve(), Path(a.out).resolve()
    tasks = tasks_of(ruler)
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")

    def make(name):
        with open(out.parent / f"{out.name}-{name}.log", "w") as log:
            subprocess.run(
                [sys.executable, "prepare.py", "--save_dir", out, "--benchmark", "synthetic",
                 "--task", name, "--tokenizer_path", a.tokenizer, "--tokenizer_type", "hf",
                 "--max_seq_length", str(a.length - CHAT_TOKENS), "--model_template_type",
                 "base", "--num_samples", str(a.samples)],
                cwd=ruler / "scripts/data", env=env, stdout=log, stderr=log)

    names = a.tasks.split(",") if a.tasks else list(tasks)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(make, names))
    for name in names:
        made = out / name / "validation.jsonl"
        if not made.exists():
            print(f"{name}: not made, see {out.name}-{name}.log")
            continue
        with open(out / name / "prompts.jsonl", "w") as f:
            for r in rows(made):
                f.write(json.dumps({"index": r["index"], "input": r["input"],
                                    "answer_prefix": r.get("answer_prefix", ""),
                                    "max_gen": tasks[name][1]}) + "\n")
        print(f"{name}: {len(rows(made))} prompts")


def run(a):
    out = Path(a.out)
    names = a.tasks.split(",") if a.tasks else sorted(p.parent.name for p in out.glob("*/prompts.jsonl"))
    for name in names:
        subprocess.run(
            [BMLLM, "context-lab", "--model", a.model, "--modes", a.modes, "--workers",
             str(a.workers), "--context-budget-mib", str(a.budget_mib), "--prompts",
             out / name / "prompts.jsonl", "--answers", out / name / "answers"], check=True)
        print(name, "done", flush=True)


def score(a):
    ruler, out = Path(a.ruler), Path(a.out)
    tasks = tasks_of(ruler)
    metrics = load(ruler / "scripts/eval/synthetic/constants.py", "ruler_eval").TASKS
    result = []
    for name in tasks:
        made = out / name / "validation.jsonl"
        if not made.exists():
            continue
        want = {r["index"]: r["outputs"] for r in rows(made)}
        for path in sorted((out / name).glob("answers-*.jsonl")):
            got = rows(path)
            # As postprocess_pred in RULER's evaluate.py.
            preds = [re.sub(r"[\x00-\x1f]", "\n", r["pred"].strip()).strip() for r in got]
            metric = metrics[tasks[name][0]]["metric_fn"]
            each = [metric([p], [want[r["index"]]]) for p, r in zip(preds, got)]
            result.append({
                "task": name, "mode": path.stem[len("answers-"):], "samples": len(got),
                "score": metric(preds, [want[r["index"]] for r in got]),
                "each": {r["index"]: s for r, s in zip(got, each)},
                "prompt_tokens": max(r["prompt_tokens"] for r in got),
                "kv_bytes": max(r["kv_bytes"] for r in got),
            })
    modes = sorted({r["mode"] for r in result}, key=lambda m: (m != "full", m))
    print(f"{'task':<18}" + "".join(f"{m:>16}" for m in modes))
    for name in tasks:
        cells = {r["mode"]: r for r in result if r["task"] == name}
        if cells:
            print(f"{name:<18}" + "".join(
                f"{cells[m]['score']:>10.1f} ({cells[m]['samples']:>2})" if m in cells else f"{'-':>16}"
                for m in modes))
    for m in modes:
        r = [x["score"] for x in result if x["mode"] == m]
        print(f"mean {m}: {sum(r) / len(r):.1f} over {len(r)} tasks")
    # Paired by prompt: the prompts are the same in every mode.
    full = {(r["task"], i): s for r in result if r["mode"] == "full" for i, s in r["each"].items()}
    for m in modes[1:]:
        d = [s - full[r["task"], i] for r in result if r["mode"] == m
             for i, s in r["each"].items() if (r["task"], i) in full]
        if len(d) > 1:
            mean = sum(d) / len(d)
            err = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
            print(f"{m} - full, by prompt: {mean:+.1f} +- {1.96 * err:.1f} "
                  f"({sum(x < 0 for x in d)} worse, {sum(x > 0 for x in d)} better of {len(d)})")
    if a.json:
        json.dump(result, open(a.json, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("prepare")
    q.set_defaults(go=prepare)
    q.add_argument("ruler")
    q.add_argument("out")
    q.add_argument("tokenizer")
    q.add_argument("--length", type=int, required=True)
    q.add_argument("--samples", type=int, required=True)
    q.add_argument("--tasks")
    q = sub.add_parser("run")
    q.set_defaults(go=run)
    q.add_argument("out")
    q.add_argument("model")
    q.add_argument("--modes", required=True)
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--budget-mib", type=int, default=2048)
    q.add_argument("--tasks")
    q = sub.add_parser("score")
    q.set_defaults(go=score)
    q.add_argument("ruler")
    q.add_argument("out")
    q.add_argument("--json")
    a = p.parse_args()
    a.go(a)


main()
