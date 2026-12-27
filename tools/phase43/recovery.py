"""Exercise process restart, mid-prompt worker loss, local takeover and rejoin."""
import argparse
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import pipeline as p

sys.path.insert(0, str(p.ROOT / "tools/phase51"))
from phone import check_temperature, stage


def check(value, label):
    if not value:
        raise RuntimeError(label)


def exercise(model, directory, remote):
    cache = directory / "state.kv"
    cmd = [sys.executable, "-B", str(Path(p.__file__)), str(model),
           "--verify", "--checkpoint", str(cache), "--timeout", "120"]
    if remote:
        cmd += ["--adb", *remote]
    start = time.monotonic()
    first = json.loads(subprocess.check_output(cmd, text=True, timeout=240))
    first_time = time.monotonic() - start
    check(first["verified"] and first["restarts"] == 0, "initial inference")
    continuation = [1, 42, 123, *first["generated"]]
    start = time.monotonic()
    resumed = json.loads(subprocess.check_output(
        cmd + ["--resume", "--ids", *map(str, continuation)], text=True, timeout=240))
    resume_time = time.monotonic() - start
    check(resumed["verified"] and resumed["restored_positions"] == 5
          and resumed["reused_positions"] == 5 and resumed["restarts"] == 0, "resume")

    # Drop only our last-stage process after one new position, never the ADB server.
    original_stage, original_step = p.stage, p.step
    victim = None
    dropped = False

    @contextmanager
    def worker(mode, path, host=None):
        nonlocal victim
        with original_stage(mode, path, host if remote else None) as proc:
            if mode == "last" and host:
                victim = proc
            yield proc

    def step(proc, pos, payload):
        nonlocal dropped
        if proc is victim and not dropped and pos == 3:
            proc.kill()
            proc.wait(timeout=10)
            dropped = True
        return original_step(proc, pos, payload)

    args = argparse.Namespace(model=model, last_host=remote or "simulated", verify=True,
                              generate=3, retries=1, fallback_local=True,
                              checkpoint=cache, resume=True)
    output = io.StringIO()
    paths = p.split(model, directory, None)
    with patch.object(p, "stage", worker), patch.object(p, "step", step), redirect_stdout(output):
        p.supervise(paths, args, [[1, 42, 7], [1, 42, 123]])
    reports = list(map(json.loads, output.getvalue().splitlines()))
    check(dropped and [r["last_stage"] for r in reports] == ["local", "remote"], "handoff")
    check(reports[0]["generated"] != reports[1]["generated"]
          and reports[1]["generated"] == first["generated"], "duplicate or missing result")
    check([r["restored_positions"] for r in reports] == [8, 5], "rejoin cache")
    check(all(r["verified"] and r["restarts"] == 1 and r["reused_positions"] == 2
              for r in reports), "logit parity")
    print(json.dumps(dict(initial_s=round(first_time, 3), resume_s=round(resume_time, 3),
                          checkpoint_bytes=cache.stat().st_size, initial=first,
                          continuation=resumed, recovery=reports)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--serial", help="explicit Android device, otherwise simulate locally")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if not args.serial:
            exercise(args.model, Path(tmp), None)
            return
        binary = p.ROOT / "target/aarch64-linux-android/release/examples/shard"
        with stage(args.serial, {"engine": binary}, ["shard"]) as shell:
            check_temperature(shell)
            folder = shell("mv engine shard && pwd")
            exercise(args.model, Path(tmp), (args.serial, folder + "/shard"))
            check_temperature(shell)


if __name__ == "__main__":
    main()
