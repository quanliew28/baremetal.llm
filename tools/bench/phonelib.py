"""What the phone benchmark scripts share: adb, temperatures and clocks, the
held-clock limits with their restore, and a sampled run of one engine.

Only `held_clocks` writes anything on the phone outside the work directory.
"""
import contextlib
import json
import shlex
import signal
import subprocess
import sys
import time

CPUFREQ = "/sys/devices/system/cpu/cpufreq"
# 614 / 1056 / 1190 MHz: low enough that heat does not decide a result.
LOW_KHZ = {"policy0": 614400, "policy4": 1056000, "policy7": 1190400}
MARK = "SAMPLER "


class PhoneError(Exception):
    pass


class Adb:
    def __init__(self, serial, su="/debug_ramdisk/su"):
        self.serial, self.su = serial, su

    def sh(self, cmd, check=True, timeout=1800):
        p = subprocess.run(["adb", "-s", self.serial, "shell", cmd],
                           capture_output=True, text=True, timeout=timeout)
        if check and p.returncode:
            raise PhoneError(f"failed on the phone ({p.returncode}): {cmd}\n{p.stdout[-800:]}{p.stderr[-800:]}")
        return p.stdout

    def root(self, cmd):
        return self.sh(f"{self.su} -c {shlex.quote(cmd)}")


# ---------------------------------------------------------------- state

STATE_SCRIPT = (
    "for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); "
    "case $t in cpu-*) echo T $t $(cat $z/temp 2>/dev/null);; esac; done; "
    f"for p in 0 4 7; do echo F cpu$p $(cat {CPUFREQ}/policy$p/scaling_cur_freq 2>/dev/null); done; "
    "for q in /sys/class/devfreq/*; do case $q in *l3*|*ddr*) echo F ${q##*/} $(cat $q/cur_freq 2>/dev/null);; esac; done")


def parse_state(text):
    """`T <zone> <millidegrees>` and `F <name> <value>` lines. `hottest_c` is
    the hottest big-core sensor (cpu-1-*); None if none could be read."""
    temps, clocks = {}, {}
    for row in (line.split() for line in text.splitlines()):
        if len(row) != 3 or not row[2].lstrip("-").isdigit():
            continue
        if row[0] == "T":
            temps[row[1]] = int(row[2]) / 1000
        elif row[0] == "F":
            clocks[row[1]] = int(row[2])
    big = [t for name, t in temps.items() if name.startswith("cpu-1-")]
    return {"hottest_c": max(big) if big else None,
            "hottest_any_c": max(temps.values()) if temps else None,
            "clocks": clocks}


def read_state(adb, use_root=True):
    return parse_state(adb.root(STATE_SCRIPT) if use_root else adb.sh(STATE_SCRIPT))


def wait_cool(read, below_c, timeout_s=600, step_s=3, sleep=time.sleep, clock=time.monotonic):
    """The state once the big cores are below `below_c`. Raises if that does
    not happen in time or no temperature can be read: a run never starts hot."""
    end = clock() + timeout_s
    while True:
        s = read()
        if s["hottest_c"] is None:
            raise PhoneError("no core temperature can be read; refusing to run")
        if s["hottest_c"] < below_c:
            return s
        if clock() >= end:
            raise PhoneError(f"still {s['hottest_c']} C after {timeout_s} s (limit {below_c} C)")
        sleep(step_s)


# ---------------------------------------------------------------- clock limits

def limit_commands(limits):
    """Shell commands setting {policy: (min_khz, max_khz)}. The minimum is
    written before and after, so that no write is refused for min > max."""
    return "; ".join(
        f"echo {lo if k == 'min' else hi} > {CPUFREQ}/{p}/scaling_{k}_freq"
        for p, (lo, hi) in limits.items() for k in ("min", "max", "min"))


def read_limits(adb, policies=LOW_KHZ):
    out = {}
    for p in policies:
        lo, hi = adb.root(f"cat {CPUFREQ}/{p}/scaling_min_freq {CPUFREQ}/{p}/scaling_max_freq").split()
        out[p] = (int(lo), int(hi))
    return out


def limits_to_restore(adb, was):
    """`was` with each maximum raised to the hardware's own. On a warm phone
    scaling_max_freq shows Android's temporary heat cap; written back, it
    would stay as a permanent setting. Android's heat control keeps its own
    limit apart from this one and still applies."""
    out = {}
    for p, (lo, hi) in was.items():
        top = int(adb.root(f"cat {CPUFREQ}/{p}/cpuinfo_max_freq"))
        if hi != top:
            print(f"{p}: the maximum was {hi} kHz; {top} kHz will be restored", file=sys.stderr)
        out[p] = (lo, top)
    return out


@contextlib.contextmanager
def interruptible():
    """SIGTERM and SIGHUP raise KeyboardInterrupt, so `finally` blocks run."""
    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


@contextlib.contextmanager
def held_clocks(adb, hold, save_to=None):
    """With `hold`, the CPU limits are held at LOW_KHZ and put back at the end,
    also after an error or Ctrl-C. Without it nothing is written. `save_to`
    keeps the old limits for `--restore` in case this process is killed."""
    if not hold:
        yield None
        return
    was = limits_to_restore(adb, read_limits(adb))
    if save_to:
        save_to.write_text(json.dumps(was))
    with interruptible():
        try:
            adb.root(limit_commands({p: (c, c) for p, c in LOW_KHZ.items()}))
            yield was
        finally:
            restore_limits(adb, was)


def restore_limits(adb, was):
    """Write the old limits back and read them again. A second Ctrl-C is
    ignored while this runs."""
    was = {p: tuple(v) for p, v in was.items()}
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    old = {s: signal.signal(s, signal.SIG_IGN) for s in signals}
    try:
        adb.root(limit_commands(was))
        now = read_limits(adb, was)
        if now != was:
            print(f"note: clock limits read {now} after writing {was}: Android's heat cap, or a refused "
                  "write; a restart of the phone clears the written ones", file=sys.stderr)
    except Exception as e:
        print(f"WARNING: could not restore the clock limits ({e}).\nRun as root on the phone, or restart it:\n"
              f"  {limit_commands(was)}", file=sys.stderr)
        raise
    finally:
        for s, h in old.items():
            signal.signal(s, h)


# ---------------------------------------------------------------- sampled run

def sampled_script(work_dir, command, abort_c):
    """A phone shell script that runs `command` (one process) on cores 4-7,
    follows its VmHWM and the core temperatures from cores 0-3 every 0.2 s,
    and kills it at `abort_c`. The last line starts with MARK."""
    return f"""cd {shlex.quote(work_dir)} || exit 97
taskset -p 0f $$ >/dev/null 2>&1
zones=$(for z in /sys/class/thermal/thermal_zone*; do case "$(cat $z/type 2>/dev/null)" in (cpu-*) echo $z/temp;; esac; done)
taskset f0 {command} >o.out 2>e.txt &
p=$!
m=0; hot=0; killed=0
while :; do
  hwm=
  while read -r k v u; do [ "$k" = VmHWM: ] && hwm=$v; done 2>/dev/null </proc/$p/status
  [ -n "$hwm" ] || break
  [ "$hwm" -gt "$m" ] && m=$hwm
  for z in $zones; do t=0; read -r t 2>/dev/null <$z; [ "${{t:-0}}" -gt "$hot" ] && hot=$t; done
  [ "$hot" -ge {int(abort_c * 1000)} ] && {{ kill $p; killed=1; break; }}
  sleep 0.2
done
wait $p; rc=$?
echo "{MARK}rc=$rc vmhwm_kb=$m max_mc=$hot killed=$killed"
"""


def parse_sampler(text):
    for line in reversed(text.splitlines()):
        if line.startswith(MARK):
            f = dict(kv.split("=", 1) for kv in line[len(MARK):].split())
            kb, mc = int(f["vmhwm_kb"]), int(f["max_mc"])
            return {"rc": int(f["rc"]), "vmhwm_kb": kb or None,
                    "max_c": mc / 1000 if mc else None, "killed": f["killed"] == "1"}
    raise PhoneError(f"no sampler line in: {text[-500:]!r}")


def run_sampled(adb, work_dir, command, abort_c):
    """Run one engine command; returns the sampler's record."""
    r = parse_sampler(adb.sh(sampled_script(work_dir, command, abort_c), check=False))
    if r["killed"]:
        raise PhoneError(f"killed at {r['max_c']} C (limit {abort_c} C): {command}")
    if r["rc"]:
        err = adb.sh(f"tail -c 800 {shlex.quote(work_dir)}/e.txt", check=False)
        raise PhoneError(f"exit {r['rc']}: {command}\n{err}")
    return r


# ---------------------------------------------------------------- engines

def context_for(prompt, gen):
    return (prompt + gen + 255) // 256 * 256


def ours_kv(spec):
    """The K/V type a `FILE [ARGS]` spec runs with: its own `--kv`, else f16,
    llama.cpp's default, which `ours_command` then passes."""
    args = spec.split()[1:]
    named = [value for flag, value in zip(args, args[1:]) if flag == "--kv"]
    return named[-1] if named else "f16"


def ours_command(spec, model, prompt, gen, ctx, out="o.json"):
    """`spec` is `FILE [ARGS]`; the extra arguments go after the fixed ones."""
    file, _, extra = spec.partition(" ")
    cmd = (f"./{shlex.quote(file)} bench --model {shlex.quote(model)} --prompt-tokens {prompt} --gen {gen} "
           f"--ctx {ctx} --workers 4 --reps 1 --warmup 0 --repack --json {out}")
    if "--kv" not in extra.split():
        cmd += " --kv f16"
    return f"{cmd} {extra}".rstrip()


def llama_command(file, model, ids_file, gen, ctx):
    return (f"./{shlex.quote(file)} --model {shlex.quote(model)} --tokens-file {ids_file} "
            f"--context {ctx} --threads 4 --gen {gen} --warmup 0")


def parse_ours(text):
    """(run, record) of a bmllm schema-v2 bench record."""
    d = json.loads(text)
    if d.get("failure"):
        raise PhoneError(f"bmllm reported a failure: {d['failure']}")
    return d["runs"][0], d


def parse_llama(text):
    d = json.loads(text.strip().splitlines()[-1])
    if d.get("schema") != "phase22-llamacpp-tokens-v1":
        raise PhoneError("not a llamacpp-tokens record")
    return d, d
