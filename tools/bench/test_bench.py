#!/usr/bin/env python3
"""Unit tests for the phone benchmark scripts (standard library only).

Every number, temperature, report and record below is SYNTHETIC: made up to
exercise the parsing and arithmetic. None of it was measured on any device.
"""
import contextlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchstats  # noqa: E402
import perfparse  # noqa: E402
import phonelib as pl  # noqa: E402
import roofline  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load("android-vs-llamacpp")
profile = load("android-profile")
sustained = load("android-sustained")

SYNTHETIC_STATE = "T cpu-1-0-usr 41000\nT cpu-0-0-usr 39000\nF cpu4 1056000\nF 18590000.qcom,l3-cpu0 806400000\nT junk\n"
SYNTHETIC_REPORT = """Cmdline: synthetic
Arch: arm64
Event: cpu-cycles:u (type 0, config 0)
Samples: 4

Overhead,Sample,Tid,Command,Symbol
700,7,10,bmllm,kernel
200,2,11,bmllm-worker-0,kernel
50,1,10,bmllm,sha256_transform
50,1,10,bmllm,"norm<a, b>"
"""
SYNTHETIC_STAT = """Performance counter statistics:

          1,000,000  cpu-cycles:u              # 1.0 GHz          (100%)
          2,500,000  instructions:u            # 0.4 cycles per instruction (80%)

Total test time: 1.0 seconds.
"""


class Stats(unittest.TestCase):
    def test_summary(self):
        s = benchstats.summarize([1, 2, 3, 4, 10, None])
        self.assertEqual((s["n"], s["median"], s["mean"], s["min"], s["max"]), (5, 3, 4, 1, 10))
        self.assertAlmostEqual(s["stdev"], 12.5 ** 0.5)
        half = 2.7764 * 12.5 ** 0.5 / 5 ** 0.5
        self.assertAlmostEqual(s["ci95_low"], 4 - half)
        self.assertAlmostEqual(s["ci95_high"], 4 + half)

    def test_too_few_for_interval_and_empty(self):
        self.assertIsNone(benchstats.summarize([1, 2])["ci95_low"])
        self.assertIsNone(benchstats.summarize([])["median"])
        self.assertIsNone(benchstats.summarize([5])["stdev"])

    def test_percentile(self):
        self.assertEqual(benchstats.percentile(list(range(1, 21)), 0.95), 19)
        self.assertEqual(benchstats.percentile([3], 0.95), 3)
        self.assertIsNone(benchstats.percentile([], 0.95))


class Parsing(unittest.TestCase):
    def test_state(self):
        s = pl.parse_state(SYNTHETIC_STATE)
        self.assertEqual((s["hottest_c"], s["hottest_any_c"]), (41.0, 41.0))
        self.assertEqual(s["clocks"]["cpu4"], 1056000)
        self.assertIsNone(pl.parse_state("")["hottest_c"])

    def test_sampler(self):
        r = pl.parse_sampler("noise\nSAMPLER rc=0 vmhwm_kb=2048 max_mc=51500 killed=0\n")
        self.assertEqual((r["vmhwm_kb"], r["max_c"], r["killed"]), (2048, 51.5, False))
        self.assertIsNone(pl.parse_sampler("SAMPLER rc=1 vmhwm_kb=0 max_mc=0 killed=0")["vmhwm_kb"])
        with self.assertRaises(pl.PhoneError):
            pl.parse_sampler("nothing")

    def test_sampler_script_is_valid_shell(self):
        if not shutil.which("sh"):
            self.skipTest("no sh")
        script = pl.sampled_script("/data/x y", "./bmllm bench --json o.json", 85)
        subprocess.run(["sh", "-n"], input=script, text=True, check=True)

    def test_records(self):
        ok = {"runs": [{"prefill_ns": 1}], "failure": None}
        self.assertEqual(pl.parse_ours(json.dumps(ok))[0]["prefill_ns"], 1)
        with self.assertRaises(pl.PhoneError):
            pl.parse_ours(json.dumps({"failure": "x", "runs": []}))
        with self.assertRaises(pl.PhoneError):
            pl.parse_llama('{"schema":"other"}')

    def test_report_and_difference(self):
        rows = perfparse.parse_report(SYNTHETIC_REPORT)
        self.assertEqual(rows[3], {"tid": 10, "comm": "bmllm", "symbol": "norm<a, b>", "samples": 1, "period": 50})
        short = [{**r, "period": r["period"] // 10} for r in rows]
        d = perfparse.per_token(rows, short, 9)
        self.assertAlmostEqual(d["by_symbol"]["kernel"], (900 - 90) / 9)
        self.assertNotIn("sha256_transform", d["by_symbol"])
        self.assertEqual(d["load_symbol_cycles_long"], 50)
        self.assertEqual(set(d["by_thread"]), {"bmllm#1", "bmllm-worker-0#1"})

    def test_report_refuses_percentages(self):
        with self.assertRaises(perfparse.ProfileError):
            perfparse.parse_report("Overhead,Sample,Tid,Command,Symbol\n70.00%,7,1,a,f\n")
        with self.assertRaises(perfparse.ProfileError):
            perfparse.parse_report("no header here")

    def test_stat(self):
        s = perfparse.parse_stat(SYNTHETIC_STAT)
        self.assertEqual(s["cpu-cycles"], (1000000, 100.0))
        self.assertEqual(s["instructions"], (2500000, 80.0))
        self.assertEqual(perfparse.parse_stat("<not supported> raw-x:u"), {})


class FakeAdb:
    """A phone that answers from memory. SYNTHETIC timings."""

    def __init__(self, fail_after=None, temp=40000):
        self.commands, self.runs, self.fail_after, self.temp = [], 0, fail_after, temp
        self.limits = {p: [300000, 2000000] for p in pl.LOW_KHZ}
        self.last = None

    def root(self, cmd):
        self.commands.append(cmd)
        if cmd.startswith("cat ") and "scaling_min_freq" in cmd:
            p = re.search(r"policy\d", cmd).group()
            return " ".join(map(str, self.limits[p]))
        if cmd.endswith("cpuinfo_max_freq"):
            return "2000000"
        if cmd.startswith("echo "):
            for v, p, k in re.findall(r"echo (\d+) > \S+/(policy\d)/scaling_(min|max)_freq", cmd):
                self.limits[p][k == "max"] = int(v)
            return ""
        return f"T cpu-1-0-usr {self.temp}\nF cpu4 1056000\n"

    def sh(self, cmd, check=True, timeout=0):
        self.commands.append(cmd)
        if "SAMPLER" in cmd:
            self.runs += 1
            if self.fail_after is not None and self.runs > self.fail_after:
                raise KeyboardInterrupt("synthetic Ctrl-C")
            self.last = "llama" if "llamacpp" in cmd else "ours"
            return "SAMPLER rc=0 vmhwm_kb=1024 max_mc=45000 killed=0\n"
        run = {"prefill_ns": 10**9, "ttft_ns": 10**9, "token_latencies_ns": [10**8] * 3, "generated": [1, 2, 3, 4]}
        if cmd.startswith("cat ") and cmd.endswith("o.json"):
            return json.dumps({"runs": [run], "failure": None, "config": {"prompt_tokens": [5, 6]},
                               "git_commit": "synthetic"})
        if cmd.startswith("cat ") and cmd.endswith("o.out"):
            return json.dumps({**run, "schema": "phase22-llamacpp-tokens-v1", "kv_type": "f16"})
        if "sha256sum" in cmd:
            return "ab" * 32 + "  f\n"
        return ""


ARGS = ["--serial", "S", "--dir", "/d", "--ours", "base=bmllm", "--llama", "llamacpp-tokens",
        "--model", "/m.gguf", "--prompts", "32,64", "--gen", "4", "--rounds", "5"]


class Campaign(unittest.TestCase):
    def run_compare(self, fake, out, extra=()):
        with mock.patch.object(pl, "Adb", lambda *a: fake), contextlib.redirect_stdout(io.StringIO()):
            return compare.main([*ARGS, "--out", str(out), *extra])

    def test_plan_rotates_and_starts_with_ours(self):
        a = compare.parse_args([*ARGS, "--out", "x"])
        runs = compare.plan(a)
        self.assertEqual(len(runs), 2 * 1 * 5 * 2)
        self.assertEqual([r[3] for r in runs[:4]], ["base", "llama", "llama", "base"])
        self.assertEqual(runs[10][4], "ours")

    def test_full_run_restores_limits_and_writes_outputs(self):
        fake = FakeAdb()
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_compare(fake, d), 0)
            self.assertEqual(fake.limits, {p: [300000, 2000000] for p in pl.LOW_KHZ})
            r = json.loads((Path(d) / "results.json").read_text())
            self.assertTrue(r["meta"]["complete"])
            self.assertEqual(r["meta"]["model_sha256"], "ab" * 32)
            e = r["summary"][0]
            self.assertEqual((e["rounds"], e["prefill_tok_s"]["median"], e["decode_tok_s"]["median"]), (5, 32.0, 10.0))
            self.assertEqual(e["peak_mib"]["max"], 1.0)
            self.assertIn("same as llama.cpp", (Path(d) / "summary.md").read_text())
            self.assertIn("K/V cache type: base f16, llama f16.", (Path(d) / "summary.md").read_text())
            self.assertEqual(len((Path(d) / "runs.csv").read_text().splitlines()), 21)

    def test_a_heat_cap_is_not_written_back(self):
        fake = FakeAdb()
        for p in fake.limits:
            fake.limits[p][1] = 1500000  # what a warm phone reports
        with contextlib.redirect_stderr(io.StringIO()):
            with pl.held_clocks(fake, True):
                pass
        self.assertEqual(fake.limits, {p: [300000, 2000000] for p in pl.LOW_KHZ})

    def test_interrupt_restores_limits_and_keeps_rows(self):
        fake = FakeAdb(fail_after=3)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(KeyboardInterrupt):
                self.run_compare(fake, d)
            self.assertEqual(fake.limits, {p: [300000, 2000000] for p in pl.LOW_KHZ})
            r = json.loads((Path(d) / "results.json").read_text())
            self.assertEqual((len(r["runs"]), r["meta"]["complete"]), (3, False))

    def test_free_clocks_writes_nothing(self):
        fake = FakeAdb()
        with tempfile.TemporaryDirectory() as d:
            self.run_compare(fake, d, ["--free-clocks"])
        self.assertFalse([c for c in fake.commands if "scaling_min_freq" in c or "scaling_max_freq" in c])

    def test_hot_phone_is_never_run(self):
        fake = FakeAdb(temp=90000)
        with self.assertRaises(pl.PhoneError):
            pl.wait_cool(lambda: pl.read_state(fake), 45, timeout_s=0)
        with self.assertRaises(pl.PhoneError):
            pl.wait_cool(lambda: {"hottest_c": None}, 45)
        self.assertEqual(fake.runs, 0)

    def test_kv_type_is_f16_unless_the_engine_names_one(self):
        for spec, kv in (("bmllm", "f16"), ("bmllm --batch 32", "f16"), ("bmllm --kv f32", "f32"),
                         ("bmllm --kv q8_0 --batch 32", "q8_0")):
            cmd = pl.ours_command(spec, "/m.gguf", 32, 4, 256).split()
            self.assertEqual(cmd.count("--kv"), 1, spec)
            self.assertEqual(cmd[cmd.index("--kv") + 1], kv, spec)
            self.assertEqual(pl.ours_kv(spec), kv, spec)

    def test_dry_run_needs_no_phone(self):
        out = io.StringIO()
        with mock.patch.object(pl, "Adb", side_effect=AssertionError), contextlib.redirect_stdout(out):
            self.assertEqual(compare.main(["--dry-run", "--ours", "a=bmllm", "--llama", "l"]), 0)
        self.assertIn("--prompt-tokens 4096 --gen 512", out.getvalue())


class Sustained(unittest.TestCase):
    def test_per_minute(self):
        runs = [{"end_s": 10, "prefill_tok_s": 70, "decode_tok_s": 10, "busy_s": 6, "max_c": 50},
                {"end_s": 130, "prefill_tok_s": 60, "decode_tok_s": None, "busy_s": 6, "max_c": 60}]
        samples = [{"at_s": 5, "hottest_c": 55, "clocks": {"cpu4": 100}}]
        rows = sustained.per_minute(runs, samples, 2)
        self.assertEqual((rows[0]["runs"], rows[0]["hottest_c"], rows[0]["busy"]), (1, 55, 0.1))
        self.assertEqual(rows[0]["clocks_median"], {"cpu4": 100.0})
        # A run that ends past the last minute still counts in it.
        self.assertEqual((rows[1]["runs"], rows[1]["read_tok_s"], rows[1]["write_tok_s"]), (1, 60.0, None))


class Roofline(unittest.TestCase):
    def test_bounds(self):
        base = {"rows": 8, "cols": 32, "weight_bytes": 8000, "activation_bytes": 10, "output_bytes": 10, "tokens": 1}
        micro = {
            "bandwidth": [{"op": "read", "bytes": 8000, "threads": 4, "gb_s": 10.0}],
            "rounds": [{"workers": 4, "warm_ns": 100.0, "asleep_ns": 5000.0}],
            "kernels": [
                {**base, "type": "A", "size": "hot", "threads": 1, "ns": 400.0},
                {**base, "type": "A", "size": "hot", "threads": 4, "ns": 100.0},
                {**base, "type": "A", "size": "large", "threads": 4, "ns": 900.0},
                {**base, "type": "B", "size": "hot", "threads": 1, "ns": 5000.0},
            ],
        }
        rows = {(r["type"], r["size"]): r for r in roofline.analyse(micro, ghz=1.0)}
        # 100 ns measured and a 100 ns round: waiting.
        self.assertEqual(rows["A", "hot"]["bound"], "waiting")
        self.assertEqual(rows["B", "hot"]["bound"], "compute")
        # 8020 bytes at 10 GB/s is 802 ns of 900: memory.
        self.assertEqual(rows["A", "large"]["bound"], "memory")
        self.assertAlmostEqual(rows["A", "large"]["memory_share"], 802 / 900)
        self.assertEqual(rows["A", "large"]["cycles"], 900.0)


if __name__ == "__main__":
    unittest.main()
