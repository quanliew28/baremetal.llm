#!/usr/bin/env bash
# Phase 21 Q6 Qwen3.5 Q4_K_M QEMU acceptance (EMULATED): load
# models/qwen3.5-0.8b-q4_k_m.gguf from a 700 MiB FAT32 virtio-blk disk image,
# verify its SHA-256 sidecar, and require prompt/generated token ids to match
# tests/vectors/qwen3.5-0.8b-q4_k_m.json case 1 ("The quick brown fox jumps
# over the lazy dog."), which also equals the hosted aarch64 engine output for
# the same prompt.
#
# Every boot uses `-icount shift=0`, matching tools/qemu-qwen35.sh: guest time
# counts guest work instead of host wall-clock time. The unchanged 30 s
# no-sensor guest budget cannot reach 64 tokens for K-quant decode under QEMU
# TCG (the 4-token default prompt stopped in decode at ~33 emitted tokens with
# TimeBudget), so this stage passes `bmllm.tokens=16` and checks those 16
# tokens exactly. The kernel default remains 64 and thermal/time budgets are
# unchanged.
#
# Paged Q4_K_M with a cache budget below the weight size is NOT SUPPORTED: the
# kernel has no paged model inference mode (resident disk load only).
#
# usage: tools/qemu-kquant.sh   (EMULATED; needs qemu-system-aarch64)
# SKIPs if the model, vector or qemu is absent.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
command -v qemu-system-aarch64 >/dev/null || { echo "SKIP: qemu-system-aarch64 not found"; exit 0; }
disk_model="${BMLLM_KQUANT_MODEL:-models/qwen3.5-0.8b-q4_k_m.gguf}"
vector="tests/vectors/qwen3.5-0.8b-q4_k_m.json"
[ -f "$disk_model" ] || { echo "SKIP: $disk_model missing (run tools/models/fetch.sh)"; exit 0; }
[ -f "$vector" ] || { echo "SKIP: $vector missing"; exit 0; }

tokens=16
work="$root/target/qemu-kquant"
rm -rf "$work"
mkdir -p "$work"
sha="$work/model.gguf.sha256"
if command -v sha256sum >/dev/null; then sum=$(sha256sum "$disk_model" | awk '{print $1}'); else sum=$(shasum -a 256 "$disk_model" | awk '{print $1}'); fi
printf '%s  qwen.gguf\n' "$sum" > "$sha"
image="$work/disk.raw"
echo "qemu-kquant: building 700 MiB FAT32 disk with $disk_model"
tools/mkdisk.sh "$image" --size-mib 700 \
  --add "$disk_model" models/qwen.gguf \
  --add "$sha" models/qwen.gguf.sha256 >/dev/null

export BMLLM_MODEL_PATH="${BMLLM_EMBED_MODEL:-models/stories15M-q4_0.gguf}"
img=$(kernel/mkimage.sh --features embed-model | tail -n 1)
log="$work/qemu.log"

args="bmllm.mode=infer bmllm.thermal=allow-nosensor bmllm.prompt=fox bmllm.tokens=$tokens bmllm.model=models/qwen.gguf"
timeout_s="${BMLLM_QEMU_TIMEOUT:-900}"
python3 - "$log" "$timeout_s" "$image" "$img" "$args" <<'PY'
import subprocess, sys, time
log_path, timeout, image, img, args = sys.argv[1:6]
cmd = [
    "qemu-system-aarch64", "-M", "virt,gic-version=3", "-cpu", "cortex-a76",
    "-smp", "4", "-m", "4G", "-nographic", "-icount", "shift=0",
    "-kernel", img, "-append", args,
    "-global", "virtio-mmio.force-legacy=false",
    "-drive", f"if=none,file={image},format=raw,id=d0",
    "-device", "virtio-blk-device,drive=d0",
]
t0 = time.monotonic()
try:
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=float(timeout))
    out = r.stdout + r.stderr
    rc = r.returncode
except subprocess.TimeoutExpired as e:
    out = (e.stdout or b"") + (e.stderr or b"")
    rc = 124
elapsed = time.monotonic() - t0
open(log_path, "wb").write(out)
open(log_path + ".elapsed", "w").write(f"{elapsed:.1f} {rc}\n")
PY
read -r elapsed rc < "$log.elapsed"
if ! grep -a -q "MODEL_SOURCE file path=models/qwen.gguf .*integrity=verified" "$log"; then
  echo "FAIL: kquant model was not loaded and verified from disk (see $log; elapsed ${elapsed}s rc $rc)"
  grep -a "MODEL_SOURCE" "$log" || tail -n 40 "$log" || true
  exit 1
fi
if grep -a -qi "panic" "$log"; then
  echo "FAIL: kernel panic in log (see $log)"
  grep -a -i "panic" "$log" | head -n 5
  exit 1
fi
if grep -a -q "BMLLM: INFER FAIL\|BMLLM: THERMAL STOP\|BMLLM: THERMAL REFUSED" "$log"; then
  echo "FAIL: inference did not complete cleanly (see $log; elapsed ${elapsed}s rc $rc)"
  grep -a "BMLLM: INFER FAIL\|BMLLM: THERMAL " "$log" || true
  exit 1
fi
if ! grep -a -q "BMLLM: INFER PASS" "$log"; then
  echo "FAIL: missing BMLLM: INFER PASS (see $log; elapsed ${elapsed}s rc $rc)"
  tail -n 40 "$log" || true
  exit 1
fi
grep -a "MODEL_SOURCE\|BMLLM: PROMPT_TOKENS \|BMLLM: TOKENS \|BMLLM: MODEL \|BMLLM: TIMINGS \|BMLLM: INFER PASS" "$log"
python3 - "$log" "$vector" "$elapsed" "$tokens" <<'PY'
import json, re, sys
log_path, vec_path, elapsed, expected_n = sys.argv[1:5]
expected_n = int(expected_n)
text = open(log_path, "rb").read().decode("utf-8", "replace")
vec = json.load(open(vec_path))["cases"][1]
ok = True

def last(tag):
    hits = re.findall(r"BMLLM: " + tag + r" ([0-9,]+)", text)
    return [int(x) for x in hits[-1].split(",")] if hits else None

if f"BMLLM: mode=infer prompt=\"{vec['prompt']}\" tokens={expected_n} " not in text:
    print(f"FAIL: mode line missing expected prompt/tokens={expected_n}")
    ok = False
prompt, gen = last("PROMPT_TOKENS"), last("TOKENS")
if prompt != vec["prompt_tokens"]:
    print(f"FAIL prompt tokens: got {prompt} expected {vec['prompt_tokens']}")
    ok = False
if gen is None:
    print("FAIL: no TOKENS line in log")
    ok = False
else:
    ref = vec["generated"]
    if len(gen) != expected_n:
        print(f"FAIL generated token count: got {len(gen)} expected {expected_n}")
        ok = False
    div = next((i for i, (a, b) in enumerate(zip(gen, ref)) if a != b), None)
    if div is not None:
        print(f"FAIL generated tokens diverge at {div}: got {gen[div]} expected {ref[div]}")
        ok = False
    elif len(gen) >= expected_n:
        print(f"qemu-kquant tokens: prompt={len(prompt)} generated={len(gen)} first-{expected_n} exact match to vector case 1")

# TIMINGS: generated/tokens honored the bootarg cap and decode steps match.
mt = re.search(r"BMLLM: TIMINGS .*prefill_ns=(\d+) decode_ns=(\d+) decode_steps=(\d+) generated=(\d+) tokens=(\d+)", text)
if not mt:
    print("FAIL: missing/unparseable BMLLM: TIMINGS line")
    ok = False
else:
    prefill_ns, decode_ns, decode_steps, generated, tokens = map(int, mt.groups())
    if generated != expected_n or tokens != expected_n or decode_steps != expected_n - 1:
        print(f"FAIL TIMINGS counts: generated={generated} tokens={tokens} decode_steps={decode_steps} expected={expected_n}")
        ok = False
    print(f"qemu-kquant timings: guest prefill_ns={prefill_ns} decode_ns={decode_ns} decode_steps={decode_steps} (icount shift=0)")

# Memory ledger vs the header-only estimator printed at MODEL_SOURCE.
ms = re.search(r"BMLLM: MODEL_SOURCE file path=models/qwen\.gguf .*", text)
ml = re.search(r"memory_ledger: .*", text)
if not ms or not ml:
    print("FAIL: missing MODEL_SOURCE estimator or memory_ledger line")
    ok = False
else:
    est = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", ms.group(0))}
    led = {k: int(v) for k, v in re.findall(r"([a-z_-]+)=(\d+) B", ml.group(0))}
    est_sum = sum(est[k] for k in ("est_weights", "est_kv", "est_runtime", "est_tokenizer", "est_temporary", "est_reserve"))
    if est_sum != est.get("est_total"):
        print(f"FAIL estimator components sum {est_sum} != est_total {est.get('est_total')}")
        ok = False
    state = led.get("kv-cache", 0) + led.get("recurrent-state", 0) + led.get("conv-history", 0)
    scratch = led.get("scratch", 0)
    # Q4_K and Q6_K rows are re-arranged at load and have their own category.
    weights = led.get("weights", 0) + led.get("repacked-weights", 0)
    tokenizer = led.get("tokenizer", 0)
    live = led.get("live", 0)
    peak = led.get("peak", 0)
    checks = [
        ("weights within estimate", weights, est.get("est_weights", 0)),
        ("tokenizer within estimate", tokenizer, est.get("est_tokenizer", 0)),
        ("state total within estimate", state, est.get("est_kv", 0)),
        ("scratch within estimate", scratch, est.get("est_runtime", 0)),
        ("ledger live within estimate total", live, est.get("est_total", 0)),
        ("ledger peak within estimate total", peak, est.get("est_total", 0)),
    ]
    for name, got, limit in checks:
        if not (0 < got <= limit):
            print(f"FAIL memory {name}: got {got} limit {limit}")
            ok = False
    if led.get("lost_bytes") != 0:
        print(f"FAIL heap lost_bytes={led.get('lost_bytes')} (expected 0)")
        ok = False
    cat_sum = weights + tokenizer + state + scratch
    if cat_sum != live:
        print(f"FAIL ledger categories sum {cat_sum} != live {live}")
        ok = False
    mp = re.search(r"BMLLM: PROFILE .*? (\{.*\})", text)
    if not mp:
        print("FAIL: missing/unparseable BMLLM: PROFILE line")
        ok = False
    else:
        prof = json.loads(mp.group(1))
        peak_heap = prof.get("peak_heap_bytes")
        if peak_heap is not None and peak_heap > est.get("est_total", 0):
            print(f"FAIL profile peak_heap_bytes {peak_heap} exceeds est_total {est.get('est_total')}")
            ok = False
        if prof.get("alloc_failures", 1) != 0:
            print(f"FAIL profile alloc_failures={prof.get('alloc_failures')}")
            ok = False
        print(
            "qemu-kquant memory: est_total={} est_kv={} est_runtime={} ledger live={} peak={} "
            "weights={} tokenizer={} state={} scratch={} lost=0 peak_heap={}".format(
                est.get("est_total"), est.get("est_kv"), est.get("est_runtime"),
                live, peak, weights, tokenizer, state, scratch, peak_heap
            )
        )
if not ok:
    sys.exit(1)
print(f"qemu-kquant: PASS (EMULATED, {elapsed}s wall, integrity=verified, {expected_n} tokens exact vs vector case 1 + hosted aarch64)")
PY
echo "qemu-kquant: paged Q4_K_M: NOT SUPPORTED (kernel has no paged inference mode)"
