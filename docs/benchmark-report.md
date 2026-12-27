# baremetal.llm benchmark report — 2026-12-15

> Dated baseline. For the Alpha 2 comparison and its limits see [device results](phase50/README.md).

**Dated snapshot notice (Phase 16–17).** This report covers the 2026-12-15
host/emulator record set only. Later physical Android and bare-metal records
exist under `benchmarks/results/android/` and
`benchmarks/results/alioth-baremetal/`, with paired reports in
`benchmarks/results/compare-2026-12-16-fair*/`; see `docs/STATUS.md` for current status and strict/historical caveats. The
statements below about "no physical-device measurement" describe the
2026-12-15 snapshot, not the current repository.

Status of this report: **HostDevelopment and Emulated (QEMU / Android
emulator) measurements only; no physical-device measurement in this
2026-12-15 snapshot** (the phone was unplugged during that collection). The
primary comparison between the Android edition on the physical POCO F3 and
the physical bare-metal edition was therefore **not yet measured** at that
time and is `N/A` in every field here; nothing below estimates it.

All records were produced by the shared Rust core / schema-v1 runner
(`build_id 0.1.0+g8cd1316c7695-release`, `rustc 1.94.1 (e408947bf
2026-03-25)`, `git_commit 8cd1316c76958551a51b29e85b60808f3f6e236f`).
Raw JSON is committed under `benchmarks/results/`; machine-generated
`benchcmp` output (CSV, Markdown, parity, five SVG charts) is under
`benchmarks/report/`.

## 1. What exists (by evidence level)

| Evidence level | Platform / `boot_env` | Records | Models & work actually run | Location |
|---|---|---:|---|---|
| `host-development` | macOS arm64, `macos-hosted`, backend `aarch64-neon-dotprod-fp16` (plus one `scalar` reference cell) | 74 | `smollm2-135m-q4_0`: full standard matrix (workers `{1,2,4,8}` × prompt `{32,128,512,1024}` × gen `{32,128,256}` = 48 cells, all fit `context_len=2048`; none skipped). `tinyllama-1.1b-q4_0`: documented 19-cell subset — workers `{1,2,4,8}` × prompt `{32,128}` × gen `{32,128}` (16 cells) plus `p512/g32/w4`, `p1024/g32/w4`, `p128/g256/w4` (3 cells); all four workers, all four prompt sizes and all three gen sizes are represented, the other 29 matrix cells were not run because the full matrix was too slow (no context skips). One q8_0 cell set per large model (`p32/g32/w4`), one `scalar` reference cell (`smollm2-135m q4_0 p32/g32/w4`), and 4 host parity references (`stories15M q4_0` and `smollm2-135m q4_0`, prompt 32 / gen 16, workers 1 and 4). All rows: 5 measured runs + 1 warm-up, greedy, fixed work (`stop_at_eos=false`), `context_len=2048` except stories15M `context_len=128`. | `benchmarks/results/host/2026-12-15/` |
| `emulated` | QEMU virt TCG (`qemu-system-aarch64` 11.1.4, `-M virt,gic-version=3 -cpu cortex-a76 -m 2G`), `qemu-virt`, backend `aarch64-neon-dotprod-fp16` | 4 | `stories15M-q4_0` and `smollm2-135m-q4_0`, each with `-smp 1` and `-smp 4`. Fixed by `kernel/src/bench_mode.rs`: 32 prompt tokens, 16 generated tokens, context = model max (128 / 8192), 1 warm-up + 2 measured runs, greedy, fixed work. Both models fit the embed path; all 4 runs passed the thermal gate. | `benchmarks/results/qemu/2026-12-15/` |
| `emulated` | Android 16 API 36 arm64 AVD `bmllm-test` (serial `emulator-5554`, `sdk_gphone64_arm64`, `emu64a/ranchu/goldfish_arm64`, device `android-emulator`), `android-hosted`, backend `aarch64-neon-dotprod-fp16` | 6 | `smollm2-135m-q4_0`: small matrix workers `{1,2,4}` × prompt `{32,128}` × gen `{32}`, `context_len=2048`, 5 measured + 1 warm-up, greedy, fixed work, 5 s cooldown. All 6 cells completed; read-only device/meta snapshots in `meta/`. | `benchmarks/results/android-emulator/2026-12-15/` |
| `physical-device` | POCO F3 (alioth) Android app vs physical bare metal | **0** | not part of this 2026-12-15 snapshot (later physical records are under `benchmarks/results/{android,alioth-baremetal}/2026-12-16-*`) | — |

Total committed records: **84** (74 host-development + 10 emulated). The
older integration-branch QEMU smoke artifact
`benchmarks/results/emulated/qemu-virt-stories15M-q4_0.json` is left
untouched and is not part of these counts.

## 2. Host results — `HostDevelopment` (macOS arm64)

Environment: Apple M5 (10 logical CPUs), macOS 26.6.2, arm64, 24 GiB RAM;
runtime CPU features reported `neon=true fp16=true dotprod=true i8mm=true
sve=false`; compile-time `target_features=neon,fp16,dotprod`; backend
`aarch64-neon-dotprod-fp16` unless noted. Host has no validated thermal or
frequency sensor (`temperature_*`, `cpu_khz_*`, energy are `null` /
`not-measured`). **These are development-host numbers, never hardware
claims.**

All values below are median ± MAD across the 5 measured repetitions; p95 is
the nearest-rank p95. `engine MiB` = `weight_bytes + kv_cache_bytes +
scratch_bytes`.

### 2.1 `smollm2-135m-q4_0` (full 48-cell matrix, 162.999 MiB engine memory)

Worker scaling at prompt 128 / gen 128:

| cell | prefill tok/s (med ± MAD) | decode tok/s (med ± MAD) | TTFT ms (med ± MAD) | TTFT p95 ms | decode ms/tok (med ± MAD) | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| w1 | 458.482 ± 8.663 | 202.410 ± 5.087 | 279.208 ± 5.389 | 290.850 | 4.659 ± 0.119 | 6.376 |
| w2 | 773.487 ± 12.771 | 255.064 ± 3.128 | 165.510 ± 2.778 | 175.202 | 3.874 ± 0.087 | 4.473 |
| w4 | 641.791 ± 3.021 | 156.269 ± 1.973 | 199.470 ± 0.945 | 201.539 | 6.283 ± 0.204 | 7.988 |
| w8 | 503.550 ± 5.463 | 115.754 ± 2.364 | 254.234 ± 2.729 | 268.887 | 8.465 ± 0.516 | 10.167 |

Prompt scaling at w4 / gen 128 (prefill cost grows; memory stays 162.999 MiB
because context is fixed at 2048):

| cell | prefill tok/s | decode tok/s | TTFT ms | TTFT p95 ms | decode ms/tok | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| p32 g128 w4 | 574.040 ± 16.339 | 148.911 ± 7.139 | 55.783 ± 1.541 | 99.512 | 6.499 ± 0.289 | 8.008 |
| p128 g128 w4 | 641.791 ± 3.021 | 156.269 ± 1.973 | 199.470 ± 0.945 | 201.539 | 6.283 ± 0.204 | 7.988 |
| p512 g128 w4 | 417.615 ± 20.196 | 128.157 ± 5.273 | 1226.043 ± 62.310 | 1288.353 | 7.795 ± 0.570 | 10.009 |
| p1024 g128 w4 | 418.841 ± 4.187 | 123.354 ± 1.704 | 2444.871 ± 24.199 | 2782.845 | 8.068 ± 0.224 | 9.059 |

Generation scaling at w4 / prompt 128:

| cell | prefill tok/s | decode tok/s | TTFT ms | TTFT p95 ms | decode ms/tok | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| p128 g32 w4 | 491.741 ± 2.104 | 117.082 ± 2.542 | 260.353 ± 1.097 | 266.335 | 8.656 ± 0.497 | 9.605 |
| p128 g128 w4 | 641.791 ± 3.021 | 156.269 ± 1.973 | 199.470 ± 0.945 | 201.539 | 6.283 ± 0.204 | 7.988 |
| p128 g256 w4 | 551.906 ± 68.425 | 141.455 ± 2.374 | 231.956 ± 25.585 | 269.978 | 6.850 ± 0.513 | 10.598 |

### 2.2 `tinyllama-1.1b-q4_0` (documented 19-cell subset, 680.073 MiB engine memory)

Worker scaling at prompt 128 / gen 128:

| cell | prefill tok/s (med ± MAD) | decode tok/s (med ± MAD) | TTFT ms (med ± MAD) | TTFT p95 ms | decode ms/tok (med ± MAD) | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| w1 | 63.817 ± 0.735 | 32.161 ± 0.160 | 2005.747 ± 22.839 | 2038.653 | 31.309 ± 0.585 | 32.429 |
| w2 | 99.194 ± 0.496 | 46.278 ± 0.169 | 1290.416 ± 6.413 | 1301.841 | 21.471 ± 0.400 | 22.436 |
| w4 | 133.517 ± 1.786 | 55.831 ± 0.485 | 958.703 ± 12.998 | 1004.936 | 17.672 ± 0.451 | 22.069 |
| w8 | 129.527 ± 9.985 | 47.518 ± 2.902 | 988.243 ± 77.345 | 1097.606 | 20.326 ± 1.198 | 28.424 |

Prompt scaling at w4 / gen 32:

| cell | prefill tok/s | decode tok/s | TTFT ms | TTFT p95 ms | decode ms/tok | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| p32 g32 w4 | 140.948 ± 7.536 | 59.673 ± 1.002 | 227.060 ± 12.824 | 239.884 | 16.376 ± 0.472 | 17.957 |
| p128 g32 w4 | 135.641 ± 0.299 | 58.245 ± 1.174 | 943.692 ± 2.075 | 1018.514 | 17.186 ± 0.575 | 21.646 |
| p512 g32 w4 | 91.834 ± 3.793 | 43.110 ± 0.804 | 5575.306 ± 240.172 | 6168.605 | 23.515 ± 1.033 | 34.179 |
| p1024 g32 w4 | 82.780 ± 9.584 | 36.749 ± 3.408 | 12370.126 ± 1283.537 | 14975.561 | 27.148 ± 2.378 | 42.058 |

Gen scaling at w4 / prompt 128:

| cell | prefill tok/s | decode tok/s | TTFT ms | TTFT p95 ms | decode ms/tok | decode p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| p128 g32 w4 | 135.641 ± 0.299 | 58.245 ± 1.174 | 943.692 ± 2.075 | 1018.514 | 17.186 ± 0.575 | 21.646 |
| p128 g128 w4 | 133.517 ± 1.786 | 55.831 ± 0.485 | 958.703 ± 12.998 | 1004.936 | 17.672 ± 0.451 | 22.069 |
| p128 g256 w4 | 135.186 ± 7.615 | 55.591 ± 3.244 | 946.865 ± 50.492 | 1007.516 | 17.540 ± 1.669 | 34.511 |

### 2.3 Host special cells (5 runs each)

| cell | prefill tok/s | decode tok/s | TTFT ms (med ± MAD) | decode ms/tok | engine MiB | runs / gen |
|---|---:|---:|---:|---:|---:|---:|
| `smollm2-135m-q4_0` p32 g32 w4 **aarch64** | 702.538 ± 34.725 | 169.138 ± 4.977 | 45.579 ± 2.368 | 5.721 ± 0.178 | 162.999 | 5 / 32 |
| `smollm2-135m-q4_0` p32 g32 w4 **scalar** | 40.752 ± 4.826 | 26.146 ± 0.801 | 785.271 ± 101.145 | 37.530 ± 2.382 | 162.999 | 5 / 32 |
| `smollm2-135m-q8_0` p32 g32 w4 aarch64 | 581.193 ± 2.633 | 134.498 ± 0.768 | 55.097 ± 0.248 | 7.369 ± 0.198 | 227.124 | 5 / 32 |
| `tinyllama-1.1b-q8_0` p32 g32 w4 aarch64 | 86.582 ± 0.272 | 30.370 ± 0.620 | 369.622 ± 1.161 | 33.745 ± 1.526 | 1204.573 | 5 / 32 |
| `stories15M-q4_0` p32 g16 w1 aarch64 | 6558.889 ± 12.178 | 1787.683 ± 6.457 | 4.898 ± 0.010 | 0.557 ± 0.007 | 19.627 | 5 / 16 |
| `stories15M-q4_0` p32 g16 w4 aarch64 | 9217.365 ± 41.409 | 1173.782 ± 13.898 | 3.490 ± 0.016 | 0.861 ± 0.032 | 19.627 | 5 / 16 |
| `smollm2-135m-q4_0` p32 g16 w1 aarch64 | 506.363 ± 0.471 | 227.336 ± 1.290 | 63.221 ± 0.059 | 4.439 ± 0.026 | 162.999 | 5 / 16 |
| `smollm2-135m-q4_0` p32 g16 w4 aarch64 | 812.248 ± 8.468 | 186.514 ± 1.661 | 39.427 ± 0.415 | 5.308 ± 0.151 | 162.999 | 5 / 16 |

The scalar reference cell is ~17× slower in prefill and ~6.5× slower in
decode than the aarch64 backend on the same host cell (development-host
reference only; both produced identical generated tokens, see §5). Host
`peak_engine_alloc_bytes` is non-null in every host record (e.g.
~95.5 MB above baseline for the 162.999 MiB `context_len=2048` SmolLM2
session); it is an allocator-window metric, not process RSS.

## 3. QEMU results — `Emulated` (`qemu-virt`)

`tools/qemu-bench.sh` with `-M virt,gic-version=3 -cpu cortex-a76 -m 2G
-nographic`, model embedded in the kernel image; 1 warm-up + 2 measured
runs, 32 prompt tokens, 16 generated tokens, context = model max, greedy
fixed work. All 4 runs passed (`failure: null`). `median ± MAD` over **n=2**
runs is sensitive to a single run; treat dispersion as indicative only.

| record | backend | workers | ctx | prefill tok/s | decode tok/s | TTFT ms (med ± MAD) | decode ms/tok (med ± MAD) | engine MiB | runs / gen |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qemu-virt-stories15M-q4_0-smp1` | `aarch64-neon-dotprod-fp16` | 1 | 128 | 226.152 ± 6.583 | 63.123 ± 1.348 | 141.720 ± 4.128 | 15.763 ± 0.535 | 19.627 | 2 / 16 |
| `qemu-virt-stories15M-q4_0-smp4` | `aarch64-neon-dotprod-fp16` | 4 | 128 | 463.981 ± 1.366 | 144.625 ± 12.857 | 69.080 ± 0.204 | 6.439 ± 0.132 | 19.627 | 2 / 16 |
| `qemu-virt-smollm2-135m-q4_0-smp1` | `aarch64-neon-dotprod-fp16` | 1 | 8192 | 13.460 ± 0.083 | 7.722 ± 0.005 | 2377.741 ± 14.715 | 129.367 ± 0.565 | 433.023 | 2 / 16 |
| `qemu-virt-smollm2-135m-q4_0-smp4` | `aarch64-neon-dotprod-fp16` | 4 | 8192 | 34.399 ± 0.668 | 16.277 ± 0.671 | 930.783 ± 18.065 | 59.903 ± 3.619 | 433.023 | 2 / 16 |

QEMU TCG is ~10–100× slower than the development host and ~1000× slower than
the host on the tiny stories15M cell; these are **emulated** numbers, useful
for functional validation and relative shape only, never hardware claims. For
smollm2 the fixed model-max context (8192) allocates a ~433 MiB engine
working set, while `smollm2` still fits the embed path and both `-smp 1` and
`-smp 4` complete the thermal-gated 48-token run.

## 4. Android emulator results — `Emulated` (`android-hosted`)

AVD `bmllm-test` (`sdk_gphone64_arm64`, Android 16 / API 36, `emu64a/ranchu/goldfish_arm64`,
`-gpu swiftshader_indirect`, 4 cores, 4096 MiB), driven by
`tools/bench-android.sh` with `benchmarks/matrix-android-emulator.toml`
(`smollm2-135m-q4_0`, workers `{1,2,4}`, prompt `{32,128}`, gen `{32}`,
`context_len=2048`, 5 measured + 1 warm-up, 5 s cooldown). All 6 cells
completed (`failure: null`, evidence `emulated`).

| cell | prefill tok/s (med ± MAD) | decode tok/s (med ± MAD) | TTFT ms (med ± MAD) | TTFT p95 ms | decode ms/tok (med ± MAD) | decode p95 ms | engine MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| p32 g32 w1 | 348.474 ± 33.245 | 160.569 ± 27.617 | 91.859 ± 7.999 | 195.978 | 5.739 ± 0.681 | 20.241 | 162.999 |
| p32 g32 w2 | 433.323 ± 10.192 | 51.211 ± 1.082 | 73.871 ± 1.697 | 84.776 | 20.027 ± 1.241 | 26.585 | 162.999 |
| p32 g32 w4 | 400.827 ± 63.707 | 28.203 ± 0.910 | 79.860 ± 10.949 | 119.138 | 34.639 ± 2.534 | 42.243 | 162.999 |
| p128 g32 w1 | 550.435 ± 5.258 | 260.196 ± 3.806 | 232.567 ± 2.201 | 237.458 | 3.826 ± 0.080 | 4.210 | 162.999 |
| p128 g32 w2 | 579.646 ± 4.199 | 90.928 ± 1.899 | 220.847 ± 1.588 | 229.251 | 10.912 ± 0.176 | 12.005 | 162.999 |
| p128 g32 w4 | 426.391 ± 3.172 | 29.893 ± 0.130 | 300.218 ± 2.250 | 302.468 | 33.356 ± 0.441 | 34.955 | 162.999 |

The emulator shows strongly degraded decode throughput with `workers > 1`
(and large p32 dispersion); this is an emulated AVD/thread-scheduling
artefact, not a phone result. Battery temperature from `BatteryManager` was
250 tenths °C (25.0 °C) and emulator cpufreq sysfs values are placeholder
values (`2`); they are supplementary only. `device-info`/manifest snapshots
are in `benchmarks/results/android-emulator/2026-12-15/meta/`.

## 5. Cross-platform token parity

`benchcmp` compared the first measured run's greedy `generated` token ids
across all 18 multi-record functional groups sharing
`(model_sha256, quantization, prompt_sha256, output_tokens, sampler,
stop_at_eos)`, ignoring evidence level/device/workers/context/backend
(functional determinism check only). **18/18 groups match, 0 diverge
(first divergence `none`).** The cross-platform (host vs QEMU vs Android
emulator) cases are:

| model / quant | prompt tokens | gen | records compared | platforms / evidence | parity |
|---|---:|---:|---|---|---|
| `smollm2-135m-q4_0` | 32 | 16 | 4 | host w1/w4 (`host-development`), QEMU smp1/smp4 (`emulated`) | identical, 16/16 tokens |
| `smollm2-135m-q4_0` | 32 | 32 | 8 | host aarch64 w1/w2/w4/w8 + host scalar w4, Android emulator w1/w2/w4 | identical, 32/32 tokens |
| `smollm2-135m-q4_0` | 128 | 32 | 7 | host aarch64 w1/w2/w4/w8, Android emulator w1/w2/w4 | identical, 32/32 tokens |
| `stories15M-q4_0` | 32 | 16 | 4 | host w1/w4 (`host-development`), QEMU smp1/smp4 (`emulated`) | identical, 16/16 tokens |

The remaining 14 matching groups are host-only worker/configuration checks
(`smollm2-135m-q4_0` and `tinyllama-1.1b-q4_0` across workers 1/2/4/8):
all identical. Example first tokens: smollm2 prompt-32 begins
`[970, 8342, 288, 260, 5432, 30]` on host, QEMU and Android emulator;
stories15M prompt-32 begins `[3578, 29889, 940, 471, 577, 9796]` on host
and QEMU. **Primary hardware parity (Android physical vs physical bare
metal) is `not yet measured — physical device required` and `N/A`.**

## 6. Confounders and limits

- **No physical-device evidence in this 2026-12-15 snapshot.** The POCO F3
  was unplugged for this collection; no adb, fastboot, flashing or device
  modification was performed. All primary Android-physical vs
  physical-bare-metal fields here are `N/A`. Later committed physical records
  and matched comparisons are in `benchmarks/results/compare-2026-12-16-fair*/`; this report's host/QEMU/emulator numbers are
  historical and not affected by them.
- **Host (`HostDevelopment`).** macOS arm64 Apple M5 shared with the
  desktop/OS; no validated thermal/frequency sensors (`temperature_*`,
  `cpu_khz_*`, `energy_*` are `null` / `not-measured`), background load not
  controlled, static CPU feature set `neon/fp16/dotprod/i8mm`; worker scaling
  is non-monotonic (e.g. smollm2 p128g128 decode w1 202, w2 255, w4 156,
  w8 116 tok/s; tinyllama 32/46/55.8/47.5) reflecting host scheduling,
  thread-pool overhead and heterogeneous cores — do not read an optimal
  worker count from it. `context_len=2048` was fixed for the matrix (fits
  max `1024+256`; SmolLM2 supports 8192, TinyLlama 2048); every repetition
  allocates a fresh `Session`; model load occurs once per record. Host
  results verify instrumentation and relative trends only.
- **Host matrix coverage.** SmolLM2 q4_0 ran all 48 cells; TinyLlama q4_0
  ran 19 documented cells (16 base cells plus `p512/g32/w4`,
  `p1024/g32/w4`, `p128/g256/w4`), not the remaining 29 cells, because the
  full 48-cell matrix would have taken much longer. No cell was skipped for
  context because `1024+256 <= 2048`.
- **QEMU (`Emulated`).** QEMU TCG on the same host CPU; virtual timer, no
  physical thermal/frequency sensors (`N/A`); `kernel/src/bench_mode.rs`
  fixes 32 prompt / 16 gen / 1 warm-up + 2 measured runs, context = model
  max, workers from `-smp 1`/`-smp 4`. TCG timings vary run-to-run and are
  not hardware measurements; smollm2 context 8192 raises engine memory to
  ~433 MiB.
- **Android emulator (`Emulated`).** AVD `bmllm-test` on the shared host; no
  physical thermal/frequency control; `BatteryManager`/sysfs readings are
  supplementary (emulator cpufreq sysfs shows placeholder values);
  `evidence: emulated`, `device: android-emulator`. Decode throughput drops
  sharply with `workers > 1` on the emulator; small 6-cell matrix with 5 s
  cooldown; timings are never hardware claims.
- **Sampling and statistics.** Greedy sampler (`temperature=0`, `top_k=0`,
  `top_p=1`, `seed=0`), fixed work (`stop_at_eos=false`), 5 measured + 1
  warm-up (host/emulator) or 2 measured + 1 warm-up (QEMU). Tables report
  median and MAD/p95; raw per-run JSON is retained. Energy was not measured
  (`energy_method: not-measured`, `energy_joules: null`). Models were
  fetched/quantized by `tools/models/fetch.sh` from pinned upstream
  revisions; mixed per-tensor quantizations appear as e.g. `f32,q4_0`.
- **Token parity is functional only.** Identical greedy token ids across
  host/QEMU/Android-emulator demonstrate deterministic work definition and
  shared core/weight handling; they say nothing about relative speed on
  physical hardware.

## 7. Exact phone-day procedure (both editions, one command each)

**Android edition (physical phone; one command).** With the phone unlocked
and USB debugging authorized (`adb devices` shows `device`, battery >50 %,
other workloads closed; the script itself is read-only and never roots,
changes settings, or touches the bootloader):

```sh
tools/bench-android.sh \
  --serial <PHONE_SERIAL> \
  --model models/smollm2-135m-q4_0.gguf \
  --matrix benchmarks/matrix.toml \
  --cooldown-seconds 10
```

This builds/installs the release APKs if missing, verifies the model SHA-256
on device, writes schema-v1 records to `benchmarks/results/android/<date>/`
(plus read-only `meta/` snapshots), and prints the matching `benchcmp`
command. Compare the phone's `physical-device` Android records against
physical-bare-metal records with:

```sh
cargo run --release -p benchcmp -- \
  --out benchmarks/results/compare-phone \
  --title "alioth Android vs bare metal" \
  benchmarks/results/android/<date> benchmarks/results/baremetal/<date>
```

**Bare-metal edition (physical alioth) — status update.** The paragraph that
originally stood here described the pre-first-boot build-only state of
2026-12-15. Since then `platform/alioth` stage 2, RAM-only boot,
`bmllm.mode=bench`, CRC-framed serial result export and physical Android /
bare-metal runs were committed (`docs/hardware/alioth-first-boot.md`,
`benchmarks/results/alioth-baremetal/2026-12-16-*`,
`benchmarks/results/compare-2026-12-16-fair*/`). Benchmark schema is now v2
with provenance; `tools/benchcmp` is strict by default and requires a
`--historical` opt-in for cross-revision comparisons. The one-command
emulated benchmark remains:

```sh
BMLLM_MODEL_PATH=models/stories15M-q4_0.gguf BMLLM_QEMU_SMP=4 tools/qemu-bench.sh
```

Physical procedure and bootargs are in `docs/deployment.md`; the physical
results and their caveats are in the compare reports above.

## 8. Reproducing this report

```sh
# Models (git-ignored; verified SHA-256 + pinned llama.cpp conversion)
tools/models/fetch.sh

# Host (HostDevelopment; all records use ctx=2048, reps=5, warmup=1,
# backend=aarch64 unless scalar; results committed under
# benchmarks/results/host/2026-12-15/)
cargo build --release -p platform-hosted --bin bmllm
./target/release/bmllm bench --model models/smollm2-135m-q4_0.gguf \
  --prompt-tokens 32 --gen 32 --ctx 2048 --workers 4 --reps 5 --warmup 1 \
  --backend aarch64 --json /tmp/host-cell.json
# Full SmolLM2 q4_0: workers {1,2,4,8} x prompt {32,128,512,1024} x gen {32,128,256}.
# TinyLlama q4_0 subset: base workers {1,2,4,8} x prompt {32,128} x gen {32,128},
# plus p512/g32/w4, p1024/g32/w4 and p128/g256/w4; q8_0 p32/g32/w4 per large
# model; scalar p32/g32/w4; parity refs p32/g16 w1/w4 (stories15M ctx128,
# smollm2 ctx2048).

# QEMU (Emulated, -smp 1 and 4; writes benchmarks/results/emulated/ first,
# records copied to benchmarks/results/qemu/2026-12-15/)
BMLLM_MODEL_PATH=models/stories15M-q4_0.gguf BMLLM_QEMU_SMP=1 tools/qemu-bench.sh
BMLLM_MODEL_PATH=models/stories15M-q4_0.gguf BMLLM_QEMU_SMP=4 tools/qemu-bench.sh
BMLLM_MODEL_PATH=models/smollm2-135m-q4_0.gguf BMLLM_QEMU_SMP=1 tools/qemu-bench.sh
BMLLM_MODEL_PATH=models/smollm2-135m-q4_0.gguf BMLLM_QEMU_SMP=4 tools/qemu-bench.sh

# Android emulator (Emulated; AVD bmllm-test registered as emulator-5554)
emulator -avd bmllm-test -no-window -no-audio -no-boot-anim \
  -gpu swiftshader_indirect -memory 4096 -cores 4 \
  -no-snapshot-load -no-snapshot-save
tools/bench-android.sh --serial emulator-5554 \
  --model models/smollm2-135m-q4_0.gguf \
  --matrix benchmarks/matrix-android-emulator.toml \
  --context-len 2048 --cooldown-seconds 5 \
  --results-dir benchmarks/results/android-emulator/2026-12-15

# Merge and report (all records; primary physical comparison stays N/A)
cargo build --release -p benchcmp
./target/release/benchcmp --out benchmarks/report \
  --title "2026-12-15 host/QEMU/Android-emulator (no physical device)" \
  benchmarks/results/host/2026-12-15 \
  benchmarks/results/qemu/2026-12-15 \
  benchmarks/results/android-emulator/2026-12-15
```

Quality gate for the tooling: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace`, and
`cargo build --release --target aarch64-unknown-none -p benchmark`.
