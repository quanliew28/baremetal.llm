# Phase 28 results against the targets

All speeds are tok/s, **measured on the POCO F3**, four threads on the four fast cores. "Read" is the prompt, "write" is
the reply. llama.cpp is commit `5f5aa6d` with its default f16 K/V, same model file and prompt ids.

**Clocks.** "Low" is held at 614/1056/1190 MHz. "Normal" is the phone's own clock control. The targets are compared with
normal-clock rows only; never compare a low row with a normal row. Rows with 2 rounds are first measurements, not
confidence-tested ones. Targets for reading and writing are "initial / stretch".

Competitive targets: at least 10 % faster reading and 15 % faster writing than llama.cpp.

## Qwen3.5 0.8B Q4_K_M

Android, f16 K/V, 5 rounds, medians. Normal clocks: the final version ([record](../../benchmarks/results/phase28-android/2026-12-25-normal-clocks-final/README.md)). Low clocks: `696090db`.

| Clocks | Prompt | Read: ours / llama | Write: ours / llama | Target read / write | Status |
|---|---:|---|---|---|---|
| normal | 32 | 175.1 / 130.9 | 41.5 / 36.5 | 165 / 200 and 40 / 45 | VERIFIED ON DEVICE: initial targets met, stretch not |
| normal | 512 | 195.3 / 156.5 | 40.4 / 33.3 | 165 / 200 and 40 / 45 | VERIFIED ON DEVICE: initial targets met, stretch not |
| normal | 2048 | 175.0 / 148.8 | 36.1 / 27.9 | | VERIFIED ON DEVICE |
| low | 32 | 92.6 / 71.6 | 29.7 / 23.6 | | VERIFIED ON DEVICE |
| low | 512 | 93.6 / 76.8 | 28.7 / 21.3 | | VERIFIED ON DEVICE |
| low | 2048 | 83.8 / 72.0 | 24.5 / 17.8 | | VERIFIED ON DEVICE |

Mean lead over llama.cpp, paired by round, at normal clocks: reading +33 %, +25 % and +18 % (met); writing +14 %, +21 %
and +29 % (at 32 tokens just under 15 %). Over 30 minutes: +33 % reading, +24 % writing
([THERMAL-SUSTAINABILITY.md](THERMAL-SUSTAINABILITY.md)). Low-clock
[record](../../benchmarks/results/phase28-android/2026-12-24-qwen-q4km-f16-low/README.md). Replies match llama.cpp at 512
and 2048; at 32 they part at a near-tie ([CORRECTNESS.md](CORRECTNESS.md)).

Without Android (no llama.cpp there). `8b276a8a`, f32 K/V, low clocks, L3 1017 MHz, memory clock request 2092, chunk 64,
2 runs, 32 tokens written:

| Prompt | Read | Write | Status |
|---:|---:|---:|---|
| 512 | 96.0 | 29.7 | VERIFIED ON DEVICE ([record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-kx4/README.md)) |
| 2048 | 86.4 | 24.6 | VERIFIED ON DEVICE (same record) |

## Qwen3.5 0.8B Q4_0

Android, low clocks, f16 K/V, 5 rounds, final version ([record](../../benchmarks/results/phase28-android/2026-12-25-smollm2-q40-low-final/README.md)).

| Prompt | Read: ours / llama | Write: ours / llama | Target write | Status |
|---:|---|---|---|---|
| 32 | 96.3 / 95.2 | 35.3 / 31.6 | 50 / 55 (normal clocks) | VERIFIED ON DEVICE; reading level, writing +13 % |
| 512 | 102.1 / 102.7 | 33.9 / 28.0 | | VERIFIED ON DEVICE; reading level, writing +20 % |
| 32, normal clocks | 190.6 / 170.8 | 49.1 / 43.9 | 50 / 55 | VERIFIED ON DEVICE ([record](../../benchmarks/results/phase28-android/2026-12-25-normal-clocks-final/README.md)): target just missed |
| 512, normal clocks | 216.3 / 208.8 | 47.7 / 39.1 | 50 / 55 | VERIFIED ON DEVICE: target missed |

At 32 prompt tokens the reply parts from llama.cpp's at a near-tie ([CORRECTNESS.md](CORRECTNESS.md)). At 512 it
matches.

## SmolLM2 135M Q8_0

Android, low clocks, f16 K/V, 5 rounds, final version ([record](../../benchmarks/results/phase28-android/2026-12-25-smollm2-q40-low-final/README.md)).

| Prompt | Read: ours / llama | Write: ours / llama | Target read | Status |
|---:|---|---|---|---|
| 32 | 403.7 / 398.5 | 99.7 / 83.8 | 900 / 1050 (normal clocks) | VERIFIED ON DEVICE; reading level, writing +17 % |
| 512 | 394.0 / 421.4 | 80.3 / 57.6 | | VERIFIED ON DEVICE; **reading 7 % behind**, writing +36 % |
| 32, normal clocks | 683.3 / 629.7 | 142.2 / 126.2 | 900 / 1050 | VERIFIED ON DEVICE ([record](../../benchmarks/results/phase28-android/2026-12-25-normal-clocks-final/README.md)): target missed |
| 512, normal clocks | 829.9 / 870.3 | 128.4 / 94.0 | 900 / 1050 | VERIFIED ON DEVICE: target missed, 5 % behind llama.cpp |

## LFM3-Omni-2B Q4_0 (without Android)

| Target write | Result |
|---|---|
| 17 / 20 | 18.8 after a short prompt, one run from a cool phone (VERIFIED ON DEVICE: initial target met, stretch not; [record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-lfm3/README.md)). After a 512-token prompt the heat brake lowers it to 10 to 17 |

## Loyal 27B ternary (without Android)

| Target write | Result |
|---|---|
| 3.5 / 4.5, sustained | **not reached**: 2.44 to 2.60 from a cool start, 2.10 to 2.48 warm; heat lowers both the GPU and the CPU clocks (VERIFIED ON DEVICE, [record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-25-loyal/README.md)) |

## Still behind or open

- SmolLM2 Q8_0 reading at 512 tokens: 5 % behind llama.cpp at normal clocks, 7 % at low clocks.
- Under the 10 % reading goal: Q4_0 (+9 % and +4 %). Under the 15 % writing goal: 32-token prompts on both Qwen formats
  (+14 % and +12 %).
- Not reached: Q4_0 writing 50, SmolLM2 reading 900, Loyal 3.5, and every stretch target.
- Not measured: energy per token.
