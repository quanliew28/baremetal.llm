# Heat and sustained speed

Protections and clock control are unchanged by this phase as far as its commits show. See
[thermal.md](../thermal.md) and [phase25/THERMAL.md](../phase25/THERMAL.md). The one new note there is the longer gap
between Stop checks with larger prompt chunks.

## What the phase 28 runs can and cannot say

- All are short runs. Android comparisons start each run below 50 C (held low clocks) or 48 C (normal clocks) and stop
  at 85 C ([records](../../benchmarks/results/phase28-android)). They say **nothing about sustained speed**; the
  30-minute tests below do.
- Without Android, the hottest sensor reached 47.3 to 54.3 C over the seven boots of the
  [kx4 record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-kx4/README.md) (measured on the phone, CPU
  held 614/1056/1190 MHz, f32 K/V, 2 runs each).
- In one round at 2048 tokens both engines were slow (held low clocks, f16, 5 rounds; cause unknown).
- A higher L3 clock adds heat and has had no long test ([thermal.md](../thermal.md)).

## Sustained results

Tool: `tools/bench/android-sustained.py` ([how to run](LLAMA-CPP-COMPARISON.md#sustained-speed)).

Qwen3.5 0.8B `Q4_K_M`, 512 tokens read and 128 written, one run every 20 s, reading / writing tok/s
([record](../../benchmarks/results/phase28-android/2026-12-25-sustained-qwen-q4km/README.md), VERIFIED ON DEVICE):

| Run | ours | llama.cpp |
|---|---|---|
| minute 1 | 196.9 / 40.3 | 156.3 / 32.9 |
| minute 5 | 193.4 / 39.8 | 156.4 / 32.4 |
| minute 10 | 195.7 / 39.7 | 124.5 / 29.9 |
| minute 30 | 154.8 / 36.1 | 124.6 / 29.9 |
| mean of minutes 2 to 30 | 171.8 / 37.7 | 129.6 / 30.3 |
| Loyal 27B without Android, warm | writing 2.10 to 2.48 | not applicable |
| energy per token | pending: not measured | pending: not measured |

Android was in charge of the clocks. Both engines end at the same limit (1766 / 1862 MHz). Ours holds full reading speed
for about 11 minutes, llama.cpp for about 5. An earlier pair under a cap left behind by our own script is in the record.
An earlier back-to-back pair is in the record too, but is not a fair comparison.
