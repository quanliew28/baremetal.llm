# Memory bandwidth and caches

## Bandwidth on the phone

**Measured on the phone** under Android with `bmllm-micro` (build `04119b4e`;
[record](../../benchmarks/results/phase28-android/2026-12-24-micro.json)). The clocks were not held: the record shows 2246 MHz on the three fast cores and 2746 MHz on the prime core.
One run of the tool. GB/s:

| Buffer | read, 1 thread | read, 4 threads | copy, 1 thread | copy, 4 threads |
|---|---:|---:|---:|---:|
| 256 KiB | 53.9 | 210.7 | 38.5 | 134.4 |
| 9 MiB | 26.8 | 36.1 | 17.2 | 24.3 |
| 64 MiB | 21.4 | 21.8 | 14.0 | 15.6 |

From main memory (64 MiB), four threads read no faster than one. The same record: an empty round of four workers costs
1.2 us when they are awake and 61 us when they sleep.

An older measurement without Android, with a different read loop, is in the
[2026-12-16 record](../../benchmarks/results/alioth-baremetal/2026-12-16-bandwidth-speculation/README.md).

## Bytes per written token

**Calculated** from tensor shapes, not measured: Qwen3.5 0.8B Q4_K_M reads about 290 MB of layer matrices and 143 MB of
output matrix for each written token. At 21.8 GB/s that is about 20 ms, so about 50 tok/s if nothing else limited writing
(both calculated). Treat it as a rough ceiling: it ignores the other reads and writes and any cache reuse.

## The L3 cache clock (without Android)

With the CPU held low, the L3 cache runs slowly too. **Measured on the phone**, Qwen3.5 0.8B Q4_K_M, 512 prompt tokens,
chunk 64, f32 K/V, CPU held 614/1056/1190 MHz, memory clock request 2092, 2 runs:

| L3 | reading tok/s | writing tok/s |
|---|---:|---:|
| 614 MHz (default) | 93.4 | 20.9 |
| 1017 MHz (`bmllm.l3=7`) | 94.8 | 23.3 |

Source: [kx4 record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-kx4/README.md). Longer prompts and the
heat cost: [thermal.md](../thermal.md). The setting is not the default.

## K/V type

f16 K/V takes less memory. It was also much slower at 2048 tokens until attention was changed
([PREFILL-OPTIMIZATION.md](PREFILL-OPTIMIZATION.md#work-done-once-per-chunk)).

## Pending

| Item | State |
|---|---|
| hardware counters (cache and TLB misses, IPC) | pending: the tool exists ([PERFORMANCE-AUDIT.md](PERFORMANCE-AUDIT.md)), no result recorded |
| roofline per kernel | pending: the record above predates the new K kernels in the tool |
| Loyal 27B: bytes per token, CPU and GPU traffic, sustainable ceiling | pending: being measured. File size and memory need: [phase24/MEMORY.md](../phase24/MEMORY.md) |
| LFM3-Omni-2B bytes per token | pending |
