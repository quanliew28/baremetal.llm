# Reading the prompt

Kernels and layouts are in [ARM64-KERNELS.md](ARM64-KERNELS.md); this page covers how a prompt is cut and run.
All speeds are tok/s, **measured on the phone**.

## Chunk size

The prompt is run in chunks. `prefill_batch_for` (`inference-core`) picks 16 to 64 tokens from model size, workers and
free memory; paged, accelerator and GPU sessions keep 16. `bmllm --batch` and `bmllm.batch=` override it. The rule is in
[thermal.md](../thermal.md#prompt-chunk-and-response-time), with its cost: a longer gap between Stop checks
(**calculated** there: about 11 ms at 16 and 44 ms at 64, at 60 tokens/s on 24 layers).

Qwen3.5 0.8B Q4_K_M, 512 prompt tokens:

| Run | Clocks | K/V | Rounds | 16 | 32 | 64 | 128 |
|---|---|---|---|---:|---:|---:|---:|
| Android, `c263b345` (`sched-km2`) | held low | f32 | 2 | not run | 90.3 | 94.2 | 92.1 |
| without Android, `c263b345` ([record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-kx4/README.md)) | held 614/1056/1190 MHz, L3 614 MHz | f32 | 2 | 81.6 | not run | 93.4 | not run |

**128 was rejected:** it read more slowly than 64. The ceiling is 64. This was measured at one prompt length only, and
8, 256 and 512 were not measured.

## Work done once per chunk

- Q4_K and Q6_K rows are unpacked once for up to 64 prompt tokens.
- Within one prefill call, only the last chunk runs the output layer.
- Attention reads K and V once for several tokens of a head.

The f16 K/V part of the last item mattered at long prompts. Held low clocks, f16 K/V, 2 rounds, Q4_K_M (`at2-km`;
llama.cpp, f16, in the same run):

| Prompt | before (`c263b345`) | after (`49f97dce`) | llama.cpp |
|---:|---:|---:|---:|
| 512 | 89.3 | 92.5 | 76.9 |
| 2048 | 63.9 | 83.3 | 72.6 |

## Llama-family path: not merged

SmolLM2 Q8_0 still runs norms, residual adds and RoPE on one thread. Putting them on the pool, held low clocks, f16 K/V,
2 rounds (`k10-smol`; the builds record `b7e41fe5` without and `91a07b4c` with, neither in the branch history):

| Prompt | reading without | with | writing without | with | llama.cpp reading |
|---:|---:|---:|---:|---:|---:|
| 512 | 364 | 383 | 83.3 | 78.8 | 419 |

It reads faster and writes more slowly. A writing fix and a further join (`3c79c4dc`, branch
`quanliew28/p28-attention`) are **IMPLEMENTED BUT UNBENCHMARKED**.

## Rejected

| Idea | Why |
|---|---|
| chunks of 128 | 92.1 against 94.2 at 64 (table above) |
| first Q4_0x4/Q8_0x4 block-once tile, and splitting those types by rows | slower on the phone; figures in [ARM64-KERNELS.md](ARM64-KERNELS.md#rejected) |
| three writing cores (`w3`, `sched-km2`: held low, f32, 2 rounds) | writing 17.2 against 21.9 with four (both at chunk 64) |
| also skipping the output layer in every prefill call that does not end the prompt (tried on the Llama path) | it left stale scores after a cancel, which existing tests expect to be current |
