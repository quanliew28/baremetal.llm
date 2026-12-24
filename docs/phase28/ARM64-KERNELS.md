# Phase 28: ARM64 matrix kernels

Target: Snapdragon 870 (POCO F3; Cortex-A77 and A55, NEON, dotprod, fp16; no
i8mm, no SVE). Every kernel below gives the same f32 bits as the scalar
reference; differential tests in `backends/aarch64/src/tests.rs` check that.
Phone figures are tok/s at held clocks, two rounds, same token ids. Mac
timings are not used.

## Kernels and layouts

| Weights | Use | Layout | Code | Switch |
|---|---|---|---|---|
| Q4_K, Q6_K | prompt GEMM | GGUF rows, unpacked four at a time | `kquant_fast.rs` | on; `BMLLM_KQUANT=old` |
| Q4_Kx4, Q6_Kx4 | prompt GEMM and reply GEMV | four rows interleaved at load | `kquant_fast.rs` | on; `BMLLM_KREPACK=0` |
| Q4_0x4, Q8_0x4 | prompt GEMM, 8 tokens a tile | four rows interleaved at load | `neon.rs` | fallback |
| Q4_0x4, Q8_0x4 | prompt GEMM, 16 tokens a step | the same, plus activations interleaved per call | `x4_il.rs` | on; `BMLLM_GEMM4X4=0`, `bmllm.gemm4x4=off` |

### Q4_K and Q6_K, interleaved

The repack is in place, lossless and the same size. Rows after the last whole
group of four stay in the GGUF layout.

- `Q4_Kx4`, 576 bytes per group block: scales and mins of the four rows,
  then the packed weights, four bytes (eight weights) of each row per 16-byte
  vector.
- `Q6_Kx4`, 840 bytes: the scales, then sixteen groups of three vectors. A
  byte holds one 6-bit weight in its low bits; the fourth weight of each row is
  spread over the three top bit pairs. Unpacking is a mask plus one
  three-input merge, instead of the GGUF low-nibble and high-bit split.

Four rows were chosen over eight because one output vector is four rows, a
16-byte load then holds exactly four weights of each, and the accumulators fit
the 32 registers with a tile of tokens. Eight rows were not built or measured.

The type tag changes on repack, so a repacked tensor cannot be read as a plain
one; `Model::adopt_kx4` needs the proof the repack returns. The repack is used
by the hosted `run`, `bench` and `kbench`, the Android app and the native
kernel. It is not used with the GPU, which reads the file's layout.

### Q4_0 and Q8_0, interleaved activations

The shape follows llama.cpp's `ggml_gemm_q4_0_4x4_q8_0` and
`ggml_gemm_q8_0_4x4_q8_0` (MIT, attribution in `x4_il.rs`): four tokens'
activations are interleaved so one load feeds four tokens, and the 16-token
loop loads each weight block once. llama.cpp uses fused `fmla` for the float
sums; that changes bits here, so the loop uses `fmul` then `fadd`: 16 extra
vector adds per block and 16 tokens.

Per block and 16 tokens × 4 rows the loop has 128 `sdot`, 16 `scvtf`, 32
`fmul`, 16 `fadd` and no spills. From the A77 optimisation guide's port
figures that is about 100 cycles per block (an estimate, not a measurement).

The function's frame is 72.6 KiB (interleave buffer for rows of up to 4096
columns; wider rows use the older kernel). The smallest stacks that can call it
are the native kernel's per-core slots, 256 KiB each; Android app threads have
about 1 MiB and Rust worker threads 2 MiB.

## How prompt work is split

- K types: by rows. A task keeps every token, so weights are unpacked once.
- Q4_0x4 / Q8_0x4 with at least 16 tokens per worker (64 on four): by 16-token
  slices. Each worker reads all weights once and interleaves only its tokens.
- Q4_0x4 / Q8_0x4 below that: by rows. Each task interleaves all tokens once;
  with the 16-token kernel a call takes up to 4096 outputs (`wants_wide_rows`)
  instead of 512, so the interleave is not repeated every 16 rows.
- Reply (one token): by rows, on whole groups of four.

## Phone results

K prompt kernels against the earlier ones: 32 tokens 74.5 → 86.1 (llama.cpp
70.2), 512 tokens 81.2 → 90.0 (76.8).

Interleaved K layouts, Qwen3.5 0.8B Q4_K_M:

| | off | on | llama.cpp |
|---|---|---|---|
| writing after 35 tokens | 23.0 | 29.3 | 23.1 |
| writing after 512 tokens | 22.1 | 26.9 | 18.8–21 |
| reading 35 tokens | 86.2 | 89.6 | 69.3 |
| reading 512 tokens | 90.0 | 91.1 | 74.7 |

4 × 4 GEMM, intrinsics version with 4 tokens a step (commit `d584ceb3`):

| | off | on | llama.cpp |
|---|---|---|---|
| Qwen Q4_0, 32 tokens | 81.9 | 78.5 | 96.0 |
| Qwen Q4_0, 512 tokens | 86.2 | 91.5 | 102.9 |
| SmolLM2 Q8_0, 32 tokens | 397 | 345 | 437 |
| SmolLM2 Q8_0, 512 tokens | 359 | 377 | 421 |

16-token loop with wide row chunks (commit `6eba19f6`), now the default:

| | off | on | llama.cpp |
|---|---|---|---|
| Qwen Q4_0, 32 tokens | 85.0 | 94.9 | 93.0 |
| Qwen Q4_0, 512 tokens | 89.0 | 101.3 | 102.6 |
| SmolLM2 Q8_0, 32 tokens | 374 | 409 | 385 |
| SmolLM2 Q8_0, 512 tokens | 345 | 362 | 419 |

## Rejected

- **Q4_0x4 / Q8_0x4 tile that loads each block once, from separate activation
  rows** (`bb47fc93`) and **row split for these types** (`990edea2`): both were
  slower on the phone and are reverted. SmolLM2 Q8_0 at 512 tokens: 360.1
  before, 335.5 with the tile, 320.1 with the split as well. Qwen Q4_0: 86.3,
  86.2, 82.1. Loading less was not the limit; llama.cpp's gain comes from the
  interleaved activations.
- **4-token interleaved kernel alone** (`d584ceb3`): slower at 32 tokens,
  because the row split repeated the interleave and weights were reloaded every
  four tokens. Replaced by the 16-token loop and wide chunks.
- **Row parts per 16-token slice** (`2ca9ab06`, reverted in `a7e8538e`):
  SmolLM2 Q8_0, 512 tokens, 1 / 4 / 8 parts: 376 / 360 / 357 tok/s; Qwen Q4_0,
  1 / 4 parts: 101.6 / 98.7.
- **Plain four-row interleave of Q6_K** (keeping the GGUF bit split): not
  built; the 6-bit unpack, not the layout, was the cost.

## Last Llama-path round (not yet measured on the phone)

Same logit bits as before the round (`c4198421`), compared on an Apple host.

- The pool reads the clock every 1024 spins, not every 64 (`a9dd20b5`).
- The output layer runs only for the last part of a prompt (`9c1a75fb`).
- K/V rows are converted to f16 with `FCVTN` (`dcaacedb`), on one thread.
- Q/K/V and gate/up of a prompt chunk are one dispatch each (`accef832`).
- SiLU computes `exp` with a multiply; the two gates where that changes the
  result take the divide (`1988dd94`).

## Not done


- Q5_K has a dot-product kernel but no interleaved layout, and its leftover
  prompt rows are scalar. None of the measured models uses it.
- The A55 cores have no kernels of their own.
