# AArch64 kernels (`backends/aarch64`)

See [backend measurements](PERFORMANCE.md) for the Android CLI comparison and CPU fallback behavior.

Owner: Agent G. Crate: `backend-aarch64` (`#![no_std]`, no allocation, no
dependencies beyond `compute`, `platform-api` and `backend-scalar`). It
implements the frozen `compute::Backend` trait; no frozen signature was
changed. `backends/ounpu` was not created (see
[`ounpu-audit.md`](ounpu-audit.md) §5).

## 1. Feature paths and runtime selection

`Aarch64::new(features: CpuFeatures)` stores the platform's detected features
verbatim. Every method checks `self.features.<flag>` (and
`cfg!(target_arch = "aarch64")`) at runtime before calling a
`#[target_feature]` function:

| Path | Selected when | Kernels using it |
|---|---|---|
| scalar fallback | non-AArch64 target, or `features.neon == false` | all methods delegate to `backend_scalar::Scalar` |
| `aarch64-neon` | `neon` | F32/F16 GEMV (F16 widened in software), Q8_0/Q4_0 GEMV (widening multiply), `quantize_row_q8_0`, `quantize_row_q8_k`, `rmsnorm`, `softmax`, `dot`, `silu_mul`; K matvec/matmul fall back to scalar without DotProd |
| `aarch64-neon-dotprod` | `neon + dotprod` | Q8_0×Q8_0 and Q4_0×Q8_0 GEMV use `SDOT`; Q4_K/Q5_K/Q6_K×Q8_K GEMV/GEMM use the SDOT K kernels; other kernels as NEON |
| `aarch64-neon-fp16` | `neon + fp16` | F16 GEMV widens half weights with hardware `FCVTL`/`FCVTL2` before NEON FMA |
| `aarch64-neon-dotprod-fp16` | all three | combination of the above |
| `aarch64-scalar` | fallback on AArch64 | `name()` reports this when `neon == false` |

`CpuFeatures::i8mm` and `sve` are never consulted: there is no I8MM or SVE
code in this crate, and `name()` never advertises them. The dev Mac has
`i8mm` hardware but tests/benchmarks never enable an I8MM path; the target
POCO F3 reports `asimddp` + `fphp/asimdhp`, no `i8mm`, no SVE
(`docs/hardware/raw/proc-cpuinfo.txt`, device-verified).

`name()` examples: `"aarch64-neon-dotprod"`, `"aarch64-neon-dotprod-fp16"`,
`"aarch64-neon"`, `"aarch64-scalar"`.

## 2. Kernel details and safety

All NEON/FP16/SDOT code lives in `backends/aarch64/src/neon.rs`, in
`unsafe fn`s annotated with `#[target_feature(enable = "neon")]`,
`#[target_feature(enable = "neon,dotprod")]` or
`#[target_feature(enable = "neon,fp16")]`. The safe `Backend` methods are the
only callers; each call is dominated by the runtime feature check. The
`sdot` instruction is emitted with inline `asm!` (`options(pure, nomem,
nostack)`) because `vdotq_s32` is unstable on Rust 1.94; `#[target_feature]`
guarantees the core implements it only when `CpuFeatures.dotprod` was set by
the platform. Every `unsafe` block has a `// SAFETY:` comment and an entry in
[`unsafe-inventory.md`](unsafe-inventory.md).

* **Q8_0×Q8_0 and Q4_0×Q8_0 GEMV (zero-copy GGML blocks):** 4 output rows at
  a time reuse activation block loads. SDOT path: two `sdot` per 32-element
  block → `vaddvq_s32` exact i32 sum. Plain NEON path: `vmull_s8` products;
  Q8_0 widens them to i32 before summation, Q4_0 adds a whole block in i16
  lanes, which cannot overflow (16 products of at most 1920). The Q4_0 GEMV
  multiplies the stored nibbles `0..=15` and takes `8 * sum(x)` off per block.
  Both prefetch the next four rows ([why](#chips-without-dot-product)).
  Elsewhere Q4_0 nibbles are unpacked low/high to i8
  `[-8, 7]` and paired with activation elements `0..16` and `16..32`. Block
  value is `(isum as f32) * (d_w * d_x)`, exactly the scalar expression;
  blocks are accumulated in the same order, so outputs are **bit-identical**
  to scalar in tests (integer block sums exact; only potential f32 summation
  order is allowed to differ by the contract, and here it does not).
* **Q8_K activation quantizer (`quantize_row_q8_k`):** NEON abs-max/abs-sum
  pre-scan, scalar first-maximum sign selection (exact tie behaviour), the
  same GGML magic-add nearest-int (`+ 12_582_912.0`, mask/subtract, `min
  127`) in vector lanes, signed-i8 narrowing, and per-16-element `bsums` via
  `vpaddlq_s8`/`vaddvq_s16`. Zero blocks write `d=qs=bsums=0`; blocks with
  non-finite values, overflowing sum/huge finite values or non-finite
  `iscale`/`d` delegate to `backend_scalar::quantize_row_q8_k`, so all 292
  bytes are **bit-identical** to scalar and the committed oracle vectors.
* **Q4_K/Q5_K/Q6_K × Q8_K GEMV/GEMM:** every integer partial is exact `i32
  SDOT` (Q4_K/Q5_K scale/min sub-blocks; Q6_K unsigned 0..63 weights with
  `qsum_signed = qsum_unsigned - 32 * Σ scale_g * bsum_g`, an exact i32
  identity), followed by the per-super-block f32 update with separate
  multiply and add/sub (no FMA) in the scalar canonical order. Q4_K and
  Q6_K matvec read one row at a time in memory order (one sequential stream),
  reduce the group sums with `vpaddq_s32` and scale them four at a time; on
  the POCO F3 this made Qwen3.5 Q4_K_M decode 1.46x faster than the earlier
  four-row version (phase 22). Q4_K matmul
  tiles four tokens × four rows so each weight unpack is shared by four
  tokens and each activation load by four rows. Q5_K (qh fifth bit)
  uses four-row matvec; Q5_K and Q6_K (mask-only high-bit unpack) use
  four-token matmul tiles with scalar canonical tails. Non-DotProd K paths delegate to
  scalar. All matvec/matmul outputs are **bit-identical** (`to_bits()`) to
  scalar, and batched matmul is bit-identical per token to matvec.
* **F32 GEMV:** NEON FMA, four independent accumulators per row, 16-element
  unroll, scalar tail. **F16 GEMV:** software-widened NEON FMA path (for
  cores without `fp16`) and a `#[target_feature(enable = "neon,fp16")]` path
  using hardware `vcvt_f32_f16`/`vcvt_high_f32_f16` widening + NEON FMA.
* **`quantize_row_q8_0`:** NEON load/abs/max, scalar `f32_to_f16(d)`, vector
  multiply by `id`, `vcvtaq_s32_f32` (round-to-nearest ties-away, equal to
  scalar `roundf`), narrowing stores. Blocks with non-finite input, or a
  subnormal scale whose reciprocal overflows (e.g. `1e-42` values), delegate
  to `backend_scalar::quantize_row_q8_0`, so output is **bit-identical** to
  scalar for all tested inputs including zeros, −0.0, subnormals, `±inf`,
  NaN and exact half ties.
* **`rmsnorm`:** NEON FMA sum of squares, scalar `sqrtf` scale, NEON
  `(x * scale) * weight` (two multiplies, matching scalar order per element).
* **`softmax`:** NEON max, vectorised exp (`exp_ps`), vector sum and scale.
* **`exp_ps`:** vectorised implementation of the same Cody–Waite algorithm
  as the shared scalar `compute::math::expf` (re-exported as
  `backend_scalar::expf`; moved there per audit H-N3/H-A5) (range reduction
  with `LN_2`/`LN2_HI`/`LN2_LO`,
  degree-7 Taylor, two-step `2^k` scaling, same `>88.72 -> inf`,
  `<-103.97 -> 0` thresholds, NaN propagates). Measured against
  `compute::math::expf` over `[-103.9, 88.72]` at 0.01 spacing (plus ±0.25
  offsets): `max relative error = 0` (bit-identical on the grid) in both
  debug and release test profiles; the test asserts `<= 1e-5` relative and
  checks special values. Documented bound: relative error `<= 1e-5`; measured
  max `0` on the grid (unproven outside it).
* **`dot`:** four NEON FMA accumulators, 16-element unroll, scalar tail.
* **`silu_mul`:** vectorised `g / (1 + exp_ps(-g)) * up`, scalar tail with
  `backend_scalar::expf`.
* **`axpy`:** forwards to `backend_scalar::Scalar.axpy`. A NEON FMA
  implementation (4-vector unroll) was written, validated and benchmarked;
  it measured 0.84–1.02x of scalar across runs (the scalar loop is
  auto-vectorised by LLVM and the operation is memory-bandwidth bound), so it
  was removed per the "remove any optimisation that is not faster" rule.
  The parity test keeps a tolerance formula even though the path is
  currently bit-identical.

## 3. Tests and tolerances

`cargo test -p backend-aarch64` runs `src/tests.rs` against
`backend_scalar::Scalar`. Each test constructs `Aarch64` with only one
feature combination set (`scalar`, `neon`, `neon+dotprod`, `neon+fp16`,
`neon+dotprod+fp16`, and `+i8mm` ignored) and skips a path only if the
AArch64 test host lacks that hardware feature (on this Mac all paths ran; on
non-AArch64 all paths fall back to scalar and run).

Matrix coverage: types `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`,
`Q6_K`; cols `32`, `4096`, `11008` for legacy types and `256`, `512`, `1024`,
`2048`, `3584`, `4096` (256-multiple) for K types; rows `1`, `3`, `4`, `5`,
`7`, `13`, `65`; all token counts `1..=17` plus `33`, `64`; ranges including
whole matrix, single row, odd row counts and misaligned non-zero starts; F32/
F16 extra col tails `1..=65`; Q4_0 extreme nibbles (`0x00`, `0xFF`, `0x80`,
`0x7F`) with rows=5; K quantizer/weight tie/zero/min/max-extreme blocks from
the committed `tests/vectors/kquant_vectors.json` (`backend-aarch64/tests/
kquant_vectors.rs` checks Q8_K bytes, single-block matvec/matmul oracle bits
and assembled multi-row/multi-token extreme matrices). Quantizer sizes `32`
through `11008` (Q8_0) and 256-multiple blocks plus zero, ties, subnormals,
inf/NaN and huge finite values (Q8_K). Vector kernels lengths `0..4096`.

Documented tolerances (relative to scalar; formulas in `tests.rs`):

| Kernel | Tolerance |
|---|---|
| Q8_0/Q4_0/Q4_K/Q5_K/Q6_K matvec and matmul | bit-identical (`to_bits`) |
| `quantize_row_q8_0`, `quantize_row_q8_k` | bit-identical bytes |
| F32/F16 matvec | `abs <= 1e-4 * Σ|w_c x_c| + 1e-5` |
| `rmsnorm` | `abs <= 1e-4 * |scalar| + 1e-6` |
| `softmax` | `abs <= 2e-5` |
| `dot` | `abs <= 1e-4 * Σ|a_i b_i| + 1e-6` |
| `silu_mul` | `abs <= 1e-4 * max(1, |scalar|)` |
| `axpy` | `abs <= 1e-4 * (|a x_i| + |y_i|) + 1e-6` (currently bit-identical) |
| `exp_ps` | relative `<= 1e-5` (measured max 0 on grid) |

Build/fallback verification: `cargo build --release --target
aarch64-unknown-none -p backend-aarch64` compiles the `#![no_std]` crate for
bare metal; `cargo check --target x86_64-unknown-linux-gnu -p
backend-aarch64 --all-targets` compiles cleanly with the entire NEON module
`cfg`-ed out and every path falling back to scalar (not executed on x86_64
here).

## 4. Host micro-benchmarks (HostDevelopment evidence only)

Command:

```text
cargo run --release -p backend-aarch64 --example kbench
```

Host: Apple M5 (aarch64-apple-darwin, macOS), Rust 1.94.1, release profile
from the workspace (`opt-level = 3`, `codegen-units = 1`, `lto = "fat"`).
Feature detection reported `neon=true dotprod=true fp16=true`; `i8mm` exists
on this host but is never enabled or used. **These are HostDevelopment
numbers, not device measurements; nothing here was run on the POCO F3 or in
Android.** The dev Mac is shared with other workers, so absolute times and
ratios fluctuate between runs; the table is one complete recorded run (best
of five 40 ms batches per measurement, after warm-up).

`GB/s` = bytes touched per call / ns (bytes/ns = GB/s); `GFLOP/s` = counted
ops / ns. Counts used: matvec `2*rows*cols` flops and weights + activation
bytes; `quantize_row_q8_0` `3*len` ops and 4-byte input + 34/32-byte output;
`rmsnorm` `4*len` ops and `12*len` bytes; `softmax` `5*len` ops and
`8*len` bytes; `dot` `2*len` ops and `8*len` bytes; `axpy` `2*len` ops and
`12*len` bytes; `silu_mul` `5*len` ops (exp counted as 1) and `12*len` bytes.
Softmax input was 256K f32; other vector kernels 1M f32; matvec
`1024×4096`.

| Kernel | Path | ns/iter | GB/s | GFLOP/s | vs scalar |
|---|---|---:|---:|---:|---:|
| matvec F32 1024×4096 | scalar | 3,260,882.0 | 5.15 | 2.57 | 1.00x |
| matvec F32 1024×4096 | aarch64-neon | 397,708.9 | 42.23 | 21.09 | 8.20x |
| matvec F16 1024×4096 | scalar | 5,623,309.0 | 1.49 | 1.49 | 1.00x |
| matvec F16 1024×4096 | aarch64-neon | 2,599,070.5 | 3.23 | 3.23 | 2.16x |
| matvec F16 1024×4096 | aarch64-neon-fp16 | 571,365.2 | 14.71 | 14.68 | 9.84x |
| matvec Q8_0 1024×4096 | scalar | 2,170,571.6 | 2.06 | 3.86 | 1.00x |
| matvec Q8_0 1024×4096 | aarch64-neon | 243,209.9 | 18.34 | 34.49 | 8.92x |
| matvec Q8_0 1024×4096 | aarch64-neon-dotprod | 175,417.5 | 25.43 | 47.82 | 12.37x |
| matvec Q4_0 1024×4096 | scalar | 3,161,925.0 | 0.75 | 2.65 | 1.00x |
| matvec Q4_0 1024×4096 | aarch64-neon | 295,909.9 | 7.99 | 28.35 | 10.69x |
| matvec Q4_0 1024×4096 | aarch64-neon-dotprod | 203,997.4 | 11.59 | 41.12 | 15.50x |
| quantize_row_q8_0 (1M) | scalar | 1,032,407.4 | 5.14 | 3.05 | 1.00x |
| quantize_row_q8_0 (1M) | aarch64-neon | 215,830.2 | 24.60 | 14.58 | 4.78x |
| rmsnorm (1M) | scalar | 937,951.4 | 13.42 | 4.47 | 1.00x |
| rmsnorm (1M) | aarch64-neon | 285,166.3 | 44.12 | 14.71 | 3.29x |
| softmax (256K) | scalar | 469,059.3 | 4.47 | 2.79 | 1.00x |
| softmax (256K) | aarch64-neon | 273,352.8 | 7.67 | 4.79 | 1.72x |
| dot (1M) | scalar | 596,922.1 | 14.05 | 3.51 | 1.00x |
| dot (1M) | aarch64-neon | 78,136.3 | 107.36 | 26.84 | 7.64x |
| axpy (1M) | scalar | 90,527.0 | 139.00 | 23.17 | 1.00x |
| axpy (1M) | aarch64-neon→scalar | 85,900.4 | 146.48 | 24.41 | 1.05x (same code; noise) |
| silu_mul (1M) | scalar | 862,438.8 | 14.59 | 6.08 | 1.00x |
| silu_mul (1M) | aarch64-neon | 615,248.3 | 20.45 | 8.52 | 1.40x |

Earlier repeated runs on the same shared host showed the same ordering with
different absolute values (e.g. F32 12.3x, Q8_0 dotprod 9.99x, Q4_0 dotprod
14.7x, quantize 5.2x, dot 7.2x, silu_mul 1.39x); every retained path was
faster than scalar in every observed run. The SDOT path was faster than the
plain-NEON widening path for both Q8_0 and Q4_0 (expected; it is the only
reason to have both), and the `fp16` hardware-conversion F16 path was much
faster than software widening on this host.

## 4b. Phase 10: batched matmul and attention kernels (HostDevelopment)

Two additive default methods were approved on `compute::Backend` (no existing
signature changed; defaults reproduce the old token-by-token/head-by-head
semantics):

```rust
fn matmul(&self, w: &WeightMatrix<'_>, x: &[f32], xq: Option<&[u8]>,
          tokens: usize, rows: Range<usize>, out: &mut [f32]);
fn attention_head(&self, q: &[f32], k: &[f32], v: &[f32],
                  kv_len: usize, head_dim: usize, scale: f32,
                  scores: &mut [f32], out: &mut [f32]);
```

`matmul` writes `tokens × rows.len()` row-major output; `xq` holds `tokens`
Q8_0 activation rows for quantized weights. `attention_head` consumes
contiguous per-head `kv_len × head_dim` K and V blocks, fills `scores[..kv_len]`
scratch and overwrites `out[..head_dim]`. The scalar reference lives in
`backend_scalar::{matmul, attention_head}`; the AArch64 implementation lives in
`backend_aarch64::{matmul, attention_head}` (with NEON kernels in
`backends/aarch64/src/neon.rs`). `backend-aarch64` tests compare each override
(scalar and all AArch64 feature paths) against a wrapper that exposes only the
default trait implementation: quantized matmul is bit-identical to per-token
`matvec`; F32/F16 use the documented matvec tolerance; `attention_head` uses
`1e-5 * max(1, |scalar|) + 1e-6` (quantized matmul only order change allowed).
Unsafe blocks added in Phase 10 are listed as G10–G18 in
[`unsafe-inventory.md`](unsafe-inventory.md).

Kernel design:

* **Batched quantized GEMM/GEMV (`matmul_q8_0_*`, `matmul_q4_0_*`):** token
  tiles of up to `MATMUL_BATCH = 16` share each loaded weight block across the
  tile; 4 output rows are held together with explicit per-lane accumulators
  (`s0..s3`) and 4 rows were unrolled explicitly to keep vectors in registers.
  Each token still accumulates blocks in increasing `b` order with
  `(isum as f32) * (dw * dx)`, so Q8_0/Q4_0 results are bit-identical to the
  single-token kernels; weights are read once per token tile and activation
  blocks are reused across the 4 rows.
* **Batched F32/F16 (`matmul_f32`, `matmul_f16_neon`, `matmul_f16_fp16`):**
  4 token rows share each loaded/widened weight vector (F16 widening done once
  per vector), with the same per-token accumulator order as the single-token
  kernel; tests use the matvec tolerance.
* **`attention_head`:** QK dots reuse `dot` (NEON FMA), softmax reuses the
  vectorised `softmax`/`exp_ps`, and V accumulation keeps 16 output
  accumulators in 4 NEON vectors across the kv loop with NEON FMA (1.1–1.5x
  faster than the prior dot+softmax+axpy loop across `hd=48/64/128`,
  `kv=32/128/512` in an interleaved microbenchmark; the default mul+add path
  is the scalar reference). Inference-core stores KV per layer as
  `[kv_heads][ctx][head_dim]` for K and V, so one head's time sequence is
  contiguous; RoPE builds one cos/sin table per token and reuses it across all
  heads; output projection runs only for the last token of each prefill chunk.
* **Multicore:** `matmul_pooled` splits rows into balanced contiguous ranges
  (`base = rows/tasks`, first `rows % tasks` get one extra; differ by at most
  one row), uses a 64-float per-worker stack staging buffer, and stages
  results into `AtomicU32` slots before copying to token-major output. With
  one executor the backend writes output directly.

`kbench` new rows from the latest HostDevelopment run (Apple M5,
aarch64-apple-darwin, release; shared host load affects absolute numbers;
definitions: matmul counts weights + activation bytes and `2*tokens*rows*cols`
flops; attention counts K+V+Q+out+scores bytes and `4*kv*hd + 5*kv` flops):

| Kernel | Path | ns/iter | GB/s | GFLOP/s | vs scalar |
|---|---|---:|---:|---:|---:|
| matmul Q8_0 8×512×2048 | scalar | 2,369,183.8 | 0.48 | 7.08 | 1.00x |
| matmul Q8_0 8×512×2048 | aarch64-neon | 256,359.5 | 4.41 | 65.44 | 9.24x |
| matmul Q8_0 8×512×2048 | aarch64-neon-dotprod | 145,263.1 | 7.79 | 115.50 | 16.31x |
| matmul Q4_0 8×512×2048 | scalar | 3,454,125.0 | 0.18 | 4.86 | 1.00x |
| matmul Q4_0 8×512×2048 | aarch64-neon | 261,930.2 | 2.32 | 64.05 | 13.19x |
| matmul Q4_0 8×512×2048 | aarch64-neon-dotprod | 146,467.0 | 4.15 | 114.55 | 23.58x |
| attention_head kv=128 hd=64 | scalar | 1,940.0 | 34.31 | 17.22 | 1.00x |
| attention_head kv=128 hd=64 | aarch64-neon | 816.7 | 81.50 | 40.91 | 2.38x |

Engine-level before/after medians (stories15M Q4_0/Q8_0 and TinyLlama-1.1B
Q4_0/Q8_0, interleaved baseline from `cf74be4`, attention-only `B=1`
separation, workers 1/4, short and long prompts) are in
[`inference.md`](inference.md) §4b. Every retained change was faster or
neutral-to-faster in its dedicated measurement (attention kernel 2.38x vs
scalar and 1.1–1.5x vs prior loop; batched prefill 1.57–3.44x end-to-end on
TinyLlama and 2.27–6.74x on stories15M prefill); tests/parity token ids stayed
identical.

## 4c. Phase 21 Q3 K-quant kernels (HostDevelopment)

`cargo run --release -p backend-aarch64 --example kbench` now also covers
`Q4_K`/`Q5_K`/`Q6_K` matvec (`1024×4096`) and batched matmul
(`8×512×2048`), plus the Q8_K quantizer (`1M` f32). Recorded run on the same
Apple M5 host at load ~`{ 1.92 1.86 2.11 }` (GFLOP/s = counted ops/ns; host
numbers, not device measurements):

| Kernel | Path | ns/iter | GB/s | GFLOP/s | vs scalar |
|---|---|---:|---:|---:|---:|
| matvec Q4_K 1024×4096 | aarch64-neon-dotprod | 70,350.4 | 33.60 | 119.24 | 11.46x |
| matvec Q5_K 1024×4096 | aarch64-neon-dotprod | 139,254.9 | 20.74 | 60.24 | 2.41x |
| matvec Q6_K 1024×4096 | aarch64-neon-dotprod | 134,770.3 | 25.56 | 62.24 | 3.06x |
| matmul Q4_K 8×512×2048 | aarch64-neon-dotprod | 79,891.3 | 7.62 | 210.00 | 19.59x |
| matmul Q5_K 8×512×2048 | aarch64-neon-dotprod | 157,109.7 | 4.71 | 106.79 | 4.25x |
| matmul Q6_K 8×512×2048 | aarch64-neon-dotprod | 125,404.6 | 7.01 | 133.78 | 6.58x |
| `quantize_row_q8_k` (1M) | aarch64-neon | 270,046.9 | 19.96 | 11.65 | 3.96x |

For orientation, the same run measured Q4_0 matmul dotprod at 230.49 GFLOP/s
(115.2 GMAC/s) and `quantize_row_q8_0` at 31.20 GFLOP/s; the K kernels keep
the exact-i32/SDOT arithmetic and no-FMA f32 order rather than a repacked
layout. Non-DotProd paths fall back to the scalar canonical kernels.

## 5. Verification status

* **Verified (HostDevelopment):** parity tests against scalar on this Mac
  for all feature paths/shapes/tolerances above; bit-identical Q8_0/Q4_0
  matvec and quantize; release benchmark numbers above; builds for
  `aarch64-unknown-none`, native host tests, and `cargo check` for
  `x86_64-unknown-linux-gnu`.
* **Unverified:** execution on the POCO F3 / Android / physical bare metal
  (no device run in this task; feature detection and `CpuFeatures` plumbing
  are expected from the platform layer); no benchmark on device; `x86_64`
  execution (compile/fallback only, no runner available here); `aarch64`
  hosts without DotProd/FP16 (skipped by `host_ok`; the code paths compile and
  are selected when flags are off, exercised here by constructing flags off
  on the neon-only path).

## 6. Multicore distribution and big.LITTLE implications (Phase 10)

The balanced row partition in `inference-core::matmul_pooled` gives every
worker `rows/tasks` rows plus one for the first `rows % tasks` tasks (tasks =
`min(workers, rows)`), so equal-throughput cores finish together and every
row is written exactly once. The host measurements in `inference.md` §4b
show the expected shape: the tiny stories15M model loses to pool wake-up and
atomic-staging overhead beyond one worker (prefill 0.873 ms at 1 worker vs
1.111 ms at 4 and 1.896 ms at 8; decode 2397 vs 1258 vs 768 tok/s), while
TinyLlama-1.1B scales (prefill 124.3 ms at 1, 61.1 ms at 2, 51.1 ms at 4,
39.8 ms at 8 workers on the shared 10-CPU host).

On the POCO F3 (alioth) the device-verified clusters are 4× Cortex-A55
(max 1.8048 GHz) + 3× Cortex-A77 (2.4192 GHz) + 1 prime A77 (3.1872 GHz)
(`docs/hardware/`), with the same feature set (NEON, DotProd, FP16
conversion/arithmetic; no I8MM/SVE). Equal row ranges assume equal per-core
throughput: if a generic worker pool spreads 8 tasks across all 8 cores, the
A55 workers are slower per row and become stragglers, so wall time is set by
a little core rather than the big cores. Recommended policy for the
platform/bare-metal layer (not measurable here: phone unplugged, no adb):
use at most 4 inference workers placed on the 3 A77 + prime A77, or weight
row ranges by per-cluster throughput if all 8 cores are used. The current
host pool is unpinned; bare-metal/Android scheduling and placement are
platform concerns. All phone performance numbers remain **N/A / unverified**
in this phase.

## Chips without dot product

Measured 2026-12-30 on an iPad mini 4 (Apple A8, two cores at 1.5 GHz, NEON
only) under a Linux started from RAM, two workers, 32 (Qwen) or 64 tokens,
greedy. Every version gave the same tokens. tok/s:

| model | prefill before | prefill now | decode before | decode now |
|---|---:|---:|---:|---:|
| Qwen3.5 0.8B Q4_0 | 20.4 | 39.6 | 6.4 | 16.6 |
| SmolLM2 135M Q4_0 | 100.8 | 189.6 | 46.0 | 83.2 |
| SmolLM2 135M Q8_0 | 94.1 | 137.8 | 27.4 | 60.9 |

The arithmetic took Qwen's decode from 6.4 to 8.5; prefetching took it to
16.6. The A8 does not foresee the jump from one group of four rows to the next.
Prefetching two groups ahead was no better, and a fixed 128 to 512 bytes ahead
was much worse. With the prefetch, 2 MiB pages add about 1 %.

`BMLLM_CPU=neon` makes the hosted program use these loops on a newer chip, for
tests. The loops with dot product are unchanged.
