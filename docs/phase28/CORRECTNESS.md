# Phase 28: numerical correctness and review

Evidence here is VERIFIED ON HOST (Apple AArch64, `neon+dotprod+fp16` paths
selected by feature flags). Nothing was run on the phone by this work.

## 1. The 48-token mismatch: a near-tie, not an error

Qwen3.5 0.8B, 48 ids (32 prompt + 16 generated), next token after id 48.
llama.cpp 5f5aa6d on the CPU, one batch, flash attention off.

| model | KV | llama.cpp top two | ours (NEON) top two |
|---|---|---|---|
| F16 | f32 | 17257 16.4497, 9467 16.4445 | 17257 16.4497, 9467 16.4445 |
| F16 | f16 | 17257 16.4500, 9467 16.4447 | 17257 16.4501, 9467 16.4446 |
| Q4_K_M | f32 | 9467 16.2866, 17257 16.1281 | 17257 16.0803, 9467 16.0497 |
| Q4_K_M | f16 | 9467 16.1757, 17257 16.0201 | 9467 16.2559, 17257 16.0078 |

- The exact answer (F16) is 17257 by 0.005. Q4_K_M moves these two scores by
  0.1 to 0.4, so either token is a fair result of the quantized model.
- F16, all 48 positions, whole vocabulary: ours and llama.cpp differ by at
  most 6e-5. There is no layer where they part.
- Q4_K_M against F16, 48 positions, RMS error over F16's top 40 scores: ours
  0.766, llama.cpp 0.779. Top-1 agreement with F16: 42/48 both. Top-5 overlap:
  ours 209/240, llama.cpp 205/240. Ours and llama.cpp pick the same top token
  at 46/48.
- Our scalar and NEON backends also differ on Q4_K_M (scalar picks 9467). The
  integer K kernels are bit-identical; the f32 kernels are only
  tolerance-equal (`docs/kernels.md`), and a last-bit change in an activation
  can change its `Q8_K` rounding, which then moves scores by tenths. This is
  not new in this branch. F16 scalar and NEON agree to 4 decimals here.

With f16 K/V the reply to the same 32-token prompt parts from llama.cpp's
earlier, at reply token 8 (after id 39). It is a near-tie as well, and the
same with and without the blocked f16 attention (49f97dce):

| model | KV | llama.cpp top two | ours (NEON) top two |
|---|---|---|---|
| F16 | f16 | 557 17.8408, 995 17.6092 | 557 17.8408, 995 17.6092 |
| Q4_K_M | f16 | 995 17.6266, 557 17.6131 | 557 17.6550, 995 17.6177 |
| Q4_K_M | f32 | 995 17.8338, 557 17.7739 | 995 17.8183, 557 17.7848 |

`Q4_0` parts from llama.cpp at reply token 8 of the same 32-token prompt, also at a near-tie (final version, Apple
host, the 40 ids up to the split):

| model | KV | llama.cpp top two | ours (NEON) top two |
|---|---|---|---|
| Q4_0 | f16 | 748 18.1032, 3619 18.0230 | 3619 18.0853, 748 18.0695 |
| Q4_0 | f32 | 748 18.0445, 3619 18.0268 | 748 18.1784, 3619 18.1681 |

So f16 K/V makes the comparison fair, but does not make the replies equal at
every near-tie. At 512 and 2048 prompt tokens the 32 reply tokens are equal.

Reproduce (`$L` is the pinned llama.cpp, `ids` the 48 ids):

```sh
clang++ -std=c++17 -O2 -I $L/include -I $L/ggml/include tools/models/ref_ids.cpp \
  -L $L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o ref_ids
./ref_ids --model M.gguf --ids ids --from 48 --kv f16
BMLLM_IDS=$PWD/ids BMLLM_MODEL=$PWD/models/M.gguf BMLLM_KV=f16 \
  cargo test -p inference-core --release --test phase28_logits -- --nocapture
```

## 2. Review of `quanliew28/faster-cpu` since 7010fee0 (at 04119b4e)

Read: the whole diff of `backends/`, `crates/` and `platform/`, plus
`tools/bench/{phonelib,perfparse,roofline,benchstats,android-vs-llamacpp}.py`
and `bmllm-micro.rs`. `android-profile.py`, `android-sustained.py` and
`test_bench.py` were not reviewed line by line.

No wrong result, out-of-bounds access, overflow or aliasing fault was found.

- `run_chunked_bytes` (hosted, qemu-virt, `LimitedPool`, profiling wrapper):
  the chunks are disjoint, inside the borrow, and each is handed out once.
- `prefill_part` / `logits_valid`: only the last part of a queue computes
  scores; `decode_step` refuses while a prompt is pending; rollback, commit
  and reset clear the flag as before. MTP keeps its own path.
- K kernels: Q4_K integer sums are at most about 3.1e7 and the min term about
  2e6; Q6_K about 1.4e8; all inside `i32`. The bsum pair sums fit `i16`.
- Attention scratch (`ctx + head_dim` x 8 slots x 4 tokens) matches between
  the session plan and `model-store`'s estimate.

Findings, most important first:

1. **The speed comparison is not at equal settings.**
   `crates/benchmark/src/runner.rs:424` fixes `KvType::F32`, and
   `tools/bench/phonelib.py:212` cannot change it; llama.cpp runs with its
   default f16 K/V (its records say `"kv_type": "f16"`). We keep twice the
   K/V bytes, which affects speed at long prompts and peak memory. It also
   explains the reported token difference: with f16 K/V we answer 9467 too.
   Fix: a `--kv` option for `bmllm bench` (runner and hosted CLI), then pass
   `--kv f16` in `ours_command`, or label the difference in the results.
2. `platform/hosted/src/bin/bmllm-micro.rs` never calls `set_fast_kquant`
   (only `platform/hosted/src/main.rs:977` does), so the microbenchmark cannot
   measure the new kernels. `ours_command` also cannot set `BMLLM_KQUANT` for
   one engine of a comparison (it quotes the first word as the file name).
3. Nit: `ChunkBase<T>` is `Send`/`Sync` for every `T`
   (`platform/hosted/src/lib.rs:851`, `platform/qemu-virt/src/worker.rs`).
   It is private and used with `f32`/`u8` only; a `T: Send` bound would state
   that. Its comment still says `&mut [f32]`.

## 3. Tests added

| file | covers |
|---|---|
| `backends/aarch64/tests/phase28_kquant.rs` | old and fast Q4_K/Q6_K against scalar on all-0x00/0xFF/0x80/0x7F and random bytes (any f16 scale), extreme activations, tokens 1..129 around the 64 tile, row tails |
| `backends/aarch64/tests/phase28_attention.rs` | blocked V sum equals the plain in-order sum bit for bit; `head_dim` tails, 32-row block edges, 1-4 lanes, mixed signs, zeros |
| `platform/hosted/tests/phase28_prefill.rs` | `run_chunked_bytes` sizes and tails; three real models, f32 and f16 K/V, 1-8 workers, several cuts, cancel mid-prompt, repeated runs, model switching on one pool |
| `crates/inference-core/tests/phase28_logits.rs` | prints top scores for given ids (does nothing without `BMLLM_IDS`) |

Not added: allocation failure, thermal and accelerator-timeout cases (this
branch changes none of those paths), and Q8_0 K/V in the new end-to-end test.

## 4. To measure on the phone

One check, optional: that the phone gives Q4_K_M the scores above
(CROSS-COMPILED, not run on the phone). `ids` is the 48 ids.

```sh
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$HOME/Library/Android/sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android30-clang
cargo test -j3 --release --target aarch64-linux-android -p inference-core --test phase28_logits --no-run
# push the printed binary and `ids` to the phone folder, then, for KV=f32 and f16:
BMLLM_IDS=ids BMLLM_MODEL=qwen3.5-0.8b-q4_k_m.gguf BMLLM_KV=$KV taskset f0 ./phase28_logits --nocapture
```

Expected, as on the Mac: 17257 first with f32 K/V, 9467 with f16.

## Recommendation

Merge the branch as far as correctness goes. Keep `BMLLM_KQUANT=fast` behind
its switch until the phone decides. Settle finding 1 before publishing any
comparison with llama.cpp.

## Review 2

`04119b4e..df8d76d9`, `backends/`, `crates/`, `platform/`, `kernel/`. VERIFIED ON
HOST (Apple AArch64). No engine change. No wrong output, out-of-bounds access or
aliasing fault was found.

Findings, all fixed afterwards:

1. **Medium (speed and measurement, not results).** Fixed in `faa70dfe`.
   `TimingBackend`, `Profile` and `GpuBackend` did not pass `wants_wide_rows` on,
   so with `--op-profile`, `--gpu-stats`, `--profile` or `--gpu` the interleaved
   prompt matmul got the narrow row tile (8 rows a call at 64 tokens, not 64) and
   the profiled kernel time was not that of a plain run.
2. **Medium.** Fixed: the comparison scripts pass `--kv f16` to `bmllm` unless
   the engine's arguments name `--kv`, and `summary.md` prints both K/V types.
3. Low. Fixed: the bench record adds `kv_type`, `prefill_batch`,
   `prefill_workers` and `decode_workers`.
4. Low. Fixed: tuning starts from the default kernels and skips the `Q4_K`/`Q6_K`
   trial when the weights are repacked.
5. Nit. Fixed: the `exp_ps_n` comment on how `k` rounds.

Checked and found sound:

- `x4_il.rs`: operands, clobbers (v8-v15 included), flags, memory against slice
  lengths, `nostack`, tails, the >4096-column fallback. The 72 KiB frame fits the
  kernel's 256 KiB stack slots; Android and alioth stacks were not measured.
- K repack: the loaders that use a GPU or OUNPU skip it; embeddings read by row
  go through `dequantize_row`; every 2-D matrix the model visitors hold is
  retagged; the LFM3 load-time read of a weight is of an ineligible tensor;
  buffers for scratch and proof are allocated before any byte changes.
- F16/Q8_0 attention, DeltaNet blocks, the estimate's eight-lane scratch, pool
  limit and shutdown, chunk policy fallback to 16.

Tests (`cargo test -j3 --release -p backend-aarch64 -- --include-ignored`):

| file | result |
|---|---|
| `phase28_review2_kernels.rs` | 5 pass: vector SiLU equals scalar for all 2^32 inputs (NaN as NaN); softmax at the 21 inputs; `x4` with raw bytes, tokens to 130, 4096/4128 columns; `Kx4` with raw bytes and infinite/NaN scales; DeltaNet against the old row-at-a-time arithmetic |
| `phase28_review2_wrappers.rs` | passes since `faa70dfe` (finding 1) |

Not read: `examples/`, `benches`, `tools/bench`, the existing tests (except where
named), `kbench.rs`, `moe.rs`, `affinity.rs`/`placement.rs` tests. No Miri or
qemu run; allocation failure and cancel were reviewed by reading only.

Recommendation: merge.

## Review 3

`df8d76d9..5be65cbd`, by a reviewer who wrote none of it. VERIFIED ON HOST
(Apple AArch64); nothing was cross-built or run on the phone. No engine change.
No wrong output, out-of-bounds access or aliasing fault was found, so no test
here fails.

Findings (none blocks a merge):

1. **Low.** `crates/inference-core/src/lib.rs:9561`. A plain `Session::prefill`
   of more than one chunk, cancelled by the hook, on a Llama model: the position
   keeps the finished chunks, but `logits()` still holds the scores from before
   the call (they used to be the last finished chunk's). No caller in the tree
   reads them (`Conversation` rolls back; the kernel and CLI return). The doc
   comment there still promises an output layer for every chunk.
2. **Low, option off by default.** `crates/gpu-runner/src/gpu.rs:443`. With
   `bmllm.gpu_heat=beside` or `BMLLM_GPU_HEAT_BESIDE`, submission N is read just
   after it starts. If N takes the GPU past 65 C, the stop comes from N+1's
   reading, after N+1 was submitted: one submission more than by default. The
   last submission's end temperature is never read, so `max_mc` can be low. The
   stop is not lost and nothing is left running (`end` always waits).
3. **Low, measurement.** `tools/bench/android-sustained.py:129`. With `--pace`
   the time limit is checked before the wait, so `--minutes 10 --pace 60` can
   start an 11th run at 600 s. It is counted in minute 10 and inflates that
   row. An engine whose 10th run ends after 600 s does not get it, so compare
   run counts and the last minute with care. Late runs also catch up back to
   back.
4. Nit. `platform/hosted/src/gpu.rs:665`: `BMLLM_GPU_HEAT_BESIDE=0` turns the
   option on.
5. Nit. `backends/aarch64/src/tests.rs:2401`: the exhaustive SiLU test does not
   put the neighbours of the two special gates through the multiply (they share
   a 16-wide step with a special one). The new test below does; they are right.

After the review: 1 the comment now says the scores are unspecified after a
cancelled call, as on the other two paths; 3 no run starts at or after the time
limit (the 2026-12-25 paced tests were made before this: 91 runs each, one of
them extra in minute 30 of both); 4 `0` leaves the option off. 2 is unchanged.

Checked and found sound:

- `x4_il.rs`: the sixteen stores stay inside `out[at..at + 15n + 4]` for row
  sub-ranges and tails, tasks own disjoint parts, clobbers are complete.
- `matmul_joined`: separate output buffers, one slice per task; it declines K
  types, accelerator-owned or shared matrices and uneven token counts.
  Paged weights take `forward_paged`, which does not call it.
- Joined norm/SiLU rounding, pooled RoPE, add and attention: disjoint rows,
  same kernels on the same values, no scratch beyond task stacks.
- `skip_output` is cleared after `forward` also on error. `Conversation` cannot
  sample while a prompt is pending; one-token prompts get scores.
- `f32_to_f16_row`: all 2^32 inputs equal the scalar function (throwaway
  program); v0-v7 are declared.
- SiLU: all 2^32 gates equal scalar, the two special ones included.
- Wrappers: all forward what they should. `PagedBackend` leaves out
  `begin_phase` and the accelerator methods on purpose; only a test builds it.
- Pool: shutdown, limit and the join condition are tested every iteration; only
  the clock is read less often.
- GPU defaults: heat checks, 60 C start, 65 C stop, one-second time-out and
  pacing behave as before.
- `android-vs-llamacpp.py`: both engines get f16 K/V by default; nothing found
  that favours one.

Tests added (`cargo test -j2 --release`, both pass):

| file | covers |
|---|---|
| `platform/hosted/tests/phase28_review3_llama.rs` | every pooled Llama step forced on (no inline threshold), 6 models, f32/f16/Q8_0 K/V where the heads allow, 2-8 workers, chunks 16/64/128, then 4 decoded tokens, bit for bit |
| `backends/aarch64/tests/phase28_review3_silu.rs` | 4096 neighbours each side of the two special gates |

Also run: `cargo test -p backend-aarch64 --lib silu_mul -- --include-ignored`
(5 pass), clippy `--all-targets` on the two crates, `cargo fmt`.

Not read: `crates/benchmark` beyond the prefill call, existing and Review 2
test files (except parts), `test_bench.py`, `phonelib.py` parsing, gpu-offload
tests. No Miri or QEMU run. No phone measurement is needed for this review.

Recommendation: merge. Keep `gpu_heat=beside` off by default.
