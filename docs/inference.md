# baremetal.llm Inference Core — Agent D

[Split-layer execution and failure handling](DISTRIBUTED.md) · [CPU and GPU selection](PERFORMANCE.md)

Status: implemented and verified on **HostDevelopment** (macOS arm64) only.
No bare-metal/QEMU or physical-device verification was done by Agent D.

## 1. Architecture

Flow:

```
GGUF bytes ──Gguf::parse──▶ TensorInfo/WeightMatrix (zero-copy)
                 │
                 ├─ LlamaConfig::from_gguf  (rejects non-"llama")
                 └─ Tokenizer::from_gguf    (SentencePiece "llama" or GPT-2 BPE)
Model::load(Gguf) ──▶ Model (WeightMatrix views + f32 norm copies)
Session::new(&Model, SessionOptions) ──▶ KV cache + scratch (all checked)
prefill/decode ──▶ Backend (matvec, matmul, attention_head, rmsnorm, softmax,
                 │          dot, axpy, silu_mul)
                 └─ WorkerPool (balanced row ranges of matvecs/matmuls)
Sampler::sample(logits) ──▶ token id
```

Crates (all `#![no_std]`, `#![forbid(unsafe_code)]`, except `inference-core`,
`#![deny(unsafe_code)]` with the single helper `as_atomic_bits`, and the std
hosted platform crate):

* **model-format** — bounded GGUF v2/v3 parser. All file counts, lengths and
  offsets are checked against `Limits` and the buffer; duplicate metadata keys
  and duplicate tensor names are rejected; all GGUF metadata value types
  (U8/I8/U16/I16/U32/I32/U64/I64/F32/F64/Bool/String/Array) are decoded;
  `general.alignment` defaults to 32; tensor data offsets must be
  alignment-aligned and in bounds, tensor ranges must not overlap; byte size
  is `row_bytes(cols) * rows` for 2-D tensors (checked arithmetic);
  `TensorInfo::n_elements` uses a checked product; unknown GGML tensor types
  are rejected. `LlamaConfig` reads `llama.embedding_length`,
  `llama.feed_forward_length`, `llama.block_count`,
  `llama.attention.head_count`, `llama.attention.head_count_kv` (default
  `head_count`), `llama.context_length`, `llama.rope.freq_base` (default
  10000), `llama.attention.layer_norm_rms_epsilon`,
  `llama.rope.dimension_count` (optional, defaults to `dim / n_heads`; a
  present value must equal it because this engine implements full-head RoPE);
  vocabulary size comes from `tokenizer.ggml.tokens`; `tied_embeddings` is
  `output.weight` absence.
* **tokenizer** — both supported tokenizer families from llama.cpp:
  * `tokenizer.ggml.model == "llama"` SentencePiece SPM: special-token
    partitioning (longest pattern first), `▁` (U+2581) whitespace escaping
    and leading-space insertion, priority-queue bigram merging by
    `tokenizer.ggml.scores` (ties: lower left index), text lookup in the
    vocab, `<0xNN>` byte fallback, BOS/EOS/UNK and
    `tokenizer.ggml.add_bos_token`.
  * `tokenizer.ggml.model == "gpt2"` GPT-2 byte-level BPE: GPT-2
    byte-to-unicode mapping, `tokenizer.ggml.merges` rank lookup,
    priority-queue merging (lowest rank, then leftmost), and the
    `tokenizer.ggml.pre` `smollm`/`default` pre-tokenizer split rules
    implemented without regex crates. `smollm` splits every Unicode digit
    individually before the GPT-2 pattern; `default` adds punctuation/symbol
    runs and 3-digit grouping. Contractions (`'s`, `'t`, `'re`, `'ve`,
    `'m`, `'ll`, `'d`), optional leading spaces and whitespace runs follow
    llama.cpp's `unicode_regex_split_custom_gpt2`.
  `piece_bytes` decodes both families (SPM `▁` → space, GPT-2 bytes →
  original bytes, byte tokens → their byte) and emits nothing for
  control/unknown tokens. `Utf8Stream` buffers incomplete UTF-8 sequences
  across token boundaries and replaces invalid sequences with U+FFFD.
* **inference-core** — `Model::load` validates and views `token_embd.weight`,
  `output_norm.weight`, optional/tied `output.weight`, and per-layer
  `blk.N.{attn_norm, attn_q, attn_k, attn_v, attn_output, ffn_norm,
  ffn_gate, ffn_up, ffn_down}`. Norm weights must be F32 1-D and are copied to
  `Vec<f32>`; weight matrices are zero-copy. `Session` implements embedding
  lookup by `dequantize_row` of one row, RMSNorm, RoPE in llama.cpp NORMAL
  (adjacent-pair) mode, causal GQA attention with an f32 KV cache, SwiGLU FFN,
  residuals, final norm and logits. `Session::prefill` processes chunks of
  `PREFILL_BATCH = 16` tokens: projections/FFN use `Backend::matmul` (a
  backend may reuse weights across the token batch; quantized activations are
  still quantized once per token row via `Backend::quantize_row_q8_0`),
  attention uses `Backend::attention_head`, and only the last completed
  token of a chunk runs the output projection. Decode uses the same `forward`
  path with one token (the aarch64 `matmul` override forwards `tokens == 1`
  to its single-token `matvec` kernels). The KV cache layout per layer is
  `[kv_heads][ctx][head_dim]` for K and V so each head's time sequence is
  contiguous; RoPE computes one cos/sin table per token and shares it across
  all heads. Every matvec/matmul goes through the `Backend` trait; quantized
  weights use an activation quantized once per vector via
  `Backend::quantize_row_q8_0`.
* **platform/hosted** — `HostClock` (`Instant`), `FileModelStore` (reads the
  whole GGUF into `Vec<u8>`), `StderrConsole`/`StdoutConsole`, runtime CPU
  feature detection (`std::arch::is_aarch64_feature_detected!`), persistent
  `ThreadPool` (condvars + atomics, Unix-futex-free std only). `bmllm` CLI:
  `info`, `tokenize`, `run` (streaming text plus prefill/decode tok/s, TTFT,
  memory); `bmllm bench` is implemented by Agent F in
  `platform/hosted/src/bench.rs`. `run` reports `N/A` rather than a
  divide-by-1e-9 rate when a timing interval is 0 ns.
* **sampler** — greedy (strict `>`, ties → lowest id, PRNG not advanced),
  temperature, top-k, top-p (sorted descending by logit; at least one
  candidate), deterministic xorshift64* PRNG (seed 0 mapped to a fixed
  non-zero state; uniform 53-bit draw). Scratch candidate buffer is
  preallocated in `Sampler::new`. `temperature < 1e-5` (including `<= 0`,
  NaN and tiny positive values) is greedy; positive temperatures subtract the
  maximum logit before dividing (`expf((v - max) / T)`) so tiny positive
  temperatures cannot overflow to NaN (audit H-N1). Greedy uses strict `>`
  comparisons (NaN at index 0 yields token 0; later NaNs never win);
  stochastic sampling ignores NaN candidates, +inf logits share uniform
  weight, all-zero-weight rows return the lowest-id best candidate without
  advancing the PRNG, and `top_p <= 0` / `top_k = 1` return the top token
  without advancing the PRNG; these policies are documented on
  `SamplerConfig`/`Sampler::sample` and tested. Scalar
  `expf`/`sqrtf` live once in `compute::math` (re-exported by `backend-scalar`)
  and are reused by inference-core (audit H-N3/H-A5).

## 2. Numerical semantics

The engine follows `compute`/`backend-scalar` semantics:

* F32/F16 weights: f32 dot product with f16 weights widened to f32.
* Q8_0/Q4_0 weights: activation quantized once per vector as Q8_0
  (`d = amax/127`, f16 scale, `roundf` half-away-from-zero), each 32-block
  integer dot is exact i32 and scaled by `d_w * d_x` in f32, block results
  summed in f32.
* RMSNorm: `x / sqrt(mean(x^2) + eps) * weight` in f32.
* RoPE (architecture `llama`, `GGML_ROPE_TYPE_NORMAL`): for each pair
  `(2i, 2i+1)` of a head, `theta_0 = pos`, `theta_{i+1} = theta_i * theta_scale`
  where `theta_scale = base^(-2/head_dim)`, `y0 = x0*cos - x1*sin`,
  `y1 = x0*sin + x1*cos`. Trig/pow use `no_std` f64 polynomial helpers cast
  to f32 (`crates/inference-core/src/math.rs`).
* Attention: per query head, `kv_head = head / (n_heads / n_kv_heads)`,
  score `= dot(q_head, k_cache[t]) / sqrt(head_dim)`, stable softmax over
  `0..=pos`, then weighted sum of f32 V cache rows through
  `Backend::attention_head` over contiguous per-head K/V blocks. The default
  trait implementation composes `dot`, `softmax` and `axpy` in the original
  order; the aarch64 override is vectorised (QK dot, vector exp softmax,
  FMA V accumulation; documented tolerance `1e-5` relative + `1e-6`).
  Quantized `Backend::matmul` results remain bit-identical to per-token
  `matvec`; F32/F16 matmul and batched kernels use the documented per-backend
  tolerances.
* FFN: `silu(gate) * up` via `Backend::silu_mul`, then down projection.
* Output: final RMSNorm then `output.weight` matvec (or `token_embd.weight`
  when tied), rows `0..vocab_size`.
* Parallel matvec/matmul rows are split into balanced contiguous ranges
  (`base = rows / tasks`, first `rows % tasks` tasks get one extra row, differ
  by at most one row) across `WorkerPool::run` and written to disjoint
  `AtomicU32` staging slots (the frozen `WorkerPool::run` closure is
  `Fn + Sync`, so safe Rust cannot hand `&mut` disjoint output slices to
  tasks), then copied to the output slice. With one worker the backend writes
  the output slice directly. Worker-local matmul staging uses a 64-float stack
  buffer (<= 4-row pieces per task at B=16).

## 3. Memory budget and session semantics

All buffers are allocated in `Session::new` using `try_reserve_exact` and
zero-initialized; no heap allocation occurs per token (verified by
`platform/hosted/tests/zero_alloc.rs` using `benchmark::CountingAlloc`).
`max_bytes` bounds the sum below; if exceeded,
`Err(InferenceError::OutOfMemoryBudget { requested })` where `requested` is
the exact total. `context_len > llama.context_length` is rejected with
`Model(InvalidConfig("context_len"))`.

Let `D = dim`, `H = hidden_dim`, `V = vocab_size`, `KV = n_kv_heads * head_dim`,
`L = n_layers`, `C = context_len`, `HD = head_dim`, `B = PREFILL_BATCH = 16`,
`Q8row = ceil(max(D, H) / 32) * 34`:

```
kv_cache_bytes = L * 2 * C * KV * 4
scratch_bytes  = 4 * (B*(3D + 2*KV + 2H) + V + C + 2*HD)
                 (B token rows of x, xb, q, k, v, gate, up; logits,
                  scores, rope table, attention head_out)
               + B * Q8row                        (q8 activation rows)
               + 4 * max(V, B*max(D, H))          (AtomicU32 staging)
```

Each decode step uses only row 0 of the per-token buffers; no allocation
occurs after `Session::new`.

`Session::memory()` returns these exact lengths. Example `stories15M`
(`D=288,H=768,V=32000,KV=288,L=6,C=128,HD=48`): KV = 1,769,472 B, scratch =
460,416 B, total = 2,229,888 B (weights are model-owned, not counted; the
former token-by-token scratch was 269,232 B). TinyLlama-1.1B
(`D=2048,H=5632,V=32000,KV=256,L=22,C=2048,HD=64`): KV = 92,274,688 B,
scratch = 1,739,776 B, total = 94,014,464 B.

Cancellation (`StepHook::between_layers`): called once before each layer with
layer index `0..n_layers` per processed token. Returning `false` yields
`Err(Cancelled)`. `position()` is unchanged for the interrupted token, KV
slots written by earlier layers of that token are overwritten when the token
is retried, and `logits()` keeps its previous value. During `prefill`, tokens
completed before cancellation stay committed and advance `position()`; the
interrupted token is not committed. For a prefill chunk the hooks for that
chunk are invoked in the same token-major `(token, layer)` order **before** the
chunk's batched work (so a hook check can lag the chunk; F16-05); any cancel
inside the chunk processes only the fully allowed prefix tokens (updating
`logits()` for the last of them) and returns `Cancelled`. Decode calls the
hook before each layer of its single token. This preserves the documented call
order/cancellation result while batching the chunk's compute. `reset()` sets
`position()` to 0 without reallocating; later tokens overwrite KV positions
from 0.

Other errors: `EmptyInput` for empty `prefill`; `TokenOutOfRange(id)` before
any state change (prefill validates all tokens and remaining capacity up
front); `ContextExhausted` when `pos == context_len` (or prefill would
overflow).

## 4. Models and verification (Phase 8 additions)

`tools/models/fetch.sh` fetches:
* TinyStories `stories15M`/`stories260K` GGUFs from `ggml-org/tiny-llamas`
  pinned at HF revision `99dd1a73db5a37100bd4ae633f4cfce6560e1567` (small,
  tokenizer/semantics tests and benchmark-matrix stand-ins before Phase 8);
* official `TinyLlama/TinyLlama-1.1B-Chat-v1.0` safetensors at HF revision
  `fe8a4ea1ffedaf415f4da2f062534de366a451e6` (Apache-2.0, llama architecture,
  SPM tokenizer, context 2048);
* official `HuggingFaceTB/SmolLM2-135M` safetensors at HF revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (Apache-2.0, llama architecture,
  GPT-2 byte-level BPE `smollm` pre-tokenizer, tied embeddings, rope theta
  100000, context 8192, GQA 9/3).

Every source file is SHA-256 verified. HF models are converted from the
official safetensors with the pinned llama.cpp `convert_hf_to_gguf.py`
(commit `5f5aa6d05823365c1a1334eec8da508204b94742`) in a git-ignored Python
venv, then quantized with `--pure` to Q8_0/Q4_0 (`--with-f16` also publishes
the large F16). All artifacts live in git-ignored `models/`; only
`models/README.md` is tracked. See that file for URLs, SHA-256 hashes and
licences. No weights are committed.

`tools/models/parity.sh` builds `tools/models/ref_dump.cpp` against the pinned
llama.cpp, generates SPM and GPT-2 tokenizer vectors from `llama-tokenize`, and
for every model/quantization compares `bmllm` against llama.cpp with greedy
decoding, `n=64`, using **both** `--backend scalar` and `--backend aarch64`.
llama.cpp uses F32 K/V cache and `-ngl 0` so semantics match this engine. The
prompt is `Once upon a time` for TinyStories and
`The quick brown fox jumps over the lazy dog.` for the large models. Generated
token ids are compared **exactly**; vectors (prompt tokens, 64 generated ids,
top-5 logits for the first 4 steps) are stored in `tests/vectors/*.json`.
Tests skip with a message if model files are absent:
`cargo test -p tokenizer --test parity`,
`cargo test -p platform-hosted --test parity`.

### Verified results (HostDevelopment: Apple M5, macOS 26.6.2, arm64, 10 CPUs, rustc 1.94.1, release build)

All 12 model/quantization combinations produced **64/64 identical token ids**
against pinned llama.cpp on both `scalar` and `aarch64`. Reference top-5
logit max absolute difference over the first 4 steps (our f32 logs vs
llama.cpp F32-KV logs; `cargo test` checks 64 tokens for TinyLlama/SmolLM2 in
release or with `--features large-model-full-parity`, skips those large cases
in debug builds where unoptimized generation takes minutes, and `parity.sh`
always checks all 64):

| model/weights | 64 ids scalar | 64 ids aarch64 | max abs logit diff (scalar / aarch64) |
|---|---|---|---|
| stories15M F32 | identical | identical | 0.000008 / 0.000005 |
| stories15M F16 | identical | identical | 0.000010 / 0.000004 |
| stories15M Q8_0 | identical | identical | 0.000001 / 0.000001 |
| stories15M Q4_0 | identical | identical | 0.000002 / 0.000002 |
| stories260K F32 | identical | identical | 0.000007 / 0.000004 |
| stories260K F16 | identical | identical | 0.000011 / 0.000004 |
| stories260K Q8_0 | identical | identical | 0.000001 / 0.000001 |
| stories260K Q4_0 | identical | identical | 0.084106 / 0.000002 |
| TinyLlama-1.1B Q8_0 | identical | identical | 0.073773 / 0.112410 |
| TinyLlama-1.1B Q4_0 | identical | identical | 0.076673 / 0.067073 |
| SmolLM2-135M Q8_0 | identical | identical | 0.293612 / 0.320385 |
| SmolLM2-135M Q4_0 | identical | identical | 0.335554 / 0.276698 |

Larger logit deltas on the bigger quantized models are f32 accumulation-order
/ scaling-rounding differences amplified through 30 layers, not a semantic
mapping or RoPE bug (**H-N6 justified**). Evidence from
`cargo run --release -p platform-hosted --example f64_reference -- <case> quant`
(f64 accumulation of the same quantized weight/activation operands):

* Worst top-5 residual is SmolLM2-135M Q8_0 `aarch64` at step 3, token 16438:
  llama.cpp `15.831355`, scalar `16.036648`, aarch64 `16.244131`, f64
  `16.196325`; `|aarch-f64| = 0.0478`, `|scalar-f64| = 0.1597`,
  `|llama-f64| = 0.3650`. Both f32 implementations are of comparable accuracy
  around the f64 value (and aarch64 is closer to f64 than llama.cpp at that
  token), so their mutual 0.4128 difference is accumulation order.
* Across all top-5 tokens at that step, `scalar-f64` reaches `0.3451`,
  `aarch-f64` `0.0652`, and `llama-f64` `0.3650`; the scalar and aarch64 runs
  differ from each other by up to 0.41 while straddling f64.
* SmolLM2-135M Q4_0 worst `scalar-llama` (`0.335554`, step 1 token 198):
  llama.cpp `31.862207`, scalar `32.197762`, aarch64 `31.982441`, f64
  `32.140592` (`|scalar-f64| = 0.0572`, `|aarch-f64| = 0.1582`,
  `|llama-f64| = 0.2784`).
* The `dequant` mode (exact f64 weight dequantisation, no Q8_0 activation
  quantisation) puts f64 at `16.253198` for the worst token
  (`|aarch-f64| = 0.0091`, `|llama-f64| = 0.4218`) and `17.466773` for token
  2365 (`|scalar-f64| = 0.5378`), confirming that the shared Q8_0 activation
  quantization plus f32 accumulation rounding accounts for the residual
  envelope.

The integration test tolerances are therefore kept at 0.1 (TinyStories) and
0.5 (large models) absolute, with 64/64 token ids checked exactly as the
primary evidence. Parity hints for other prompts are not guaranteed at exact
logit ties: llama.cpp's ARM kernels and this scalar reference can differ by
~1e-4..1e-1, so an arbitrary prompt may flip a near-tie after many steps
(observed on `Once upon a time` for TinyLlama Q8_0 at step 62 and SmolLM2 Q4_0
at step 22); the fixed parity prompts were chosen to avoid such ties while
still exercising 64 greedy steps.

Tokenizer parity: 11 SPM prompts and 15 GPT-2 BPE prompts (unicode, emoji, ZWJ
emoji, whitespace, newlines, quotes, apostrophe contractions, punctuation and
digit runs) matched llama.cpp `llama-tokenize` exactly; vectors are
`tokenizer_parity.json` and `tokenizer_bpe_parity.json`.

Measured CLI throughput (`release`, workers=4, context 2048, one run,
HostDevelopment — not hardware claims for the phone; prefill counts prompt
tokens, decode counts 63 decode calls):

| model | backend | prefill tok/s | decode tok/s | TTFT ms |
|---|---|---:|---:|---:|
| TinyLlama-1.1B Q8_0 | scalar | 8.41 | 9.96 | 1546.0 |
| TinyLlama-1.1B Q8_0 | aarch64 | 60.97 | 56.84 | 213.2 |
| TinyLlama-1.1B Q4_0 | scalar | 7.22 | 7.39 | 1800.3 |
| TinyLlama-1.1B Q4_0 | aarch64 | 80.30 | 78.58 | 161.9 |
| SmolLM2-135M Q8_0 | scalar | 74.32 | 68.92 | 134.6 |
| SmolLM2-135M Q8_0 | aarch64 | 243.13 | 234.50 | 41.1 |
| SmolLM2-135M Q4_0 | scalar | 47.94 | 48.64 | 208.6 |
| SmolLM2-135M Q4_0 | aarch64 | 237.81 | 231.83 | 42.1 |

Earlier TinyStories throughput (prompt `Once upon a time`, workers=1/4,
context 128) was: stories15M F32 88.04/242.58 prefill tok/s and
103.58/283.57 decode tok/s; Q8_0 248.22/515.19 prefill and 243.25/564.60
decode; Q4_0 183.69/429.20 prefill and 201.76/479.23 decode; stories260K F32
5481.96/5341.06 at one worker. For the tiny 260K model 4 workers is slower
than 1 (pool dispatch overhead).

### Memory on the phone (computed from `Session::memory()`)

KV bytes = `L * 2 * C * KV * 4`; scratch follows the §3 formula with
`PREFILL_BATCH=16` and depends on the context length through `scores = C*4`
(so it is not fixed by model shape alone). Fresh 2026-12-15 `bmllm run
--context 1280` runs report scratch 1,736,704 B (TinyLlama-1.1B),
756,736 B (SmolLM2-135M), and 460,416 B (stories15M at ctx 128), with
KV+scratch session totals 59,408,384 B / 59,739,136 B. Weights are the
published GGUF minus metadata overhead; hosted `FileModelStore` reads the
whole file into RAM, so process memory is approximately weights + KV + scratch
(plus a few MB for tokenizer maps):

| model | weights Q8_0 / Q4_0 | KV @ ctx 1280 | scratch @1280 | session total @1280 (weights+KV+scratch) Q8/Q4 | KV @ ctx 2048 |
|---|---:|---:|---:|---:|---:|
| TinyLlama-1.1B (`L=22, KV=256`) | 1,169,072,128 / 619,094,016 B | 57,671,680 B | 1,736,704 B | 1,228,480,512 / 678,502,400 B | 92,274,688 B |
| SmolLM2-135M (`L=30, KV=192`) | 143,025,408 / 75,785,472 B | 58,982,400 B | 756,736 B | 202,764,544 / 135,524,608 B | 94,371,840 B |

For the tiny 260K model 4 workers is slower than 1 (pool dispatch overhead):
e.g. F32 4 workers 2370.84 prefill / 2354.82 decode tok/s.

Memory reported by `bmllm run` for stories15M (Phase 10 batch scratch; Agent
D's pre-Phase-10 snapshot used scratch 269,232 B / total 2,038,704 B): KV
1,769,472 B, scratch 460,416 B, session total 2,229,888 B, weights
97,630,848 B (F32) / 48,822,912 B (F16) / 25,944,192 B (Q8_0) / 18,350,208 B
(Q4_0). stories260K: KV 163,840 B, scratch 55,296 B, total 219,136 B,
weights 262,624 B (Q4_0) / 1,171,200 B (F32).

## 4b. Phase 10 performance (Agent G, HostDevelopment only)

Changes measured separately, each gated by the 32-case token check
(`stories15M`/`stories260K` x F32/F16/Q8_0/Q4_0 x workers 1/4 x backend
scalar/aarch64 vs `tests/vectors/*.json` `generated`) and `parity.sh`:

1. **Attention/KV/RoPE** (`bmllm-batch1` is the final code with
   `PREFILL_BATCH = 1`): contiguous per-head KV layout, vectorised
   `attention_head` (QK dot, vector exp softmax, FMA V accumulation), one RoPE
   cos/sin table per token shared across heads. Short prompt 5 tokens:
   prefill -3%..+5% (noise), decode -2%..+3%; long 39-token prompt decode
   +3%..+13% for workers=1 (attention is a small fraction of decode at short
   context); isolated kernel benchmark in `docs/kernels.md` §4b is 2.38x
   faster than the scalar reference at `kv=128, hd=64`.
2. **Batched prefill**: `PREFILL_BATCH = 16`, `Backend::matmul` with quantized
   GEMM (weights read once per 16-token tile; activations quantized once per
   token row), output projection only for the last completed token of a
   chunk, balanced worker row ranges. This is the dominant speedup below.
3. **Multicore distribution**: balanced row ranges differ by at most one row;
   workers table below. No further work-threshold tuning was added (small-model
   pool wakeup overhead remains; choose fewer workers for tiny models or a
   platform pool sized to the big cores).
4. **Scratch reuse**: all batch buffers allocated once in `Session::new`, zero
   heap allocation per token still passes (`zero_alloc` test). Fused
   rmsnorm+quantize was not added (would require another additive `Backend`
   method; not measured faster).

Measurement method: baseline binary built from commit `cf74be4` (`bmllm-base`)
and the intermediate/final binaries were run interleaved on the same shared
Apple M5 host (aarch64-apple-darwin, Rust 1.94.1, release profile) to control
for load; median of 5 runs for short-prompt stories (3 runs for long prompt /
TinyLlama). Prompt short = `Once upon a time` (5 tokens); long = 39 tokens
(`Once upon a time, there was a little girl named Lily ... every morning.`);
decode n=64 unless noted. Numbers are HostDevelopment only and are not phone
measurements; shared-host load affects absolute milliseconds.

### stories15M, short prompt (5 tokens), n=64, median of 5

| model/quant | workers | metric | baseline cf74be4 | attention only (B=1) | final (B=16) | final vs base |
|---|---:|---|---:|---:|---:|---:|
| stories15M Q4_0 | 1 | prefill ms (tok/s) | 2.229 (2243) | 2.188 (2285) | 0.979 (5106) | **2.28x** |
| stories15M Q4_0 | 1 | decode tok/s | 2333 | 2371 | 2384 | +2% |
| stories15M Q4_0 | 4 | prefill ms (tok/s) | 4.212 (1187) | 4.182 (1195) | 1.098 (4552) | **3.84x** |
| stories15M Q4_0 | 4 | decode tok/s | 1223 | 1224 | 1218 | -0.4% |
| stories15M Q8_0 | 1 | prefill ms (tok/s) | 2.339 (2138) | 2.248 (2224) | 1.028 (4862) | **2.27x** |
| stories15M Q8_0 | 1 | decode tok/s | 2319 | 2351 | 2320 | 0% |
| stories15M Q8_0 | 4 | prefill ms (tok/s) | 4.310 (1160) | 4.282 (1168) | 1.235 (4049) | **3.49x** |
| stories15M Q8_0 | 4 | decode tok/s | 1218 | 1208 | 1210 | -0.7% |

### stories15M, long prompt (39 tokens), n=64, median of 3

| model/quant | workers | metric | baseline cf74be4 | attention only (B=1) | final (B=16) | final vs base |
|---|---:|---|---:|---:|---:|---:|
| stories15M Q4_0 | 1 | prefill ms (tok/s) | 16.977 (2297) | 18.504 (2108) | 5.234 (7451) | **3.24x** |
| stories15M Q4_0 | 1 | decode tok/s | 1962 | 2123 | 2220 | +13% |
| stories15M Q4_0 | 4 | prefill ms (tok/s) | 31.742 (1229) | 31.622 (1233) | 4.747 (8215) | **6.69x** |
| stories15M Q4_0 | 4 | decode tok/s | 1201 | 1209 | 1209 | +0.7% |
| stories15M Q8_0 | 1 | prefill ms (tok/s) | 17.159 (2273) | 16.631 (2345) | 5.190 (7515) | **3.31x** |
| stories15M Q8_0 | 1 | decode tok/s | 2183 | 2251 | 2275 | +4% |
| stories15M Q8_0 | 4 | prefill ms (tok/s) | 32.028 (1218) | 31.521 (1237) | 4.751 (8210) | **6.74x** |
| stories15M Q8_0 | 4 | decode tok/s | 1199 | 1211 | 1220 | +1.8% |

### TinyLlama-1.1B (fetched/derived locally, git-ignored), prefill n=1

Weights source: `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` pinned commit
`52e7645ba7c309695bec7ac98f4f005b139cf465` (Hugging Face metadata
`license: apache-2.0`; TinyLlama is Apache-2.0). `tinyllama-q8_0.gguf`
(source filename `tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, SHA-256
`a4c9bb1dbaa372f6381a035fa5c02ef087aaa1ff1f843a56a22328114f03fc59`) has only
supported tensor types. The upstream Q4_0 file had `output.weight` in
unsupported `Q6_K` (ggml_type 14), so `models/tinyllama-q4_0-pure.gguf` was
produced locally from the pinned Q8_0 with the pinned llama.cpp
`llama-quantize --pure --allow-requantize ... Q4_0` (SHA-256
`03eff53094a1ce4742a45045b9c028c4e370d334517279e05c7b01c0a9c7fe1d`); both
live only under git-ignored `models/`. Prompt 5 tokens, median of 3:
`PREFILL_BATCH=1` isolates attention/KV/RoPE; final adds batched matmul.

| model/quant | workers | baseline cf74be4 | attention only (B=1) | final (B=16) | final vs base |
|---|---:|---:|---:|---:|---:|
| tinyllama Q4_0 | 1 | 187.783 ms (27 tok/s) | 169.360 (30) | 119.607 (42) | **1.57x** |
| tinyllama Q4_0 | 4 | 135.192 ms (37 tok/s) | 116.680 (43) | 79.222 (63) | **1.71x** |
| tinyllama Q8_0 | 1 | 219.403 ms (23 tok/s) | 217.367 (23) | 132.528 (38) | **1.66x** |
| tinyllama Q8_0 | 4 | 106.904 ms (47 tok/s) | 98.771 (51) | 45.002 (111) | **2.38x** |

### TinyLlama-1.1B, long prompt (39 tokens), prefill n=1, workers=4, median of 3

| model/quant | baseline cf74be4 | attention only (B=1) | final (B=16) | final vs base |
|---|---:|---:|---:|---:|
| tinyllama Q4_0 | 648.262 ms (60 tok/s) | 687.147 (57) | 275.844 (141) | **2.35x** |
| tinyllama Q8_0 | 901.012 ms (43 tok/s) | 839.412 (46) | 262.318 (149) | **3.44x** |

### Multicore workers (final binary, stories15M Q4_0 short prompt; tinyllama Q4_0 short prefill, median of 3)

| model | workers=1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| stories15M Q4_0 prefill ms | 0.873 | 0.861 | 1.111 | 1.896 |
| stories15M Q4_0 decode tok/s | 2397 | 2150 | 1258 | 768 |
| tinyllama Q4_0 prefill ms | 124.342 | 61.081 | 51.096 | 39.836 |

The 15M model is dominated by pool wake-up/atomic staging at >1 worker
(story weights fit in cache and each matmul is tiny); the 1.1B model scales
with workers (1.57x at 4, 3.1x at 8 on this shared 10-CPU host). On the POCO
F3 (4xA55 + 3xA77 + 1 prime A77) use big-core workers (<=4) and see
`docs/kernels.md` §6 for the big.LITTLE discussion; no phone measurements
were possible (phone unplugged, no adb).

## 4c. Audit follow-ups in owned paths

* **H-N1 fixed** (`crates/inference-core/src/sampler.rs`): minimum sampling
  temperature `1e-5` (smaller, negative, zero, NaN → greedy); shifted softmax
  `expf((v - max) / T)` prevents tiny-temperature overflow; NaN/inf logits
  and `top_p <= 0`/`top_k > vocab` have documented deterministic behaviour;
  regression tests added (`tiny_or_negative_temperature_is_greedy`,
  `nan_and_inf_logits_are_deterministic`, `top_p_zero_and_large_top_k`).
  Greedy decoding remains bit-identical (gate unchanged).
* **H-N3/H-A5 fixed for owned paths**: scalar `expf`/`sqrtf` moved to
  `compute::math` and re-exported from `backend-scalar`; `inference-core`
  reuses them (`math.rs` keeps only `ln_f64` and `sin_cos`), and the
  AArch64 vector `exp_ps` remains a backend-local fast path with its
  documented `<= 1e-5` relative bound / measured `0` on the grid. The
  duplicate `sqrt_f64` in `crates/benchmark/src/stats.rs` belongs to Agent F
  and was not edited here.
* **H-A2 fixed in owned docs**: removed stale `bench.rs` placeholder and
  clippy-fails claims, refreshed memory numbers and SIMD status in this doc;
  kernel docs note the shared scalar math and keep the verified `exp_ps`
  bound.
* **H-A8 fixed**: refreshed the memory-on-phone table from fresh `bmllm run
  --context 1280` runs (scratch 1,736,704 B TinyLlama, 756,736 B SmolLM2,
  460,416 B stories15M ctx128; session totals 1,228,480,512 / 678,502,400 and
  202,764,544 / 135,524,608 B) and noted scratch's dependence on `scores=C*4`.
* **H-A9 fixed**: corrected the `backend_aarch64::attention_head` doc comment
  to the documented tolerance (`1e-5 * max(1, |ref|) + 1e-6`, NEON FMA V
  accumulation), not bit-identical.
* **H-A14 fixed**: added multi-chunk (>16-token) prefill tests (token-by-token
  equivalence, cancellation at token 17 and mid-second-chunk token 19,
  context exhaustion across/inside chunks) in
  `crates/inference-core/tests/naive_reference.rs`; TinyLlama and SmolLM2
  parity in `cargo test` checks all 64 tokens in release or with
  `--features large-model-full-parity`, skips large models in debug builds
  (unoptimized generation takes minutes) and always skips when models are
  absent; `parity.sh` checks all 64 in its release build.
* **H-N6 justified**: f64 reference evidence for the worst large-model logit
  residual is documented under §4 above; tolerance 0.5 kept with exact token
  ids as primary evidence.

At ctx 2048 add 34,603,008 B (TinyLlama) / 35,389,440 B (SmolLM2) of KV and
3,072 B of `scores` scratch to the session totals. TinyLlama Q8_0 at ctx 2048
is ~1.26 GB (weights+session), too
large to assume safe on the 8 GiB POCO F3 (Phase 0: 7.4 GiB visible to Android) alongside Android; Q4_0 at ctx 1280 is
~646 MiB weights+session, SmolLM2 Q4_0 at ctx 1280 ~129 MiB. These are
computed/derived from measured `bmllm memory` output at the same context shapes,
not phone measurements. F16 TinyLlama is ~2.05 GiB weights and is not
recommended on-device.

## 5. Tests and commands run

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --target aarch64-unknown-none \
  -p inference-core -p model-format -p tokenizer
tools/models/fetch.sh              # --with-f16 for the large F16 files
tools/models/parity.sh
```

`cargo clippy --workspace --all-targets -- -D warnings` is clean (the old
note about `crates/compute` failing was fixed before the Agent H audit, H-A2).

* `model-format`: unit tests including truncation at every byte offset of a
  small valid GGUF (all `Err`, no panic), metadata corruption sweep, all
  value types/arrays, alignment/offset/shape/limit validation, optional
  `rope.dimension_count`, checked `n_elements`, overlapping tensor ranges.
* `tokenizer`: SPM and GPT-2 BPE unit tests (merge order, special tokens,
  byte fallback, `piece_bytes`, `Utf8Stream`, max_tokens) + llama-tokenize
  parity for 11 SPM prompts and 15 BPE prompts.
* `inference-core`: math/sampler unit tests and naive f64 reference test with
  in-memory synthetic GGUFs (tied and untied, GQA, 2 layers), memory budget,
  cancellation/retry consistency, context exhaustion, reset (Agent G owns
  this crate; no inference-core source changes were needed for SmolLM2).
* `platform/hosted`: pool/clock/store/features tests, parity vector test for
  all models with scalar and aarch64 (TinyLlama full 64-token parity is checked
  by `parity.sh`; the debug test covers its step 0), and zero-allocation
  per-token test.
* `bmllm run` `0 ns` timing regression test lives in `platform/hosted/src/main.rs`.

Status of those early verification notes (Phase 8 era): the hosted parity
suites and `backend-aarch64` NEON/SDOT/FP16 paths remain host-verified as
described. Since then, bare-metal inference ran under QEMU and on the phone
(committed logs under `benchmarks/results/alioth-baremetal/`), Android JNI is
exercised by emulator instrumentation and physical app runs
(`benchmarks/results/android/`), and kernel modes use the fail-closed
`ThermalGuard` (`kernel/src/thermal.rs`, `docs/phase16/thermal-safety.md`).
Still open: physical thermal-limit acceptance and physical touch; see
`docs/STATUS.md` and the Phase 16–17 reports.
