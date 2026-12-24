# Speculative decoding

## State

Prompt lookup (propose the tokens that followed the same words earlier; no second model) is written on branch
`quanliew28/p28-speculate` (`02e5ce28`, `c684e16e`, `3e41c3d0`). **It is not merged.** It is off by default, greedy only,
and has no `bmllm` flag.

| What | Status |
|---|---|
| same tokens as plain decoding (synthetic models; Qwen3.5 Q4_0 and Q4_K_M, SmolLM2 Q4_0 and Q8_0, two prompts, 64 tokens) | VERIFIED ON HOST |
| Android and native builds | CROSS-COMPILED |
| speed | EXPERIMENTAL: one run each on the phone, below |

How it works: drafts of up to 8 tokens; a Llama rejection cuts the K/V cache back; Qwen3.5 restores a copy of its state
and runs the accepted tokens again. Proposals pause when fewer than 40 % are accepted. LFM3, Granite, paged and
accelerator sessions are refused. Extra memory (**calculated**): about 9 MB of buffers at draft 8 and a state copy of
about 19 MB, for Qwen3.5 0.8B.

## Why not for ordinary text

**Rejected as a default.** It can only gain where the reply repeats earlier text for several tokens. A check reads the
weights once, but still does the arithmetic for every token, and a rejected Qwen3.5 draft costs a second pass. So short
or rejected drafts can make it slower. This reasoning comes from the code and tensor shapes.

Measured on the phone (`crates/inference-core/tests/lookup_real.rs` on that branch, greedy, f16 K/V, **one run each**, before the Q4_K/Q6_K repack), writing
tok/s without and with lookup:

| Model | Repetitive reply | New text |
|---|---|---|
| Qwen3.5 0.8B Q4_0 | 38.1 / 39.3 (+3 %) | 38.4 / 38.5 |
| SmolLM2 135M Q8_0 | 133.5 / 141.1 (+6 %) | 145.6 / 142.2 (-2 %) |

Too little to turn it on by default. It should be measured again with Q4_K_M and the repacked weights.

An earlier phone measurement of batch cost, before the newer kernels, reached a similar conclusion:
[2026-12-16 record](../../benchmarks/results/alioth-baremetal/2026-12-16-bandwidth-speculation/README.md).

## Not built

- External draft model (PROPOSED): a second model in memory.
- Qwen3.5 MTP already exists from an earlier phase, is off by default and was not faster on the host
  ([STATUS.md](../STATUS.md)).
- Stochastic sampling is not speculated.
