# K/V precision: memory, context and quality (briefs 30.6 and 34.7)

Measured 2026-12-25 on the Mac (VERIFIED ON HOST). Speed on the phone
is below. Default: F16 on bare metal (`bmllm.kv=`), F32 in the hosted programs.
F16 stays the mode for comparisons with llama.cpp.

## Memory and context

From `Session::plan`, which allocates nothing. "In 512 MiB" is the kernel's cap
on one session. "Beside the file" is the free heap at boot on the POCO F3, less
the model file and 64 MiB. Neither says that a model answers well at that
length, only what fits. The kernel now allows 512 tokens (LFM3: 2,048).

| Model | Limit in the file | K/V | KiB a token | Session at 512, MiB | Longest in 512 MiB | Longest beside the file |
|---|---:|---|---:|---:|---:|---:|
| Qwen3.5 0.8B Q4_0 | 262144 | F32 | 24.00 | 34.7 | 20666 | 262144 |
| | | F16 | 12.00 | 28.7 | 40910 | 262144 |
| | | Q8_0 | 6.38 | 25.9 | 75646 | 262144 |
| SmolLM2 135M Q4_0 | 8192 | F32 | 45.00 | 23.4 | 8192 | 8192 |
| | | F16 | 22.50 | 12.1 | 8192 | 8192 |
| | | Q8_0 | 11.95 | 6.9 | 8192 | 8192 |
| LFM3 2B Q4_0 | 128000 | F32 | 44.00 | 26.2 | 11754 | 128000 |
| | | F16 | 22.00 | 15.2 | 23377 | 128000 |
| | | Q8_0 | 11.69 | 10.0 | 43573 | 128000 |
| Loyal 27B ternary | 262144 | F32 | 128.00 | 220.8 | 2836 | 13208 |
| | | F16 | 64.00 | 188.8 | 5662 | 26365 |
| | | Q8_0 | 34.00 | 173.8 | 10622 | 49459 |

## Quality

The first 2,049 tokens of `LICENSE`, one at a time, through three sessions side
by side; one text, 2,048 predictions a model. Perplexity, lower is better:

| Model | F32 | F16 | Q8_0 | Q8_0 at positions 1536-2047 (F32) |
|---|---:|---:|---:|---:|
| SmolLM2 135M Q4_0 | 14.1151 | 14.1273 | 14.0934 | 17.1159 (17.1010) |
| Qwen3.5 0.8B Q4_0 | 2.5314 | 2.5287 | 2.5256 | 2.5430 (2.5577) |
| LFM3 2B Q4_0 | 3.3879 | 3.3907 | 3.3908 | 3.0949 (3.0994) |

Same most likely token as F32, and distance of the logits from F32:

| Model | F16 same | Q8_0 same | F16 mean / max | Q8_0 mean / max |
|---|---:|---:|---|---|
| SmolLM2 | 1962/2048 | 1946/2048 | 0.162 / 2.30 | 0.184 / 2.19 |
| Qwen3.5 | 2009/2048 | 2006/2048 | 0.114 / 1.83 | 0.119 / 1.57 |
| LFM3 | 2011/2048 | 2011/2048 | 0.086 / 1.00 | 0.087 / 1.10 |

On this text Q8_0 is as close to F32 as F16 is. Small gains in perplexity are
noise, not improvement. The texts written can still differ: 2 to 5 % of the most
likely tokens change with either. Not measured: retrieval over long contexts,
more than 2,048 tokens, Chinese and Malay, Loyal.

## Loyal 27B on the phone, CPU and GPU

VERIFIED ON BARE-METAL DEVICE, 2026-12-25. Four boots, each begun at 39.9 C, the same prompt, 63 decode steps:

| Run | K/V | Reading, tok/s | Writing, tok/s | Hottest |
| ---: | --- | ---: | ---: | ---: |
| 1 | F32 | 7.05 | 2.48 | 64.0 C |
| 2 | F16 | 7.10 | 2.49 | 63.6 C |
| 3 | F16 | 7.41 | 2.48 | 64.0 C |
| 4 | F32 | 7.37 | 2.47 | 64.0 C |

All four gave the same tokens. F16 is as fast in half the memory, so it stays the default there too.
([evidence](evidence/loyal-kv-2026-12-25.txt))

## Speed on the phone

VERIFIED ON ANDROID, 2026-12-25, POCO F3, normal clocks, SmolLM2 135M Instruct Q8_0, median of three rounds, 64 tokens
written. Raw record: [2026-12-25-kv-q8](../../benchmarks/results/android/2026-12-25-kv-q8/summary.md) (`q8old` is the
kernel in use).

| K/V | Reading 512 | Reading 2,048 | Writing after 512 | Writing after 2,048 | Peak MiB at 2,048 |
|---|---:|---:|---:|---:|---:|
| F16 | 865 | 501 | 128.3 | 78.0 | 339 |
| Q8_0 | 567 | 225 | 113.6 | 66.2 | 315 |

So Q8_0 is for when memory is the limit. It has no kernel for a batch of prompt tokens: each is done alone, which is
the likely cause of the slow reading.

A second kernel with the exact bits of a scalar reference (`q8new`) read 1 to 3 % slower and wrote 3 % slower at 2,048
tokens (5 % faster at 512, where the ranges overlap). It was removed; it is in the history at `4d3fa4f0`.

## Not done

- A longer context in the kernel: PROPOSED. The K/V type is chosen with `bmllm.kv=`, 16-bit by default.
- Prefix reuse across chats: PROPOSED. Turns of one chat reuse their K/V; two
  chats share only a few template tokens when there is no system prompt.
- Mixed or lower precision than Q8_0: NOT IMPLEMENTED.

## Repeat

    cargo test --release -p platform-hosted --test kv_context -- --ignored --nocapture
    cargo test --release -p platform-hosted --test kv_quality -- --ignored --nocapture

The second takes five to ten minutes; `KV_QUALITY_MODELS` picks files.
