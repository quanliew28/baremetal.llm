# Attention with 16-bit K/V: three changes, measured on the phone

VERIFIED ON ANDROID, 2026-12-25, POCO F3, normal clocks, SmolLM2 135M Instruct Q8_0, 16-bit K/V in every program, four
threads, 32 tokens written. Median of three rounds. Every program wrote the same tokens, llama.cpp included.
Raw record: [2026-12-25-attention](../../benchmarks/results/android/2026-12-25-attention/summary.md).

| Reading a prompt, tok/s | 512 tokens | 2,048 tokens | 2,048 against llama.cpp (95 % interval) |
| --- | ---: | ---: | --- |
| llama.cpp | 873 | 519 | 1 |
| `main` before | 848 | 470 | 0.906 (0.901 to 0.912) |
| Shared widening and shorter `exp` (`new`, the default that morning) | 869 | 502 | 0.967 (0.962 to 0.972) |
| The same without shared widening (`oldattn`) | 839 | 472 | 0.910 (0.907 to 0.913) |
| The same without the shorter `exp` (`oldexp`) | 845 | 498 | 0.961 (0.957 to 0.964) |
| By-element kernel (`gemm`, `BMLLM_ATTN=gemm`) | 887 | 533 | 1.029 (1.021 to 1.037) |

- Shared widening gives 6 % at 2,048 tokens with the same bits as before. The shorter `exp` gives under 1 % there.
- The by-element kernel gives 14 % over `main` and passes llama.cpp at 2,048 tokens by 3 %. At 512 tokens it leads by
  2 %, inside the noise (0.974 to 1.069). It rounded differently from the one-token step, so a prompt cut elsewhere gave
  other bits.
- Writing is not changed beyond the noise: about 1.4 times llama.cpp in all versions.
- One small model on one phone.

## One rounding order, now the default

The one-token step then got the by-element kernel's exact bits (`5edd26f9`), so cuts, workers, cancel and resume give
equal results again. Same phone, model and day, five rounds, 128 tokens written. Raw record:
[2026-12-25-attention-one-order](../../benchmarks/results/android/2026-12-25-attention-one-order/summary.md).

| | Reading 512 | Reading 2,048 | Writing after 512 | Writing after 2,048 |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp, tok/s | 865 | 517 | 90.7 | 54.9 |
| Shared widening (`now`) | 847 | 489 | 122.3 | 75.0 |
| By-element, both steps (`one`) | 860 | 516 | 120.0 | 76.7 |
| `one` against llama.cpp (95 % interval) | 0.978 to 1.032 | 0.995 to 1.005 | 1.27 to 1.46 | 1.38 to 1.43 |

- Reading 2,048 tokens is 5 % faster than with shared widening, and level with llama.cpp. Every program ran slower here
  than in the three rounds above, which had shorter replies.
- Our two versions wrote the same tokens. At 512 tokens both differ from llama.cpp within the 128 written.
- `BMLLM_ATTN=shared` and `old` bring the earlier kernels back.

## On bare metal

The kernel uses 16-bit K/V since the same day (`bmllm.kv=f32` brings 32-bit back), so this applies there too: about 1,750
tokens are read at 243 instead of 224 tok/s and 64 written at 65 instead of 49, with half the cache and the same tokens
([record](../../benchmarks/results/alioth-baremetal/phase30/2026-12-25-kv-type/README.md)). Other models can word a reply
differently: LFM3 answers a spoken question with "The capital of France is Paris." instead of "Paris".
