# Final version against llama.cpp at Android's normal clocks (2026-12-25)

VERIFIED ON DEVICE: POCO F3, Android in charge of the clocks and nothing written to them (limits before the runs 2246 / 2746 MHz, Android's own first heat step), `taskset f0`, 4 threads, f16 K/V on both sides, each run started below 45 C, five rounds, 32 tokens written, medians. llama.cpp 5f5aa6d. Ours `c97cbc9f`, a trial merge whose engine code is identical to `509f660c`.

| Model | Prompt | Read: ours / llama.cpp | Write: ours / llama.cpp | Mean paired lead, read / write |
|---|---:|---|---|---|
| Qwen3.5 0.8B Q4_K_M | 32 | 175.1 / 130.9 | 41.5 / 36.5 | +33 % / +14 % |
| Qwen3.5 0.8B Q4_K_M | 512 | 195.3 / 156.5 | 40.4 / 33.3 | +25 % / +21 % |
| Qwen3.5 0.8B Q4_K_M | 2048 | 175.0 / 148.8 | 36.1 / 27.9 | +18 % / +29 % |
| Qwen3.5 0.8B Q4_0 | 32 | 190.6 / 170.8 | 49.1 / 43.9 | +9 % / +12 % |
| Qwen3.5 0.8B Q4_0 | 512 | 216.3 / 208.8 | 47.7 / 39.1 | +4 % / +21 % |
| SmolLM2 135M Q8_0 | 32 | 683.3 / 629.7 | 142.2 / 126.2 | +12 % (interval includes 0) / +21 % |
| SmolLM2 135M Q8_0 | 512 | 829.9 / 870.3 | 128.4 / 94.0 | **-5 %** / +41 % |

Replies equal llama.cpp's, except both Qwen formats at 32 tokens, which part at near-ties (docs/phase28/CORRECTNESS.md).
