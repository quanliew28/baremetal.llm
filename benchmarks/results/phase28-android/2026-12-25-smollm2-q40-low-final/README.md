# SmolLM2 Q8_0 and Qwen3.5 0.8B Q4_0, final version, held low clocks (2026-12-25)

VERIFIED ON DEVICE: POCO F3, Android, 614/1056/1190 MHz, `taskset f0`, 4 threads, f16 K/V on both sides, five rounds, 32 tokens written, medians. llama.cpp 5f5aa6d. Ours `c97cbc9f`, a trial merge whose engine code is identical to `509f660c`.

| Model | Prompt | Read: ours / llama.cpp | Write: ours / llama.cpp | Mean paired lead, read / write |
|---|---:|---|---|---|
| SmolLM2 Q8_0 | 32 | 403.7 / 398.5 | 99.7 / 83.8 | +5 % (interval includes 0) / +17 % |
| SmolLM2 Q8_0 | 512 | 394.0 / 421.4 | 80.3 / 57.6 | **-7 %** / +36 % |
| Qwen3.5 Q4_0 | 32 | 96.3 / 95.2 | 35.3 / 31.6 | +1 % (interval includes 0) / +13 % |
| Qwen3.5 Q4_0 | 512 | 102.1 / 102.7 | 33.9 / 28.0 | -3 % (interval includes 0) / +20 % |

One `Q4_0` round at 512 was slow for ours (89.9 and 30.3); it is included. SmolLM2 replies equal llama.cpp's. The `Q4_0` reply at 32 tokens parts at a near-tie (docs/phase28/CORRECTNESS.md).
