# Without Android: batch 64, L3 clock and interleaved Q4_K/Q6_K weights (2026-12-24)

VERIFIED ON DEVICE: POCO F3, RAM boot, Qwen3.5 0.8B Q4_K_M, f32 K/V, four cores held at 614/1056/1190 MHz, two runs each, 32 tokens written. Every run ended with BENCH PASS. The generated tokens are equal within each prompt length.

| Log | Commit | Batch | L3 (`bmllm.l3`) | K weights | Prompt | Reading tok/s | Writing tok/s |
|---|---|---:|---|---|---:|---:|---:|
| a512 | c263b345 | 16 | row 3, 614 MHz | file layout | 512 | 81.6 | 20.8 |
| b512 | c263b345 | 64 | row 3, 614 MHz | file layout | 512 | 93.4 | 20.9 |
| c512 | c263b345 | 64 | row 7, 1017 MHz | file layout | 512 | 94.8 | 23.3 |
| d512 | 8b276a8a | 64 | row 7, 1017 MHz | interleaved | 512 | 96.0 | 29.7 |
| a2048 | c263b345 | 16 | row 3, 614 MHz | file layout | 2048 | 73.7 | 17.0 |
| c2048 | c263b345 | 64 | row 7, 1017 MHz | file layout | 2048 | 86.0 | 20.0 |
| d2048 | 8b276a8a | 64 | row 7, 1017 MHz | interleaved | 2048 | 86.4 | 24.6 |

Interleaving takes 1.5 s at start (one core). `bmllm.l3=7` is not the default: it has had no long heat test. Not tested here: Q4_0 (the model is not on this phone's test storage).
