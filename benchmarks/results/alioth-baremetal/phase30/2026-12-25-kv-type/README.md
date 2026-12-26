# K/V type on bare metal, 2026-12-25

VERIFIED ON DEVICE. POCO F3 started from memory only, SmolLM2 135M Instruct Q4_0 in the image, `bmllm.mode=infer
bmllm.prompt=longer bmllm.tokens=64 bmllm.cpufreq=10 bmllm.governor=on`, a context of 2,048, about 1,750 tokens read.
Kernel: the working tree committed as `a3ddd871`. One start for each run, order turned each round, each run started with
the CPU at 41.8 C. All twelve runs wrote the same 64 tokens.

| K/V | Bytes | Reading, tok/s: median (range) | Writing, tok/s: median (range) |
| --- | ---: | ---: | ---: |
| 32-bit (the default then) | 94,371,840 | 223.5 (217.3 to 223.6) | 49.2 (47.2 to 49.2) |
| 16-bit, by-element attention | 47,185,920 | 242.8 (242.7 to 243.8) | 64.8 (61.0 to 68.0) |
| 16-bit, `bmllm.attn=shared` | 47,185,920 | 228.7 (227.9 to 235.9) | 60.9 (60.3 to 61.4) |
| 8-bit | 25,067,520 | 129.8 (126.7 to 129.8) | 55.2 (53.6 to 58.0) |

## Runs

| Round | K/V | Reading | Writing | First token, ms |
| ---: | --- | ---: | ---: | ---: |
| 1 | f32 | 223.6 | 49.17 | 8202 |
| 1 | f16 | 242.67 | 64.81 | 7558 |
| 1 | f16s | 235.94 | 60.26 | 7774 |
| 1 | q8 | 126.74 | 58.03 | 14471 |
| 2 | f16 | 243.83 | 67.95 | 7522 |
| 2 | f16s | 227.91 | 61.37 | 8047 |
| 2 | q8 | 129.83 | 53.62 | 14127 |
| 2 | f32 | 223.5 | 49.17 | 8206 |
| 3 | f16s | 228.69 | 60.86 | 8020 |
| 3 | q8 | 129.78 | 55.25 | 14132 |
| 3 | f32 | 217.35 | 47.21 | 8438 |
| 3 | f16 | 242.75 | 61.05 | 7555 |

One small model at one held clock row; larger models spend less of their time in attention and gain less.
