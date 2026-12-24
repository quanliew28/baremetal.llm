# Qwen3.5 0.8B Q4_K_M: our Android build against llama.cpp (2026-12-24)

VERIFIED ON DEVICE: POCO F3 (Snapdragon 870), Android.

- Ours: 696090db (the code of the measured build differs from it in no file under `backends/`, `crates/` or `platform/`), `--kv f16`, interleaved Q4_K/Q6_K weights.
- llama.cpp 5f5aa6d, its default f16 K/V. Same model file (sha256 `b9742114...`), same prompt ids, 32 greedy tokens.
- Four fast cores (`taskset f0`), CPU held at 614/1056/1190 MHz for both. These are low clocks, chosen for steady numbers; they are not the phone's top speed.
- Five rounds, the order swapped each round, each run started below 50 C.

Medians, tok/s:

| Prompt | Reading, ours | llama.cpp | Writing, ours | llama.cpp |
|---:|---:|---:|---:|---:|
| 32 | 92.6 | 71.6 | 29.7 | 23.6 |
| 512 | 93.6 | 76.8 | 28.7 | 21.3 |
| 2048 | 83.8 | 72.0 | 24.5 | 17.8 |

Round 1 at 2048 tokens was slow for both engines (llama.cpp wrote 11.0 tok/s, ours 22.0), cause unknown. It is kept in the files and in the medians, but it inflates the mean writing ratio in `summary.md` (1.50); without it the ratio is 1.36 to 1.39.

Replies: equal to llama.cpp at 512 and 2048 prompt tokens. At 32 they part at reply token 8, a near-tie (`docs/phase28/CORRECTNESS.md`).
