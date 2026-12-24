# Qwen3.5 0.8B Q4_K_M at normal clocks: our Android build against llama.cpp (2026-12-24)

VERIFIED ON DEVICE: POCO F3 (Snapdragon 870), Android, its own clock control.

Same builds, model file, prompt ids, cores (`taskset f0`, four threads) and f16 K/V as `../2026-12-24-qwen-q4km-f16-low`. Five rounds, order swapped each round, 64 greedy tokens, each run started below 48 C.

Medians, tok/s:

| Prompt | Reading, ours | llama.cpp | Writing, ours | llama.cpp |
|---:|---:|---:|---:|---:|
| 32 | 176.0 | 131.5 | 40.9 | 35.7 |
| 512 | 189.7 | 156.8 | 39.9 | 33.2 |

Mean paired lead: reading +31 % and +22 %, writing +14 % and +20 %.

These are short runs from a cool phone. They say nothing about sustained speed. 2048 tokens was not measured at normal clocks. Replies: equal at 512 prompt tokens; at 32 they part at the near-tie in `docs/phase28/CORRECTNESS.md`.

**Correction (2026-12-25):** "its own clock control" is not quite right. Our script had left a limit of 2246 MHz on cpu4 to cpu6 and 2458 MHz on cpu7, equal for both engines. With that limit cleared, Android's own heat step still gave 2246 MHz but 2746 MHz on cpu7. A repeat follows.
