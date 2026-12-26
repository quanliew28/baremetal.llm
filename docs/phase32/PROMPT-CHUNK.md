# How many prompt tokens the GPU takes at once

VERIFIED ON DEVICE without Android, 2026-12-25, POCO F3, Loyal 27B (ternary), 261 prompt tokens, 64 written, GPU share
80 %, output head on the GPU. All nine runs wrote the same tokens. Raw lines: [evidence](evidence/loyal-chunk.txt).

| `bmllm.gpu_chunk=` | Reading, tok/s | Median | Writing, tok/s | Hottest |
| --- | --- | ---: | --- | ---: |
| 16 | 7.08, 7.01, 6.82 | 7.01 | 2.68, 2.47, 2.46 | 64.3 C |
| 32 | 6.32 (one run) | | 2.50 | 63.6 C |
| 64 | 7.40, 7.54, 7.37 | 7.40 | 2.50, 2.49, 2.47 | 64.0 C |

- 64 reads 6 % faster, and its slowest run beats the fastest at 16. Writing is the same; the 2.68 was the first run on
  a cool phone.
- Heat holds the clock back in every run: the GPU spends most of the time at level 3, not 7. That limits the gain.
- 64 is now the default. The memory plan takes 32 or 16 where the arena or the heap has no room.

Smaller GPU shares, one run each: 70 % read 7.59 and wrote 2.17 tok/s, 65 % read 7.17 and wrote 1.95. Both write far
more slowly, so 80 % stays.
