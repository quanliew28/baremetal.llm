# Phone comparison

Clocks: low. Model sha256 `c538dee0f2f34c2beaa765001d9a385ab20d47f9ac0841c6740312c72270e1e3`. Rounds: 2. Speeds are medians; the range is min to max over rounds.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | asm | 94.92 | 94.72-95.12 | 35.50 | 35.22-35.78 | 338 | 29.02 | 914 |
| 32 | 32 | llama | 93.04 | 92.67-93.40 | 31.28 | 31.11-31.45 | 345 | 33.37 | 931 |
| 32 | 32 | off | 84.96 | 84.07-85.85 | 35.28 | 35.25-35.31 | 378 | 29.16 | 913 |
| 512 | 32 | asm | 101.29 | 101.19-101.40 | 33.55 | 33.54-33.57 | 5056 | 30.75 | 920 |
| 512 | 32 | llama | 102.61 | 102.52-102.70 | 28.05 | 28.00-28.10 | 4990 | 37.01 | 983 |
| 512 | 32 | off | 88.97 | 88.92-89.03 | 33.78 | 33.53-34.03 | 5755 | 30.57 | 919 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | asm | decode | 1.135 | n/a | 2 |
| 32 | 32 | asm | prefill | 1.020 | n/a | 2 |
| 32 | 32 | off | decode | 1.128 | n/a | 2 |
| 32 | 32 | off | prefill | 0.913 | n/a | 2 |
| 512 | 32 | asm | decode | 1.196 | n/a | 2 |
| 512 | 32 | asm | prefill | 0.987 | n/a | 2 |
| 512 | 32 | off | decode | 1.204 | n/a | 2 |
| 512 | 32 | off | prefill | 0.867 | n/a | 2 |

Generated tokens:

- 32/32: our runs agree; DIFFERENT from llama.cpp
- 512/32: our runs agree; same as llama.cpp
