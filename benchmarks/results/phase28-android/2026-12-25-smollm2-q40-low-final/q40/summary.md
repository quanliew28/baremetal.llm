# Phone comparison

Clocks: low. Model sha256 `c538dee0f2f34c2beaa765001d9a385ab20d47f9ac0841c6740312c72270e1e3`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, ours f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 95.24 | 92.85-96.52 | 31.55 | 30.20-31.79 | 337 | 33.60 | 931 |
| 32 | 32 | ours | 96.33 | 87.17-98.59 | 35.26 | 35.14-35.40 | 333 | 29.57 | 914 |
| 512 | 32 | llama | 102.65 | 102.56-102.80 | 27.95 | 26.75-28.12 | 4989 | 40.23 | 983 |
| 512 | 32 | ours | 102.14 | 89.92-102.39 | 33.90 | 30.25-33.94 | 5014 | 33.37 | 920 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.128 | 1.097-1.158 | 5 |
| 32 | 32 | ours | prefill | 1.005 | 0.937-1.073 | 5 |
| 512 | 32 | ours | decode | 1.199 | 1.110-1.288 | 5 |
| 512 | 32 | ours | prefill | 0.971 | 0.905-1.038 | 5 |

Generated tokens:

- 32/32: our runs agree; DIFFERENT from llama.cpp
- 512/32: our runs agree; same as llama.cpp
