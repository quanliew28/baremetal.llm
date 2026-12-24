# Phone comparison

Clocks: low. Model sha256 `c538dee0f2f34c2beaa765001d9a385ab20d47f9ac0841c6740312c72270e1e3`. Rounds: 2. Speeds are medians; the range is min to max over rounds.

K/V cache type: all f16, llama f16, parts4 f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 32 | all | 101.62 | 101.39-101.84 | 33.59 | 33.47-33.70 | 5039 | 30.87 | 920 |
| 512 | 32 | llama | 102.99 | 102.84-103.13 | 27.91 | 27.90-27.92 | 4972 | 37.06 | 983 |
| 512 | 32 | parts4 | 98.74 | 98.73-98.74 | 33.58 | 33.55-33.62 | 5186 | 31.15 | 920 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 512 | 32 | all | decode | 1.203 | n/a | 2 |
| 512 | 32 | all | prefill | 0.987 | n/a | 2 |
| 512 | 32 | parts4 | decode | 1.203 | n/a | 2 |
| 512 | 32 | parts4 | prefill | 0.959 | n/a | 2 |

Generated tokens:

- 512/32: our runs agree; same as llama.cpp
