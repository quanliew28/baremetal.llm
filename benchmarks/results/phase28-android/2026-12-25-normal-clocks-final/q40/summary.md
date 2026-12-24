# Phone comparison

Clocks: free. Model sha256 `c538dee0f2f34c2beaa765001d9a385ab20d47f9ac0841c6740312c72270e1e3`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, ours f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 170.78 | 168.46-185.16 | 43.92 | 43.47-44.53 | 188 | 23.68 | 931 |
| 32 | 32 | ours | 190.57 | 185.36-193.29 | 49.05 | 48.93-49.28 | 168 | 20.81 | 914 |
| 512 | 32 | llama | 208.76 | 208.22-209.30 | 39.05 | 38.56-40.22 | 2453 | 26.57 | 983 |
| 512 | 32 | ours | 216.34 | 215.82-216.55 | 47.67 | 47.42-47.76 | 2367 | 21.39 | 920 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.118 | 1.105-1.131 | 5 |
| 32 | 32 | ours | prefill | 1.092 | 1.039-1.145 | 5 |
| 512 | 32 | ours | decode | 1.214 | 1.188-1.240 | 5 |
| 512 | 32 | ours | prefill | 1.036 | 1.032-1.040 | 5 |

Generated tokens:

- 32/32: our runs agree; DIFFERENT from llama.cpp
- 512/32: our runs agree; same as llama.cpp
