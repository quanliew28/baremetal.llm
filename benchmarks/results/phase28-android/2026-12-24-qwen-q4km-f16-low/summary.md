# Phone comparison

Clocks: low. Model sha256 `b9742114969df6104646cb09d86bc6bdef9eaa8f069733b7ca0637a9ad36b23c`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 71.55 | 70.14-72.93 | 23.59 | 23.09-23.82 | 448 | 44.35 | 1119 |
| 32 | 32 | ours | 92.57 | 90.95-93.59 | 29.73 | 29.65-29.82 | 347 | 34.29 | 1104 |
| 512 | 32 | llama | 76.78 | 76.57-76.82 | 21.28 | 21.04-21.38 | 6669 | 49.48 | 1172 |
| 512 | 32 | ours | 93.64 | 93.11-94.45 | 28.70 | 28.48-28.76 | 5469 | 35.79 | 1110 |
| 2048 | 32 | llama | 71.97 | 65.08-72.69 | 17.84 | 11.04-18.09 | 28457 | 101.19 | 1193 |
| 2048 | 32 | ours | 83.75 | 74.57-83.98 | 24.53 | 22.00-25.01 | 24454 | 48.87 | 1128 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.265 | 1.245-1.284 | 5 |
| 32 | 32 | ours | prefill | 1.293 | 1.250-1.336 | 5 |
| 512 | 32 | ours | decode | 1.347 | 1.335-1.359 | 5 |
| 512 | 32 | ours | prefill | 1.222 | 1.214-1.230 | 5 |
| 2048 | 32 | ours | decode | 1.497 | 1.152-1.842 | 5 |
| 2048 | 32 | ours | prefill | 1.155 | 1.143-1.167 | 5 |

Generated tokens:

- 32/32: our runs agree; DIFFERENT from llama.cpp
- 512/32: our runs agree; same as llama.cpp
- 2048/32: our runs agree; same as llama.cpp
