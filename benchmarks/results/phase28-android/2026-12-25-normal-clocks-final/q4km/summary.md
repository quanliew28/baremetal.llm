# Phone comparison

Clocks: free. Model sha256 `b9742114969df6104646cb09d86bc6bdef9eaa8f069733b7ca0637a9ad36b23c`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, ours f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 130.94 | 125.14-140.15 | 36.50 | 35.53-36.77 | 245 | 28.60 | 1119 |
| 32 | 32 | ours | 175.11 | 172.26-180.49 | 41.52 | 40.96-41.62 | 183 | 24.81 | 1104 |
| 512 | 32 | llama | 156.47 | 155.74-157.15 | 33.34 | 33.17-33.66 | 3273 | 31.04 | 1172 |
| 512 | 32 | ours | 195.25 | 193.68-196.73 | 40.40 | 40.07-40.63 | 2623 | 25.26 | 1110 |
| 2048 | 32 | llama | 148.81 | 148.23-149.24 | 27.94 | 27.77-28.25 | 13763 | 36.84 | 1193 |
| 2048 | 32 | ours | 175.04 | 172.36-175.82 | 36.12 | 36.00-36.84 | 11701 | 28.71 | 1128 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.143 | 1.115-1.171 | 5 |
| 32 | 32 | ours | prefill | 1.333 | 1.241-1.424 | 5 |
| 512 | 32 | ours | decode | 1.211 | 1.203-1.220 | 5 |
| 512 | 32 | ours | prefill | 1.247 | 1.234-1.260 | 5 |
| 2048 | 32 | ours | decode | 1.294 | 1.282-1.306 | 5 |
| 2048 | 32 | ours | prefill | 1.175 | 1.162-1.188 | 5 |

Generated tokens:

- 32/32: our runs agree; DIFFERENT from llama.cpp
- 512/32: our runs agree; same as llama.cpp
- 2048/32: our runs agree; same as llama.cpp
