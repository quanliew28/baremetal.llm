# Phone comparison

Clocks: free. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, now f16, one f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 128 | llama | 864.98 | 839.97-877.68 | 90.69 | 79.53-93.01 | 592 | 13.44 | 330 |
| 512 | 128 | now | 847.23 | 673.44-855.96 | 122.28 | 103.70-123.78 | 604 | 9.83 | 305 |
| 512 | 128 | one | 860.19 | 857.55-880.56 | 120.04 | 118.76-122.79 | 595 | 8.61 | 305 |
| 2048 | 128 | llama | 516.67 | 513.23-517.94 | 54.92 | 54.07-55.23 | 3964 | 19.21 | 367 |
| 2048 | 128 | now | 489.06 | 488.77-489.28 | 74.95 | 73.14-75.60 | 4188 | 14.28 | 339 |
| 2048 | 128 | one | 515.58 | 514.50-517.13 | 76.69 | 75.77-78.17 | 3972 | 13.57 | 339 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 512 | 128 | now | decode | 1.333 | 1.302-1.365 | 5 |
| 512 | 128 | now | prefill | 0.945 | 0.825-1.066 | 5 |
| 512 | 128 | one | decode | 1.363 | 1.266-1.461 | 5 |
| 512 | 128 | one | prefill | 1.005 | 0.978-1.032 | 5 |
| 2048 | 128 | now | decode | 1.365 | 1.333-1.397 | 5 |
| 2048 | 128 | now | prefill | 0.948 | 0.944-0.951 | 5 |
| 2048 | 128 | one | decode | 1.406 | 1.377-1.434 | 5 |
| 2048 | 128 | one | prefill | 1.000 | 0.995-1.005 | 5 |

Generated tokens:

- 512/128: our runs agree; DIFFERENT from llama.cpp
- 2048/128: our runs agree; same as llama.cpp
