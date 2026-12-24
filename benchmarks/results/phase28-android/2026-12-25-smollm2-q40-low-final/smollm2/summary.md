# Phone comparison

Clocks: low. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, ours f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 398.45 | 348.50-414.43 | 83.83 | 82.27-91.72 | 80 | 13.09 | 305 |
| 32 | 32 | ours | 403.69 | 393.07-426.28 | 99.69 | 98.34-102.47 | 79 | 10.53 | 293 |
| 512 | 32 | llama | 421.40 | 419.75-428.32 | 57.60 | 57.25-61.53 | 1215 | 18.93 | 330 |
| 512 | 32 | ours | 394.02 | 393.32-396.62 | 80.31 | 77.36-82.47 | 1300 | 13.33 | 305 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.169 | 1.129-1.208 | 5 |
| 32 | 32 | ours | prefill | 1.051 | 0.943-1.160 | 5 |
| 512 | 32 | ours | decode | 1.361 | 1.334-1.388 | 5 |
| 512 | 32 | ours | prefill | 0.932 | 0.922-0.941 | 5 |

Generated tokens:

- 32/32: our runs agree; same as llama.cpp
- 512/32: our runs agree; same as llama.cpp
