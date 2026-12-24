# Phone comparison

Clocks: low. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 2. Speeds are medians; the range is min to max over rounds.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | asm | 409.45 | 406.19-412.71 | 101.35 | 101.33-101.37 | 78 | 10.15 | 293 |
| 32 | 32 | llama | 384.85 | 380.77-388.93 | 86.12 | 84.74-87.49 | 83 | 12.58 | 306 |
| 32 | 32 | off | 374.12 | 368.82-379.42 | 98.54 | 97.47-99.62 | 86 | 10.46 | 293 |
| 512 | 32 | asm | 361.88 | 359.50-364.27 | 81.03 | 77.76-84.31 | 1415 | 12.98 | 305 |
| 512 | 32 | llama | 418.95 | 418.80-419.10 | 58.78 | 58.29-59.28 | 1222 | 18.00 | 330 |
| 512 | 32 | off | 344.50 | 343.68-345.32 | 81.17 | 78.88-83.46 | 1486 | 12.95 | 305 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | asm | decode | 1.177 | n/a | 2 |
| 32 | 32 | asm | prefill | 1.064 | n/a | 2 |
| 32 | 32 | off | decode | 1.145 | n/a | 2 |
| 32 | 32 | off | prefill | 0.972 | n/a | 2 |
| 512 | 32 | asm | decode | 1.379 | n/a | 2 |
| 512 | 32 | asm | prefill | 0.864 | n/a | 2 |
| 512 | 32 | off | decode | 1.381 | n/a | 2 |
| 512 | 32 | off | prefill | 0.822 | n/a | 2 |

Generated tokens:

- 32/32: our runs agree; same as llama.cpp
- 512/32: our runs agree; same as llama.cpp
