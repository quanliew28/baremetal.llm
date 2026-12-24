# Phone comparison

Clocks: low. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 2. Speeds are medians; the range is min to max over rounds.

K/V cache type: all f16, llama f16, loop f16, parts4 f16, parts8 f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 32 | all | 376.33 | 375.32-377.34 | 80.28 | 78.45-82.12 | 1361 | 12.96 | 305 |
| 512 | 32 | llama | 420.49 | 419.23-421.76 | 58.80 | 57.86-59.74 | 1218 | 18.39 | 330 |
| 512 | 32 | loop | 359.70 | 356.84-362.57 | 79.29 | 77.47-81.11 | 1424 | 13.06 | 305 |
| 512 | 32 | parts4 | 360.04 | 358.47-361.60 | 77.74 | 77.06-78.41 | 1422 | 14.32 | 305 |
| 512 | 32 | parts8 | 356.69 | 355.97-357.41 | 82.55 | 81.99-83.11 | 1436 | 12.42 | 305 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 512 | 32 | all | decode | 1.366 | n/a | 2 |
| 512 | 32 | all | prefill | 0.895 | n/a | 2 |
| 512 | 32 | loop | decode | 1.349 | n/a | 2 |
| 512 | 32 | loop | prefill | 0.855 | n/a | 2 |
| 512 | 32 | parts4 | decode | 1.322 | n/a | 2 |
| 512 | 32 | parts4 | prefill | 0.856 | n/a | 2 |
| 512 | 32 | parts8 | decode | 1.404 | n/a | 2 |
| 512 | 32 | parts8 | prefill | 0.848 | n/a | 2 |

Generated tokens:

- 512/32: our runs agree; same as llama.cpp
