# Phone comparison

Clocks: free. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

K/V cache type: llama f16, ours f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | llama | 629.65 | 548.41-672.82 | 126.21 | 97.53-132.74 | 51 | 13.11 | 306 |
| 32 | 32 | ours | 683.29 | 666.51-722.57 | 142.17 | 141.86-144.50 | 47 | 7.26 | 293 |
| 512 | 32 | llama | 870.27 | 860.07-883.96 | 93.99 | 78.31-94.44 | 588 | 15.41 | 330 |
| 512 | 32 | ours | 829.92 | 821.02-835.74 | 128.44 | 122.59-130.02 | 617 | 8.23 | 305 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | ours | decode | 1.212 | 1.018-1.406 | 5 |
| 32 | 32 | ours | prefill | 1.120 | 0.994-1.247 | 5 |
| 512 | 32 | ours | decode | 1.409 | 1.264-1.553 | 5 |
| 512 | 32 | ours | prefill | 0.954 | 0.940-0.967 | 5 |

Generated tokens:

- 32/32: our runs agree; same as llama.cpp
- 512/32: our runs agree; same as llama.cpp
