# Phone comparison

Clocks: low. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 3. Speeds are medians; the range is min to max over rounds.

K/V cache type: after f16, before f16, llama f16.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 32 | after | 426.52 | 426.19-427.52 | 102.04 | 96.84-102.92 | 75 | 10.69 | 293 |
| 32 | 32 | before | 398.05 | 363.82-403.80 | 97.45 | 96.92-99.27 | 81 | 11.12 | 293 |
| 32 | 32 | llama | 399.29 | 395.92-414.32 | 91.28 | 82.02-91.30 | 80 | 12.41 | 306 |
| 512 | 32 | after | 392.76 | 392.72-394.31 | 78.86 | 77.25-81.92 | 1304 | 13.44 | 305 |
| 512 | 32 | before | 377.56 | 370.89-377.61 | 79.41 | 77.05-83.92 | 1356 | 13.12 | 305 |
| 512 | 32 | llama | 421.76 | 420.21-424.91 | 58.34 | 55.19-59.63 | 1214 | 18.81 | 330 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 32 | after | decode | 1.142 | 1.058-1.226 | 3 |
| 32 | 32 | after | prefill | 1.059 | 0.994-1.124 | 3 |
| 32 | 32 | before | decode | 1.112 | 0.946-1.279 | 3 |
| 32 | 32 | before | prefill | 0.965 | 0.778-1.152 | 3 |
| 512 | 32 | after | decode | 1.376 | 1.245-1.506 | 3 |
| 512 | 32 | after | prefill | 0.931 | 0.914-0.949 | 3 |
| 512 | 32 | before | decode | 1.390 | 1.180-1.600 | 3 |
| 512 | 32 | before | prefill | 0.889 | 0.865-0.913 | 3 |

Generated tokens:

- 32/32: our runs agree; same as llama.cpp
- 512/32: our runs agree; same as llama.cpp
