# Phone comparison

Clocks: free. Model sha256 `38ebe7132eb78c3160c007f7560a0bcbecbfe5d099d8a27e3f15db46326a86cc`. Rounds: 3. Speeds are medians; the range is min to max over rounds.

K/V cache type: f16 f16, q8new q8_0, q8old q8_0.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 64 | f16 | 865.07 | 802.88-867.15 | 128.28 | 123.04-130.91 | 592 | 8.33 | 305 |
| 512 | 64 | q8new | 559.16 | 557.31-559.47 | 119.71 | 117.48-120.18 | 916 | 8.72 | 297 |
| 512 | 64 | q8old | 567.11 | 566.94-569.24 | 113.58 | 113.49-120.56 | 903 | 9.02 | 297 |
| 2048 | 64 | f16 | 501.02 | 500.28-502.68 | 77.98 | 77.22-80.23 | 4088 | 13.45 | 339 |
| 2048 | 64 | q8new | 217.36 | 217.05-217.51 | 63.98 | 63.61-64.14 | 9422 | 17.02 | 315 |
| 2048 | 64 | q8old | 224.79 | 224.76-225.02 | 66.22 | 65.80-66.30 | 9111 | 15.68 | 315 |

Generated tokens:

- 512/64: our runs DISAGREE; no llama.cpp run
- 2048/64: our runs agree; no llama.cpp run
