# Phone comparison

Clocks: free. Model sha256 `b9742114969df6104646cb09d86bc6bdef9eaa8f069733b7ca0637a9ad36b23c`. Rounds: 5. Speeds are medians; the range is min to max over rounds.

| prompt | reply | engine | read tok/s | range | write tok/s | range | TTFT ms | P95 token ms | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 64 | llama | 131.45 | 129.22-138.03 | 35.74 | 35.44-37.01 | 244 | 28.73 | 1119 |
| 32 | 64 | ours | 176.04 | 167.27-178.34 | 40.92 | 40.72-41.05 | 182 | 24.97 | 1104 |
| 512 | 64 | llama | 156.75 | 155.74-157.22 | 33.19 | 32.85-33.43 | 3267 | 31.07 | 1172 |
| 512 | 64 | ours | 189.74 | 189.33-191.93 | 39.90 | 39.80-39.99 | 2699 | 25.60 | 1110 |

Speed over llama.cpp, paired by round (above 1 is faster than llama.cpp).

| prompt | reply | engine | what | mean ratio | 95 % interval | n |
|---|---|---|---|---|---|---|
| 32 | 64 | ours | decode | 1.135 | 1.109-1.162 | 5 |
| 32 | 64 | ours | prefill | 1.306 | 1.220-1.392 | 5 |
| 512 | 64 | ours | decode | 1.203 | 1.192-1.214 | 5 |
| 512 | 64 | ours | prefill | 1.215 | 1.208-1.223 | 5 |

Generated tokens:

- 32/64: our runs agree; DIFFERENT from llama.cpp
- 512/64: our runs agree; same as llama.cpp
