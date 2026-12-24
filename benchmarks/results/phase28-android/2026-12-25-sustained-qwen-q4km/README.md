# Qwen3.5 0.8B Q4_K_M for 30 minutes (2026-12-24 and 25)

VERIFIED ON DEVICE: POCO F3, Android in charge of the clocks, cable in, `taskset f0`, 4 threads, f16 K/V on both sides, each run reads 512 tokens and writes 128. llama.cpp 5f5aa6d. One 30-minute test per engine and mode.

## The result: Android in charge of the clocks, same work per minute (`paced2-*`)

One run every 20 s, 90 runs each, none late, started below 40 C with limits at 2246 / 2746 MHz. Ours `c97cbc9f`.

| Reading / writing tok/s | Ours | llama.cpp | Lead |
|---|---:|---:|---:|
| minute 1 | 196.7 / 40.1 | 156.3 / 32.9 | +26 / +22 % |
| minutes 2 to 30, mean | 171.8 / 37.7 | 129.6 / 30.3 | +33 / +24 % |
| last 5 minutes, mean | 155.0 / 36.2 | 124.4 / 29.8 | +25 / +22 % |
| full reading speed held for about | 11 minutes | 5 minutes | |

Each engine reaches the same final limit (1766 / 1862 MHz). Ours gets there later: it needs less busy time for the same work (5.8 against 7.2 s a run at first). One test per engine, ours first; energy was not measured.

## Earlier: both under a leftover cap (`paced-*`)

91 runs each, none late. Mean of minutes 2 to 30:

| | Ours (`c97cbc9f`) | llama.cpp |
|---|---:|---:|
| Reading tok/s | 124.5 | 100.3 |
| Writing tok/s | 31.3 | 25.4 |
| Seconds of work per run | 8.2 | 10.1 |

Ours: reading +24 %, writing +23 %. **Both ran under a cap of 1478 MHz (cpu4) and 1402 MHz (cpu7) that our own benchmark script had left behind**: it read Android's temporary heat cap after earlier work and wrote it back as a fixed limit (fixed since in `tools/bench/phonelib.py`). So this compares two engines at the same reduced clock, about 63 C. It does not show what Android's heat control does to either one.

## Back to back (`sustain-*`): not a fair comparison

Each run started as soon as the last ended. llama.cpp loads faster, so it rested less (busy about 67 % against 46 %). Ours (`62dd89f4`) stayed at 153.7 / 36.0 tok/s with cpu4 at 1766 MHz; llama.cpp fell from 124 to about 100.5 / 25.5 when the cap dropped to 1478 MHz. The paced tests show that ours also reads about 125 at that cap. Do not quote 154 against 100 as a lead.

`c97cbc9f` and `62dd89f4` are trial merges outside this repository's history; the engine code of `c97cbc9f` is identical to `509f660c`.
