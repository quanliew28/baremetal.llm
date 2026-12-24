# Loyal 27B (ternary, CPU and Adreno 650) without Android (2026-12-25)

VERIFIED ON DEVICE: POCO F3, RAM boot, 64 greedy tokens after the `long` prompt, build c4198421. All ten runs ended with INFER PASS and wrote the same 64 tokens. The images hold the phone's own firmware and are not published.

| Run | Setting | GPU at start | Reading tok/s | Writing tok/s | Submissions at level 3 (level 5 for D) |
|---:|---|---:|---:|---:|---:|
| 1 | A: defaults, GPU share 80 | 38 C | 7.12 | 2.44 | 64 % |
| 2 | B: `gpu_heat=beside` | 38 C | 7.21 | 2.54 | 63 % |
| 3 | C: B and GPU share 77 | 38 C | 7.11 | 2.55 | 63 % |
| 4 | C | 38 C | 7.14 | 2.58 | 59 % |
| 5 | B | 38 C | 7.07 | 2.60 | 55 % |
| 6 | A | 38 C | 7.17 | 2.53 | 50 % |
| 7 | C, straight after run 6 | 54 C | 7.06 | 2.48 | 78 % |
| 8 | D: C and `gpu_pace=steps`, straight after 7 | 54 C | 6.90 | **2.15** | 83 % at level 5 |
| 9 | C, straight after 8 | 55 C | 6.55 | 2.41 | 85 % |
| 10 | C, straight after 9 | 57 C | 6.44 | 2.10 | 87 % |

- The heat pacing (level 3 from 62 C until 58 C) holds the GPU at reduced speed for half or more of the work, even from a cool start, and for 78 to 87 % when warm. The highest GPU reading was 64.7 C; the stop is at 65 C.
- The CPU slows as well when warm. Mean gold-core clock over the last 26 s: 1389 MHz (run 1), 1396 (6), 1382 (7), 1203 (9), 922 (10). Runs 9 and 10 had nearly the same GPU share at level 3 (85 and 87 %) but wrote 2.41 and 2.10 tok/s, so the CPU clock is part of the slowdown.
- Reading the sensors beside the GPU: 2.57 against 2.49 tok/s on average (+3 %, two runs each). Share 77 adds nothing to that. Both stay off by default.
- The two-step pacing was slower than the runs before and after it (2.15 against 2.48 and 2.41). **Rejected.**
- The counts cover the whole boot, load and prompt included. The runs before this phase reached 2.85 tok/s at best from a cooler phone.
- The target of 3.5 tok/s is **not reached**.
