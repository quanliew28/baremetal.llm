# Phase 36: performance results

2026-12-25, POCO F3 without Android, one run each, so these are single values and not a benchmark.

| What | Value |
| --- | --- |
| Name, TCP, TLS, redirect and size of a file on Hugging Face | 0.57 s and 0.83 s |
| 91.9 MB over HTTPS with SHA-256, with one cut and the pause after it | 11.5 s, 8.0 MB/s on average |
| 91.7 MB over HTTPS with SHA-256, no cut | 9.8 s, 9.4 MB/s on average |
| Highest rate the phone reported in the two downloads | 10.2 and 11.1 MB/s |
| Longest single turn while the downloaded model was loaded | 262 ms |
| Longest turn of the main loop since the start | 25 ms |

What limits the rate (internet line, relay, USB, TLS or hashing) was not measured. The 25 ms are over the aim of 20 ms; which
part took them was not measured either.
