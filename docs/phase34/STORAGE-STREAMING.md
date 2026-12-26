# Models larger than memory: would streaming be fast enough?

2026-12-25. Storage speed MEASURED on the phone, the rest CALCULATED. Decision: not built for ordinary (dense) models.
Open for mixture-of-experts models until there is such a file to measure.

## Storage speed

The phone reads the 6,163,839,520 bytes of Loyal 27B from its internal storage without Android in 19.07 and 20.58 s
(two boots, `MODEL_LOAD read_ms`): 323 and 300 MB/s, in order, 256 KiB at a time, while the file is also hashed and
unpacked. Reads in random order were not measured and will not be faster. A fetched weight costs at least this.

## Dense models

Every token needs every weight, always in the same order. So a cache of recent weights never hits; the best plan keeps as
much as fits for good and reads the rest for each token:

    tokens/s <= storage speed / bytes that do not fit

With 5.7 GB in memory (what Loyal uses), and no time at all for computing:

| Weights | Read for each token | tok/s at 323 MB/s | tok/s at 2.9 GB/s |
| ---: | ---: | ---: | ---: |
| 7 GB | 1.3 GB | 0.25 | 2.2 |
| 8 GB | 2.3 GB | 0.14 | 1.3 |
| 10 GB | 4.3 GB | 0.08 | 0.7 |
| 14 GB | 8.3 GB | 0.04 | 0.3 |

The last column is the raw line rate of a two-lane UFS HS-G4 link, which no real transfer reaches. For 3 tok/s at the
measured speed at most 108 MB may be missing for each token: a model 2 % over the memory. Overlapping reads with computing
hides the computing, not the reads. So a smaller quantization of the same model is always the better choice.

## Mixture-of-experts models

Only the chosen experts are needed, so a cache can hit. An example, not a real model: experts that need 1 GB for each
token.

| Not in memory | Read for each token | tok/s at 323 MB/s |
| ---: | ---: | ---: |
| 100 % | 1000 MB | 0.3 |
| 70 % | 700 MB | 0.5 |
| 30 % | 300 MB | 1.1 |
| 10 % | 100 MB | 3.2 |

Useful speed needs about nine of ten experts to be in memory already. Whether a model's choices repeat that often has to be
measured on that model; none is here, and the made-up one in the tests says nothing about it. The hosted programs have the
bounded expert cache and count its hits (`docs/phase20/moe.md`), so the first step is to run them on a real file.

## Not measured

Heat and power of reading without a pause, and reads in random order. Neither can turn the dense result around.
USB and Wi-Fi are slower still (uploads: 17 MB/s) and are not a source of weights.
