# Alpha 2 validation

See [Phases 51–54](../phase54/README.md) for the follow-up experiments.

## Android Adreno placement

On one POCO F3, SmolLM2 135M Instruct Q4_0, four fast cores, f32 KV, 128 context, greedy 32-token completion of “Tell me a short story about a small dog in the park.” Modes rotated for eight rounds. Medians below exclude three warmups. All 15 measured token sequences matched. A separate 12-token GPU check compared 2,456,064 words. Battery readings stayed at or below 33 C.

| Android backend | Prompt tok/s | Generation tok/s |
|---|---:|---:|
| ARM64 CPU | 468.33 | 260.78 |
| Adreno via --gpu-all | 160.28 | 47.64 |
| --gpu-all --gpu-share 50 | 245.17 | 63.09 |

Keep CPU default for this workload. The small matrices do not amortize GPU dispatch. Power telemetry was unavailable. No NPU or energy gain is claimed.

## Distributed and RAM-only checks

A Mac ran the first partition and the POCO ran the second through USB ADB. The initial prompt and a second prompt sharing two positions matched all reference logits on SmolLM2. Build the shard example for both hosts, stage the Android executable in a temporary directory and pass `--adb SERIAL /data/local/tmp/DIR/shard` to the Phase 43 coordinator. Use `--verify` for full-model comparison.

The POSIX coordinator bounds individual stage operations with `--timeout` (60 seconds by default). After a disconnect or timeout it restarts the pair and replays the current prompt from zero once. Use `--retries 0` to disable this. Invalid frames and stale acknowledgements fail closed. No durable cache migration is provided.

For independent requests, Phase 41 accepts `--policy performance` (allow warm concurrency), `balanced` (warm reserve) or `efficiency` (one generation at a time after calibration, measured normal heat required). These opt into adaptive scheduling. Efficiency limits concurrency without claiming a measured reduction in energy.

A distinct Alioth RAM-only Stories15M inference smoke test passed with 64 generated tokens and automatic return to Android. The console reported 147.34 prompt and 40.34 decode tokens/s. Thermal validation, prolonged endurance, a second phone and production recovery remain open.

## Endurance and application quality

The Android CPU endurance run used SmolLM2, four workers, context 128 and 32-token greedy replies. The test checked battery temperature before each 30-second interval. It completed 11 intervals (330 seconds) before the next reading reached the configured 40 °C stop. Decode throughput fell from 265.00 to 222.74 tokens/s between the first and last intervals. The one-hour target remains open. These are battery readings, separate from kernel thermal sensors.

The [original Tap generator](../phase39/README.md) passed **131 of 200** development cases (65.5%) on LFM3-Omni-2B Q4_0 with four host workers. There were no extra-reply passes. The 69 remaining cases failed the strict check. The 90% goal requires 180 passes. These are parameterized cases in ten domains, not an independent held-out sample.

| Domain | Passed out of 20 | Domain | Passed out of 20 |
|---|---:|---|---:|
| Arcade | 12 | Bakery | 18 |
| Bus | 13 | Garden | 15 |
| Hike | 18 | Hotel | 9 |
| Library | 13 | Pond | 14 |
| Robot | 6 | Warehouse | 13 |

## Verification scope

The Alpha 2 local workspace rerun passed 2,978 tests with 54 ignored. Later network and audio test fixes passed targeted checks. [Public integration](https://github.com/quanliew28/baremetal.llm/pull/7) passed all 15 PR checks. The [Joyeuse update](https://github.com/quanliew28/baremetal.llm/pull/8) separately passed 36 host tests. These counts cover different revisions and should not be added together.
