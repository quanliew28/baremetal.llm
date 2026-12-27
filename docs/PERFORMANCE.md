# Choosing an inference backend

Start with four ARM64 CPU workers on the POCO F3. Keep the same model file, KV type, context, prompt and token count across trials. Compare generated IDs before comparing speed. Record the build revision and any throttling.

See the [paced endurance test and Q4 texel comparison](phase54/README.md) for additional Android measurements.

## Reproduce the Android comparison

Use the Android ARM64 build of the hosted CLI in a temporary device directory with the SmolLM2 135M Instruct Q4_0 file named `m`. Run this command in that directory.

```sh
./bmllm run --model m --prompt 'Tell me a short story about a small dog in the park.' \
  -n 32 --temp 0 --workers 4 --backend aarch64 --context 128 --print-token-ids
```

Repeat with `--gpu-all` and with `--gpu-all --gpu-share 50`. Rotate the three configurations for eight rounds, discard three warmups per configuration and compare medians. Use `--gpu-check` separately because checking GPU results on the CPU changes timing. Inspect GPU counters for actual submissions and fallback.

```mermaid
flowchart TD
  Op[Matrix operation] --> Eligible{GPU enabled and supported?}
  Eligible -->|No| CPU[CPU kernel]
  Eligible -->|Yes| GPU[Adreno submission]
  GPU -->|Success| Result[Use result]
  GPU -->|Failure| Copy{CPU has all rows?}
  Copy -->|Yes| CPU
  Copy -->|No| Stop[Stop until safe recovery]
  CPU --> Result
```

The CPU won both prompt processing and generation in this [small-model trial](phase50/README.md). The larger ternary Loyal model has a different memory and compute profile. See the [model comparisons](../README.md#how-fast-is-it) and [benchmark methodology](benchmarking-methodology.md).

## Sustained operation

Prompt throughput measures ingestion. Decode throughput measures successive output steps. Time to first token includes prompt work. Record each separately. Keep battery readings separate from SoC sensor readings. The Android endurance trial used a 40 °C battery stop. That was a test boundary, not a universal device limit. Respect the [kernel thermal guard](thermal.md) and platform stops. Report interrupted trials with the elapsed duration. Without reliable power samples, tokens per joule remain unknown.
