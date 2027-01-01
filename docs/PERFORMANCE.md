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

## Phase 58 on Alioth

Use `bmllm.fit=on` for a fixed, greedy CPU workload in `infer` or `soak`. The kernel tokenizes first and sizes the KV cache for the encoded prompt plus all but the last prediction, capped at the ordinary context limit. The final prediction does not need another decode. For prompts of up to 16 tokens the fitting policy uses a 16-token prefill batch unless an explicit `bmllm.batch` overrides it. Chat, accelerator requests in infer mode and the default allocation policy remain unchanged.

### RAM-only comparison

One POCO F3, Stories15M Q4_0, four Gold/Prime workers, five prompt tokens and 64 predictions. Both runs used the same kernel, default clocks, worker mask and thermal guard. Both matched the [reference token IDs](../tests/vectors/stories15M-q4_0.json) and returned to Android.

| Measure | Baseline | Fitted |
|---|---:|---:|
| Context positions | 128 | 68 |
| Prefill batch | 64 | 16 |
| KV cache bytes | 884,736 | 470,016 |
| Scratch bytes | 1,206,704 | 512,176 |
| Combined bytes | 2,091,440 | 982,192 |
| Decode tokens/s | 745.08 | 741.44 |

The fitted session saved **1,109,248 bytes (53.0%)** across KV and scratch. This percentage excludes model weights, tokenizer, kernel and other memory. Each timing comes from one short run. The 0.5% difference does not establish a speed change. The [single-worker smoke test](phase50/README.md) used a different core configuration.

### Sustained run

The fitted kernel completed **1,231 iterations in 120.1 seconds** with zero mismatches. Each iteration reset the session, processed the same prompt and generated 64 tokens. Per-iteration decode throughput ranged from 661.4 to 666.8 tokens/s. This interval excludes prompt processing. The single-generation timings above come from separate boots.

The thermal guard recorded 121 samples from 40.7 to 49.2 °C with no invalid readings or throttle events. The CPU sensor is uncalibrated for this use. The separate clock controller was inactive, so its `temp=-1C` placeholder is unrelated to `guard_temp`. Android reported a 36.0 °C battery temperature after reboot. These are different sensors. A two-minute test cannot establish long-term thermal stability.

Filtered console records from 27 December 2026 include the [baseline](phase58/baseline.txt), [fitted](phase58/fit.txt) and [sustained](phase58/soak.txt) runs. All three returned to Android without a storage write from the kernel.

### Reproduce the checks

`tools/qemu-infer.sh` checks ordinary one- and four-worker output and a fitted four-worker session against the reference. The fitted check also compares memory with the four-worker baseline. Emulator rates cannot predict phone throughput.

For the physical test follow the [RAM-only deployment and recovery procedure](deployment.md). Use the same Stories15M model and phone DTB for each image. Retain `bmllm.stage=2 bmllm.smp=on bmllm.pool=f0 bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=210`. Add one row per image and capture each serial log separately.

| Run | Additional boot arguments |
|---|---|
| Baseline | `bmllm.mode=infer` |
| Fitted | `bmllm.mode=infer bmllm.fit=on` |
| Sustained | `bmllm.mode=soak bmllm.fit=on bmllm.soak=120` |

```sh
python3 -B tools/phase58/compare.py baseline.log fitted.log --soak sustained.log
```

The soak compares each generation to the first. The host checks that first sequence against the independent reference, checks the final iteration and rejects incomplete or invalid sensor reports. A sensorless QEMU guest refuses the sustained workload.
