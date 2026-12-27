# Phases 51–54 on POCO F3 and ARM64

These Android experiments use an explicitly selected Alioth. They stage files in a temporary directory and remove them on normal exit or handled failure. They need neither root nor a bootloader change. Keep the device connected and supervised. The app-generation evaluation runs on the host.

## Phase 51 · Paced inference

```sh
engine=target/aarch64-linux-android/release/bmllm
model=models/smollm2-135m-instruct-q4_0.gguf
python3 -B tools/phase51/sustain.py --serial "$ANDROID_SERIAL" "$engine" "$model" > run.jsonl
```

Each burst launches the Android CLI, loads the model and repeats a greedy 32-token completion of `hello` for five seconds. Context is 128. The CLI checks the repeated completions. The controller checks token IDs between bursts and records battery temperature and Android thermal status between launches. The battery sensor cannot detect every transient chip temperature spike.

The default `balanced` profile uses four workers below 35.5 °C, then three with a three-second pause. `performance` keeps four workers longer. `efficiency` always limits work to two workers and pauses for six seconds. All profiles apply the two-worker limit at 37 °C or Android status 1. At 38.3 °C or status 2, the controller waits in ten-second intervals until the battery is at most 36.5 °C and status falls below 2. Missing sensors, readings outside the supported range, 40 °C or status 3 and above stop the run.

The [balanced trace](thermal.jsonl) spans 3,601.99 seconds on one USB-connected POCO F3. All 336 bursts matched. Battery readings started at 31.5 °C, peaked at 37.5 °C and finished at 37.2 °C. Android thermal status stayed at 0. The run produced 374,077 soak tokens in 1,680 active seconds, or **103.85 tokens/s** over the full hour. The controller used four, three and two workers for 33, 26 and 277 bursts respectively.

Median active decode speed fell from 260.24 to 225.59 tokens/s between the first and last five minutes, using burst start times. The **13.3% decline** exceeded the 10% target. The worker count changed during the run, so this comparison cannot isolate hardware throttling.

Active decode rates exclude pauses and launch overhead. Wall-clock throughput counts soak tokens across the entire run. No energy meter was used, so these profiles establish a duty cycle without quantifying joules per token.

## Phase 52 · Adreno Q4 loads

```sh
python3 -B tools/phase52/compare.py --serial "$ANDROID_SERIAL" "$engine" "$model"
```

`--gpu-all --gpu-loads q4-texel` opts into packaged Adreno single-token Q4_0 kernels for both single-row and four-row layouts. Batch dispatch stays unchanged. The [earlier comparison](../phase50/README.md) supplies the prompt and workload. The script checks GPU work against the CPU, then rotates CPU, global and texel modes for eight rounds, discarding three warmups. A fallback or changed token sequence fails the comparison.

Host simulation matched the scalar reference bit for bit for single-row and four-row Q4 layouts, including three-token batches.

Two separate POCO F3 comparisons each verified 8,415,744 words on the texel path. All 30 measured sequences matched the CPU. The [raw rates](adreno.jsonl) include the initial reference and checked call in each run. Each table entry is a median in tokens/s.

| Backend | First prompt | First decode | Second prompt | Second decode |
|---|---:|---:|---:|---:|
| ARM64 CPU | 471.09 | 250.96 | 447.78 | 270.75 |
| Adreno global | 159.13 | 49.16 | 159.55 | 48.91 |
| Adreno Q4 texel | 161.26 | 51.15 | 158.12 | 53.23 |

Texel decode improved by 4.0% and 8.8% over global loads. Prompt rates moved in opposite directions. CPU decode remained about five times faster, so keep the CPU default for SmolLM2.

## Phase 53 · Hexagon INT8

Supply a trusted Android ARM64 OpenUnifiedNPU CLI with Qualcomm support and its matching Hexagon v66 module. These external binaries are separate from the inference engine.

```sh
python3 -B tools/phase53/hexagon.py --serial "$ANDROID_SERIAL" /path/to/ounpu /path/to/libounpu_skel_v66.so
```

The probe asks for prepared INT8 matrix multiplication with 32 rows, 256 inner elements and 256 columns. It requires ten timed calls on `qualcomm-hexagon` with an HVX kernel, no fallback and exact CPU agreement on all 8,192 outputs.

OpenUnifiedNPU 0.1.0-alpha reported `hvx-vrmpy/3` on the POCO F3 with no fallback. All 8,192 outputs matched exactly. After one second of warmup, median host-to-host latency over ten calls was **427.291 µs** on Hexagon versus **36.250 µs** on CPU (`cpu-i8-sdot-pool/2`). The probe verifies DSP access for this isolated operation. The CPU won this comparison. DSP inference remains outside the engine.

## Phase 54 · Verified numeric controls

```text
original: Show riders starting at 7. Join increases by 11 and Leave decreases by 3.
```

For explicit numeric counters the builder reads the starting value, control labels and allowed magnitudes. The model emits a signed change per label. The builder validates the changes against the request, generates Tap source and runs a fresh sandbox check for each button. The preview includes the checks. Unrecognized requests and explicit `| check:` instructions use the [general source generator](../phase39/README.md). Review the generated behavior before installation.

```sh
cargo build --locked --release -p platform-hosted --features apps --bin bmllm
lfm=models/lfm3/LFM3-Omni-2B-Q4_0.gguf
python3 -B tools/phase39/evaluate.py "$lfm" --out target/phase54 --gate
target/release/bmllm app-trial "$lfm" tools/phase54/transfer.txt --workers 4
```

On an ARM64 host, LFM3-Omni-2B Q4_0 with greedy sampling and four workers passed **200/200** strict cases twice, up from [131/200](../phase50/README.md) with free-form source generation. The original evaluator and 200 requests were unchanged. The additional ten requests scored **7/10** on both runs. All five numeric requests passed, as did the crate tally and the fixed-level control. The text switch failed the transition check. The doubling and greeting requests hit generation limits.

The [final trial summary](trials.csv) includes every verdict. SHA-256 of the model was `6d2273a383b92dd7c5db0eb4c8dfeae13e805b485a6621c4b391ae179c2b5f28`.

The development matrix exercises closely related arithmetic requests with separate tap sequences. Its score measures the whole builder, including the constrained translator. The [additional cases](../../tools/phase54/transfer.txt) are a small, separately authored check of transfer to new prompts. Neither set establishes accuracy across arbitrary applications.
