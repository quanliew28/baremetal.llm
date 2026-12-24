# Loyal 27B on the Adreno 650: time budget and next steps

**Measured on 2026-12-25** ([record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-25-loyal/README.md)): heat
slows both sides. The GPU's pacing holds it at level 3 for 50 to 64 % of the submissions from a cool start and 78 to
87 % when warm, and the CPU governor lowered the gold cores from about 1390 to 922 MHz in the slowest run. `gpu_heat=beside` gains about 3 %; share 77 adds nothing; `gpu_pace=steps` is slower and rejected. The
sections below were written before these runs.

Labels: MEASURED (on the phone, from `docs/phase27/evidence-*`), CALCULATED, INFERRED, VERIFIED ON HOST,
CROSS-COMPILED, IMPLEMENTED BUT UNBENCHMARKED, PROPOSED. Nothing new ran on the phone in this phase.

## One written token, cool phone (run `f-1-h100-cool`: 80 % share, head on the GPU, 351 ms, 2.85 tok/s)

| Part | ms | Source |
|---|---|---|
| GPU busy (its own counters) | 261 | MEASURED |
| CPU waits for the GPU after its own rows | 44 | MEASURED |
| heat sensor reads (403 submissions) | 17.7 | MEASURED |
| reading outputs back (13.5 MB) | 10.1 | MEASURED |
| command building, repacking activations, writing them (3.3 MB) | 3.6 | MEASURED |
| CPU-only operations (delta net, attention, SiLU, conv, quantise, ...) | about 33 | MEASURED in other profiled runs |
| outside the backend | about 22 | MEASURED, profiled run of session 14 |
| matrix work, both sides at once (the rest of 351) | about 265 | CALCULATED |
| CPU cache maintenance | 0 | the arena is non-cacheable |

- The GPU bounds the matrices (265 against 261 ms busy). It is idle for the other 86 ms or so.
- GPU weight bytes: 5.17 GB of 2-bit ternary rows and 0.56 GB of head: 5.72 GB (planned bytes), so about
  21.9 GB/s (CALCULATED). `membench` MEASURED 36 GB/s of GPU reads alone and 29 GB/s beside CPU reads.
- CPU weight bytes: 1.02 GB of `TQ1_0` rows and 46 MB of `F16` (MEASURED, session 14 byte counters). CPU rows took
  182 ms in that warmer run (5.6 GB/s, compute bound: the CPU reads 10.8 GB/s alone).
- Submissions: about 400. An empty one costs about 19 us until completion is seen (`membench`), so about 8 ms
  in all (CALCULATED; partly inside the lines above).

## The ceiling and 3.5 tok/s (286 ms), all CALCULATED

- GPU part at the measured 29 GB/s: 197 ms. With the serial 86 ms: 283 ms, 3.5 tok/s. At 36 GB/s: 4.1 tok/s.
- Plumbing only: sensor reads hidden (up to -18 ms), share near 77 % in place of 80 (about -9 ms), a faster
  read-back (about -5 ms, `platform/alioth`): about 319 ms, **3.1 tok/s**.
- **3.5 is not reached by plumbing.** It also needs the ternary kernels to stream about 24 GB/s or more, or the
  CPU-only operations to overlap the GPU (an engine change in `inference-core`), and a cool phone.
- Fusing gate and up into one submission was not built: the GPU bounds these matrices already, so it saves only
  submission costs (a few ms).

## The warm phone

MEASURED, `b-1-h0` (cooler) against `b-10-h0` (warm), head on the CPU, per written token:

| | cooler | warm |
|---|---|---|
| token | 384 ms | 482 ms |
| GPU busy | 224 | 277 (+24 %) |
| GPU busy, whole prompt | 25.57 s | 25.92 s (+1 %) |
| wait for the GPU / sensor reads | 56 / 12 | 69 / 18 |
| gold cores / L3 at the end | 1382 / 921 MHz | 1171 / 729 MHz |

- The GPU slows in writing but not in the prompt, which runs first, while the phone is cooler.
- INFERRED, likeliest cause: the GPU's own pacing (`platform/alioth/src/gpu/compute.rs`): from 62 C it runs at
  speed level 3 (441.6 MHz of 670) until 58 C. The thermal guard saw 64 C in warm runs. **No log records the level**, so this is
  not shown. Lower memory bandwidth when warm would also fit.
- The CPU governor lowers gold cores and L3 (MEASURED), which slows the CPU rows and the serial part.
- The 30-minute chat fell from 2.29 to 1.58 to 1.76 tok/s; it also had a fuller context, so heat is not the whole of it.

PROPOSED, within the present limits (65 C stop, 60 C start unchanged):
1. Log it: done, `GPU_LEVELS` below.
2. If level 3 explains it, try `bmllm.gpu_pace=steps` (run D). The risk is more stops at 65 C.
3. `membench` on a warm phone, to see whether memory itself slows.

## Changes made (off by default)

1. `Runner::heat_beside` / `GpuBackend::set_heat_beside`: when a sensor reading is due, take it while the GPU is
   still at the submission, not after. Same sensors, same number of readings, same limits; the completion wait is
   unchanged; a failed submission is read again. The reading is at most one submission older (about 4 ms).
   Saving: at most 17.7 ms a token, less where the GPU has already finished (CALCULATED).
2. `GpuBackend::set_choice`: the measured backend choice (`crates/gpu-offload/src/choice.rs`). `Q4_0` and `Q8_0`
   stay on the CPU; so do ternary and `Q3_K` matrices under 4.2M weights (break-even CALCULATED, not measured).
   It never applies to a split load, whose CPU does not have the GPU's rows. **It changes nothing for Loyal**, and
   without `--gpu-all` the 4- and 8-bit rule is already in force.

Temperature is not an input of the choice: on a warm phone the CPU loses clock too (1382 to 1171 MHz), and for
Loyal the GPU stays much faster. Batch size is not either: only very small matrices depend on it.

VERIFIED ON HOST: `cargo test -p gpu-offload -p gpu-runner` passes (two new tests in `tests/offload.rs`: same
tokens with the early reading, also with a heat stop or an unreadable sensor; the choice leaves a small model to
the CPU). `cargo clippy --all-targets` on both is clean. CROSS-COMPILED: both crates for `aarch64-unknown-none`,
`bmllm` for Android, and the `alioth-gpu-infer` kernel check. IMPLEMENTED BUT UNBENCHMARKED.

## Wired in (all off by default)

| Option | Bare metal | Android |
|---|---|---|
| sensors read beside the GPU | `bmllm.gpu_heat=beside` | `BMLLM_GPU_HEAT_BESIDE=1` |
| pacing: level 5 from 62 C, 3 from 63.5 C, back to 7 at 58 C | `bmllm.gpu_pace=steps` | none |

Every `gpuinfer` run now prints `BMLLM: GPU_OPTIONS heat=.. pace=..` after loading and, after `GPU_END`,
`BMLLM: GPU_LEVELS pace=.. changes=N max_mc=.. l<level>=<submissions>/<GPU busy ms> ..`. The counts cover the whole
boot (load, prompt, writing). `max_mc` is the highest value the GPU device itself read. The level is looked at
every 256 submissions, so about twice a written token.

VERIFIED ON HOST with the options on: a heat stop, an unreadable sensor, a submission that times out and a missing
fence word end as before, with the same tokens (`gpu-offload` `tests/offload.rs`); the pacing table, the 60 C and
65 C limits and the one-second timeout (`platform/alioth`, `cargo test --features gpu-suite`). The hardware
watchdog code is not touched. CROSS-COMPILED: `alioth-gpu-infer` kernel. IMPLEMENTED BUT UNBENCHMARKED.

## Phone runs A to D

One image, built once from the repository root. `$FW` is the phone's firmware directory; the outputs contain the
firmware and must not be shared or committed. `$DTB` is the phone's device tree.

```sh
IMG=$(BMLLM_GPU_FW=$FW BMLLM_MODEL_PATH=/absolute/path/stories15M-q4_0.gguf \
  kernel/mkimage.sh --features alioth-gpu-infer,alioth-gpu-start-fw | tail -n 1)
BASE="bmllm.stage=2 bmllm.smp=on bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.models=dsu \
bmllm.model=models/loyal-6gb.gguf bmllm.ufs_kib=256 bmllm.governor=on bmllm.cpufreq=10 bmllm.memclk=2092 \
bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=330 bmllm.prompt=long bmllm.tokens=64 bmllm.gpu=infer \
bmllm.gpu_level=7 bmllm.gpu_arena_mb=5650 bmllm.gpu_head_share=100 bmllm.mode=gpuinfer"
box() { tools/alioth-bootimg.sh --dtb "$DTB" --image "$IMG" --out target/alioth/gpu-$1.img --cmdline "$BASE $2"; }
box A "bmllm.gpu_share=80"
box B "bmllm.gpu_share=80 bmllm.gpu_heat=beside"
box C "bmllm.gpu_share=77 bmllm.gpu_heat=beside"
box D "bmllm.gpu_share=77 bmllm.gpu_heat=beside bmllm.gpu_pace=steps"
```

Boot each with `fastboot boot target/alioth/gpu-<X>.img` (RAM only).

- A is the best known setting (share 80, head on the GPU, run `f-1`), not the code's head share default of 0.
- A, B, C: each from a GPU under 35 C. Best as A B C C B A.
- D: boot a C image, let it finish, then boot D at once. Then, after another C run, boot C at once: that is D's
  control. A GPU at 60 C or more is refused ("GPU too warm"); wait until it is below and note the temperature.
- Keep the whole log. Compare `decode_tok_s`, `TOKENS` (the same 64 in every run, starting `279,491,11554`),
  `GPU_STATS all` (`wait`, `heat`), `GPU_SENSOR`, `GPU_LEVELS`, and for D against its control also any
  `heat limit` line: the steps keep a higher speed nearer the 65 C stop.

Android, if wanted: `bmllm run --model <loyal-trunc> --gpu --gpu-max-clock --gpu-share 80 -n 64
--print-token-ids`, alternating with and without `BMLLM_GPU_HEAT_BESIDE=1`.

Warm memory: `bmllm.mode=membench` directly after a run of A, against a cool one.

## Limits

One run each behind most figures; the CPU-only and outside-backend lines come from other runs than the token total.
The ceiling assumes the measured `membench` rates are what a kernel can reach. The choice's threshold is calculated.
