# Compatibility

## Hardware

The only supported bare-metal device is the **Xiaomi POCO F3 (alioth, SM8250 /
Snapdragon 870)**. The same alioth board is also sold as the Redmi K40 CN
(`M2012K11AC`) and Xiaomi Mi 11X India (`aliothin`) according to
`docs/hardware/alioth-capability-matrix.md`; the committed physical evidence
was collected on a POCO F3 Global (`M2012K11AG`), so the other alioth model
variants have not been independently tested here. **All other phones:
NOT TESTED.** Do not deploy to a phone that is not alioth.

Status words below are copied from
`docs/hardware/alioth-capability-matrix.md` and the Phase 22 capability matrix
(internal record); no status is upgraded here. Rows changed on 2026-12-25 name
their own records.

### Status classes

From `docs/hardware/alioth-capability-matrix.md`:

* **device-verified** — read from this phone under Android (read-only).
* **source-verified** — read from pinned sources, not yet executed here.
* **external-device-verified** — a pinned third-party alioth project reports
  this from a real alioth unit; corroborates but is not a measurement on our
  unit.
* **emulator-verified** — verified only in QEMU/emulator. No Phase 0 item is
  `emulator-verified`; QEMU evidence never completes a physical milestone.
* **unsupported** — known not to work / not available in the planned
  open-source bare-metal path.
* **unresolved** — not verified, contradictory, or needs an experiment.

From the Phase 22 capability matrix (internal record):

* Statuses: **SOURCE VERIFIED**, **HOST TESTED**, **EMULATED**,
  **PHYSICAL VERIFIED**, **FAILED**, **BLOCKED**, **NOT TESTED**.
* A mock or the Mac never counts as the phone. Phone results are in
  `benchmarks/results/phase22-device/` (2026-12-20).

### Alpha 2 update

See [hardware support](PORTING.md) for Joyeuse host validation, and [POCO results](phase50/README.md) for Android Q4_0 CPU/GPU measurements, USB sharding and RAM-only inference. The table below preserves earlier workload-specific evidence.

### Phase 22 capability status (POCO F3 / alioth)

| Capability | Bare metal (kernel) | Android | Evidence and limits |
|---|---|---|---|
| CPU inference, NEON and dot product | PHYSICAL VERIFIED | PHYSICAL VERIFIED | prefill at 512 tokens 1.34x to 1.39x (bare metal) and 1.30x to 1.36x (Android) of Phase 21, same tokens, decode unchanged; 30-minute run passed. llama.cpp on the phone still has faster prefill (Qwen3.5 Q4_K_M 144.7 vs 156.4 tok/s with 64-token chunks); Qwen3.5 decode is now 35.7 vs 33.5 tok/s (README, December 2026, one phone, one workload) |
| OpenUnifiedNPU CPU backend | EMULATED (`tools/qemu-ounpu.sh`) | PHYSICAL VERIFIED, slower than the own CPU engine | opt-in; default builds contain no OpenUnifiedNPU |
| OpenUnifiedNPU Vulkan (Adreno 650) | not available | PHYSICAL VERIFIED as a test program: correct, but 5 to 6 tok/s, slower than the CPU; not in the APK | no acceleration claim; reported as GPU only when the GPU ran the work; CPU fallback is counted and shown |
| Hexagon HVX | transport HOST TESTED with mocks; device BLOCKED | NOT TESTED | no firmware loaded, no DSP started (internal record) |
| Hexagon HMX | unsupported | unsupported | v66 has none; discovery never reports it |
| HTA | no support claimed | no support claimed | no verified interface |
| Prepared regions | HOST TESTED, F32 only | HOST TESTED, Q8_0 only, CPU device class | other types are refused with a typed reason; speed NOT TESTED |
| Quarantine of memory after a failed submission | HOST TESTED + EMULATED | HOST TESTED | gate G-A open for host work only |
| Thermal limits and rapid-rise stop | PHYSICAL VERIFIED: limits enforced during bare-metal runs; two Phase 22 phone runs stopped with `RapidRise` (see `benchmarks/results/phase22-device/2026-12-20-qwen-decode/README.md` and `2026-12-20-fixed-clock/README.md`) | Android controls its own limits | limits unchanged since Phase 21 |
| Ternary Loyal 6GB (TQ1_0, rotated) | BARE-METAL HARDWARE VERIFIED, CPU alone and with the GPU (`docs/phase27/SESSION-15.md`) | does not fit in full; 12 layers of it were run | HOST TESTED on a Mac (`docs/phase24/PARITY.md`) |
| Mixture of experts | see `docs/phase20/moe.md` (Granite) | same | Phase 22 added nothing: no such model on this machine; no Qwen 35B A3B claim |

### Hardware facts (alioth)

| Item | Fact | Classification |
|---|---|---|
| SoC / platform id | SM8250 v2.1 (`msm-id 356 / 0x20001`), `qcom,kona` | device-verified |
| Boot environment / exception level | Linux boots at EL1 non-secure; Qualcomm hypervisor owns EL2 | source-verified + external-device-verified |
| CPU clusters | 4x Kryo Silver (A55-derived), 3x Kryo Gold (A77), 1x prime A77; 8 CPUs | device-verified |
| GIC | GICv3 (`arm,gic-v3`), 8 cores, no ITS/LPIs | device-verified (DT, `/proc/interrupts`) + external-device-verified |
| Timer | ARM generic timer at 19,200,000 Hz | device-verified (DT, `/proc/iomem`) + external-device-verified |
| Display / continuous-splash framebuffer | `cont_splash_region@9c000000`, 1080x2400, 32 bpp, stride 4320 bytes; handoff scanout state | geometry source-verified + external-device-verified; handoff state external-device-verified + unresolved on this unit |
| Touchscreen controller | FocalTech FTS SPI controller, application IC ID `0x5652`, FW `0x1d`, vendor ID `0x8d`; exact marketing part number unresolved | device-verified (ID/FW/vendor/driver/bus); part naming unresolved |
| Board variants | POCO F3 Global `M2012K11AG`, Redmi K40 CN `M2012K11AC`, Mi 11X India `aliothin`; same alioth board | device-verified + source-verified |
| UFS / partitions | Micron UFS on this unit; GPT/by-name partitions; A/B slots, active slot `_a` | device-verified (+ external-device-verified for another alioth unit) |
| USB | DWC3 at `0xa600000`, `maximum-speed="high-speed"` (USB 2.0 only); CDC-ACM console path | device-verified (hardware) + external-device-verified + committed physical log |
| Charger / gauge | PM8150B SMB5 main path; bare-metal charger/gauge support | device-verified + source-verified; bare-metal unsupported |
| Thermal sensors / limits | 93 thermal zones exposed by Android; bare-metal monitoring with fixed limits and a rapid-rise stop; with `bmllm.cpufreq=` the CPU clock is also stepped down, and the brake and governor are opt-in (`docs/phase35/THERMAL-GOVERNOR.md`) | device-verified (zones/temps) + source-verified (DT) + physical-verified (bare-metal thermal stops, `benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19-memclk/README.md`) |
| Adreno 650 GPU | Requires Xiaomi-signed `a650_zap.mbn` and other firmware; `drivers/adreno` starts it with the phone's own firmware | BARE-METAL HARDWARE VERIFIED for the ternary Loyal model; the firmware is not in this repository |
| Hexagon DSP / FastRPC / NPU | cDSP/ADSP/NPU present; Android FastRPC/HVX verified externally; bare-metal loading needs signed firmware and transport | external-device-verified / source-verified (Android); bare-metal unsupported/unresolved |
| APSS watchdog at bootloader handoff | No device evidence that ABL leaves a short-bark reset watchdog running; exact handoff register state unread | unresolved (handoff register state); source-verified/external-device-verified for behavior |
| Fingerprint, haptics, WiFi/BT, NFC, audio, camera | Peripherals listed in `docs/hardware/alioth-capability-matrix.md` §11 | device-verified / source-verified / external-device-verified; mainline support unsupported for several |

### Other phones

**NOT TESTED.** No other phone model, including other SM8250 devices, is
supported or verified. The deployment tools actively refuse non-alioth
identity strings and unmanifested or non-alioth images
(`docs/phase23/deployment-safety.md`), but those checks are not proof that a
different device is safe to use.

## Host OS

* **Linux**: the public CI jobs in `.github/workflows/ci.yml` run on
  `ubuntu-latest` (lint, tests, no_std builds, Android library).
* **macOS**: the committed host measurements and the development setup were
  done on Apple-silicon macOS (README, `docs/STATUS.md`).
  The scripts are POSIX shell + Python 3 and fall back to `shasum`/`sysctl`
  when GNU tools are absent.
* **Windows**: **NOT TESTED**; the scripts are bash/POSIX and no Windows
  evidence is committed.

Hosted CI itself was **BLOCKED** by a GitHub account billing problem when last
checked (`docs/STATUS.md`); local runs of the equivalents are the evidence.

## Rust toolchain

From [`rust-toolchain.toml`](../rust-toolchain.toml) and root
[`Cargo.toml`](../Cargo.toml):

| Item | Value |
|---|---|
| Channel | `stable` (rustup installs it on entering the repository) |
| Minimum Rust version | `1.94` (`workspace.package.rust-version`) |
| Checked with | `1.94.1` and `1.100.0` |
| Components | `rustfmt`, `clippy`, `llvm-tools` |
| Targets | `aarch64-unknown-none` (freestanding kernel), `aarch64-linux-android` (Android JNI library) |
| Edition / resolver | 2021 / resolver 2 |

The freestanding kernel (`kernel/`), the Android JNI library
(`platform/android/`) and the optional `integrations/` workspaces are outside
the root workspace (root `Cargo.toml` `exclude`).

## Android API levels

From [`apps/android/app/build.gradle.kts`](../apps/android/app/build.gradle.kts):

| Setting | Value |
|---|---|
| `compileSdk` | 36 |
| `minSdk` | 26 |
| `targetSdk` | 36 |
| ABI built by `apps/android/build-release.sh` | `arm64-v8a` only |
| NDK | `28.2.13676358` |
| JDK | 17 (build prerequisite, `docs/QUICKSTART.md`, `CONTRIBUTING.md`) |

The phone evidence is on the POCO F3 (Android) only; other Android devices
are **NOT TESTED**. Developer-signed APKs (`--dev`) are for local use only
(`docs/phase23/android-release.md`).

## Models and quantisation

Status words are copied from `docs/STATUS.md` and the Phase 22 capability matrix
and plan (internal record); no status is upgraded here. `EMULATED` covers QEMU; `HOST TESTED` covers tests and
benchmarks on a computer. Weight files are never committed; they are fetched
by [`tools/models/fetch.sh`](../tools/models/fetch.sh).

| Model | F32 | F16 | Q8_0 | Q4_0 | Q4_K_M | Evidence and limits |
|---|---|---|---|---|---|---|
| TinyStories `stories15M` | HOST TESTED | HOST TESTED | HOST TESTED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | NOT TESTED | Token-for-token llama.cpp parity on host for F32/F16/Q8_0/Q4_0 (scalar and aarch64 backends); Q4_0 embedded kernel in QEMU 64/64 tokens (`tools/qemu-infer.sh`); first physical bare-metal inference ran stories15M on the POCO F3 (`docs/STATUS.md` §5). |
| TinyStories `stories260K` | HOST TESTED | HOST TESTED | HOST TESTED | HOST TESTED, EMULATED | NOT TESTED | Host parity for F32/F16/Q8_0/Q4_0; Q4_0 used in QEMU disk/lifecycle tests and the Android app test suite. |
| TinyLlama 1.1B | NOT TESTED | NOT TESTED | HOST TESTED | HOST TESTED | NOT TESTED | Q8_0/Q4_0 llama.cpp parity on host; optional large F16 is not in the default fetch/parity set. Q4_0 has Android phone runs, CPU and GPU (`docs/phase26/GPU-SESSION-6.md`, `-7`, `-10`); bare metal NOT TESTED. |
| SmolLM2 135M (base and Instruct) | NOT TESTED | NOT TESTED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | NOT TESTED | Q8_0/Q4_0 host parity; Android and bare-metal CPU runs and benchmarks PHYSICAL VERIFIED (SmolLM2-Instruct Q4_0, SmolLM2 Q8_0); QEMU disk/lifecycle/chat. Phase 22 notes SmolLM2 Q4_0 was not on the phone disk for the fixed-clock comparison (NOT TESTED there). Optional F16 NOT TESTED. |
| Qwen3.5-0.8B | NOT TESTED | HOST TESTED | NOT TESTED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | F16 is the conversion intermediate and parity reference, not a default published model. Q4_0/Q4_K_M have stored vectors and host parity; QEMU runs Qwen3.5 Q4_0 (infer + chat) and resident Q4_K_M (16/16 tokens exact; paged kernel mode NOT SUPPORTED). Android and bare metal PHYSICAL VERIFIED (Q4_K_M passes 1, 10 and 30 minutes; Q4_0 has a 64-token bare-metal run). Q8_0 has no published artifact or stored parity vector: NOT TESTED. |
| Granite 3.1 1B-A400M (mixture of experts) | NOT TESTED | NOT TESTED | HOST TESTED | NOT TESTED | NOT TESTED | Q8_0 hosted parity (63/64 top-1 per prompt with near-tie exemption); no such model on the test machine in Phase 22, Android and bare metal NOT TESTED (`docs/phase20/moe.md`). |
| LFM3-Omni-2B (text, pictures, sounds, speech) | NOT TESTED | NOT TESTED | NOT TESTED | HOST TESTED, EMULATED, PHYSICAL VERIFIED | NOT TESTED | Needs the `mmproj` file for pictures, sounds and speech (`docs/lfm3/REPORT.md`). Not on Android as a test subject. |

The ternary Loyal model (TQ1_0, `qwen35`) does not fit these columns: bare metal
runs are recorded in `docs/phase27/SESSION-15.md`.

On 2026-12-25 every `.gguf` model file on the development Mac (all of the above
except Granite, which is not there) was accepted by `inspect`, the loader and
the tokenizer (`cargo test --release -p model-store --test real_files --
--ignored`, HOST TESTED; loading only, no output compared).

### What a model file must satisfy

Anything else is refused with a message naming the key
(`docs/phase34/GGUF-COMPATIBILITY.md`):

* architecture `llama`, `qwen35`, `lfm3` or `granitemoe`;
* `llama` and `granitemoe`: context at most 16,777,216, embedding 65,536,
  feed-forward and shared expert 262,144, heads 1,024;
* `llama` and `granitemoe`: no RoPE scaling (type `none`, or `linear` with
  factor 1) and no sliding attention window;
* `llama`: head width equal to embedding / heads;
* `lfm3`: sliding window at most 16,777,216, head width at most 512;
* begin, end and unknown token ids inside the vocabulary.

Quantisation notes:

* Stored weight types covered by the engine: `F32`, `F16`, `Q8_0`, `Q4_0`,
  `Q4_1`, the K-quants `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, and the ternary
  `TQ1_0`, including the `Q4_K_M`/`Q5_K_M`
  mixtures that use llama.cpp's per-tensor selection (Qwen3.5 Q4_K_M contains
  132 Q4_K, 27 Q6_K and 140 F32 tensors). `Q8_K` is an activation/intermediate
  type only. The IQ formats are not supported (`docs/phase21/k-quants.md`).
* `Q4_1` (HOST TESTED; NOT TESTED on the phone, in QEMU or on the GPU): the
  CPU only. Scalar reference and an SDOT kernel with the same bits; without
  DotProd the reference runs. Common "Q4_0" files hold a few such tensors
  (`bartowski` SmolLM2-135M-Instruct Q4_0: 3 of 272); that file answers "The
  capital of France is Paris." as llama.cpp does (first 7 tokens checked). No
  GPU kernel reads it, so such a matrix stays on the CPU. In the three-
  dimensional expert stacks of a mixture-of-experts model it is refused.
* K-quant accuracy uses the owner's exact-math rule against an f64 reference;
  greedy token parity is against llama.cpp (`docs/phase21/k-quants.md`).
* Paged weights work on the host (`crates/paged-weights`); paged kernel
  mode is **NOT SUPPORTED** / NOT TESTED (`docs/STATUS.md`).
* Optional OpenUnifiedNPU backends are covered in the capability table above:
  the Android CPU adapter is PHYSICAL VERIFIED as a test (slower than the
  native engine), the Vulkan test program is PHYSICAL VERIFIED on its own
  bound and not in the APK, and the kernel variant is EMULATED in QEMU only;
  they are not part of default builds.
