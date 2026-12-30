<h1 align="center">baremetal.llm</h1>

<p align="center"><b>Run a language model directly on a POCO F3, with Android still on disk.</b></p>

<p align="center">
  No Linux. No Android. No libc.<br>
  Just a Rust kernel that boots a phone straight into a language model.
</p>

<p align="center">
  <a href="https://github.com/quanliew28/baremetal.llm/actions/workflows/ci.yml"><img src="https://github.com/quanliew28/baremetal.llm/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public main CI"></a>
  <img src="https://img.shields.io/badge/bare_metal-ARM64-blue" alt="Bare-metal ARM64">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Rust-no__std-orange?logo=rust" alt="Rust, no_std">
  <img src="https://img.shields.io/badge/operating_system-none-black" alt="Operating system: none">
  <img src="https://img.shields.io/badge/status-alpha-red" alt="Status: alpha">
  <a href="https://github.com/quanliew28/baremetal.llm/stargazers"><img src="https://img.shields.io/github/stars/quanliew28/baremetal.llm?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <img src="docs/hardware/alioth-stage1-first-boot.jpg" width="300" alt="The POCO F3 showing the bare-metal kernel's first-boot diagnostic screen: labelled colour bars and boot facts">
</p>
<p align="center"><sub>Not a render. The first boot on a real POCO F3, with no operating system (December 2026).</sub></p>

[Search the wiki](https://quanliew28.github.io/baremetal.llm/) · [Start here](docs/QUICKSTART.md) · [Documentation](docs/README.md) · [Hardware](docs/PORTING.md) · [Benchmarks](docs/PERFORMANCE.md) · [Roadmap](docs/ROADMAP.md) · [Contributing](CONTRIBUTING.md)

## The short version

**baremetal.llm** is a Rust inference engine for GGUF models. The freestanding kernel loads into RAM over USB, starts eight cores on the POCO F3 and draws its own chat interface. You can also use the engine on a computer, under Android or in QEMU.

| Alpha 2 capability | Verified scope |
|---|---|
| POCO F3 (Alioth) | Android and RAM-only kernel inference. [Deployment and recovery](docs/PORTING.md) |
| Redmi Note 9 Pro (Joyeuse) | [M3-B.3 host validation](docs/M3B3-VALIDATOR.md) and device-tree inspection. Boot remains unverified |
| Distributed inference | [Independent API requests or a split model](docs/DISTRIBUTED.md). A Mac and one POCO matched full-model logits over USB and Wi-Fi, including checkpoint recovery and worker rejoin |
| Tap applications | [Generate and test programs](docs/phase39/README.md). See [numeric controls and general app results](docs/phase54/README.md). Review behavior before installing |

```mermaid
flowchart TD
  CLI[Hosted CLI] --> Engine[Shared Rust inference core]
  Android[Android JNI] --> Engine
  Kernel[Alioth or QEMU kernel] --> Engine
  Model[GGUF weights and tokenizer] --> Engine
  Engine --> CPU[Scalar or ARM64 CPU]
  Engine --> GPU[Optional Adreno on Alioth]
```

See the [architecture guide](docs/ARCHITECTURE.md) for execution and memory contracts.

**One 10-minute run of Qwen3.5 0.8B on the phone, no operating system:**

| Average speed | Peak temperature | Wrong tokens |
|:---:|:---:|:---:|
| **26.5 tok/s** | **65.5 °C** | **0** |

**Don't have the phone?** You can boot the same kernel on your computer, in an
emulator:

```sh
git clone https://github.com/quanliew28/baremetal.llm && cd baremetal.llm
tools/models/fetch.sh     # download and prepare the models (a few GB)
tools/qemu-infer.sh       # boot the kernel and run a tiny story-writing model
```

An emulator shows that it works, not how fast it is. You need Rust, QEMU and a
few build tools; see the
[quick start](docs/QUICKSTART.md).

<p align="center">
  <img src="docs/screenshots/phase14/host-synthetic/theme-Phosphor-Green-chat-1080x2400-synthetic.png" width="260" alt="The bare-metal chat screen with an on-screen keyboard and live speed and memory readouts">
  &nbsp;&nbsp;
  <img src="docs/screenshots/phase14/android-emulator/chat.png" width="260" alt="The Android app's chat screen">
</p>
<p align="center"><sub>Left: the bare-metal chat screen, rendered on a computer with sample data. Right: the Android app, in the emulator.</sub></p>

If this made you smile, **[give it a star](https://github.com/quanliew28/baremetal.llm/stargazers)**
so more people find it.

> **What this is, honestly:** a research project and an early developer preview
> (`0.1.0-alpha.2`). It works end to end, but bare metal supports exactly one
> phone, and things will break between versions. Every claim in the docs says
> how it was tested: on the phone, in an emulator or on a computer. See
> [`SECURITY.md`](SECURITY.md) and [`CHANGELOG.md`](CHANGELOG.md).

## One engine, four places to run it

| | Runs on | What it is |
|---|---|---|
| **Bare metal** | Xiaomi POCO F3 (`alioth`, Snapdragon 870) | A freestanding `no_std` kernel, booted into RAM over USB. It uses all 8 CPU cores and draws a chat interface on the screen. You type by touch, over USB serial, or on a web page it serves over the USB cable. Models are built into the boot image or read, read-only, from a disk image prepared under Android. It never writes to the phone's storage. |
| **Android app** | ARM64 Android 8.0+ (API 26+; tested on the POCO F3 only) | A Jetpack Compose chat and benchmark app that calls the same Rust engine through JNI. |
| **Command line** | Your computer (developed on Apple-silicon macOS) | The `bmllm` tool for running models, benchmarks and checks. |
| **QEMU** | Any machine with `qemu-system-aarch64` | The bare-metal kernel in an emulated ARM64 machine, with no phone needed. |

All four share one inference core (`crates/inference-core`) with a portable
scalar backend and an ARM NEON/dot-product backend. The NEON kernels are
tested against the scalar reference: quantized kernels give bit-identical
results, and floating-point kernels match within documented tolerances.

## What works on the phone today

Bare metal on the POCO F3, with how each item was checked:

| Item | Status |
|---|---|
| Boot into RAM with `fastboot boot`, return to Android with a long press | Works, on the phone |
| Drawing on the screen (the boot-loader's framebuffer) | Works, on the phone |
| Typing over USB serial (`tools/alioth-chat.py`) | Works, on the phone |
| Model inference on all 8 cores | Works, on the phone (10-minute run, 65.5 °C peak, no wrong tokens) |
| CPU and GPU together | Works, on the phone, for the 27B Loyal model only: 2.1 to 2.9 tok/s against about 1 on the CPU, with the same tokens. Needs the GPU firmware from your own phone, which is not in this repository. The smaller models are as fast or faster on the CPU |
| Pictures, sounds and spoken replies | Work, on the phone, with LFM3-Omni-2B through the web page. As files through the page, or from the browser's microphone and camera. A picture takes 11 to 14 s to the first word ([report](docs/lfm3/REPORT.md)) |
| The phone's own cameras (`bmllm.camera=on`) | Early: the front and main cameras give pictures, and the model described one from the front camera rightly. Needs files from your own phone |
| Talking to the phone (`bmllm.voice=on`) | Early: it listens, answers and drives the loudspeaker without a computer, but has not yet answered a spoken question rightly ([results](docs/phase37/HARDWARE-VALIDATION.md)) |
| Model downloads over HTTPS | Work through a computer on the cable, which passes the encrypted bytes on |
| Wi-Fi (`bmllm.wifi=on`) | Early: the phone turns its radio on without Android and joined one WPA2 network and downloaded a 92 MB model from Hugging Face. Tried with one router only. Downloads are started from the web page over the cable; over Wi-Fi the phone can offer its settings page and the API, both off until you turn them on. Needs firmware from your own phone ([state](docs/wifi/PHONE.md)) |
| API for programs written for OpenAI's | Works, on the phone, over the cable and over Wi-Fi, each with a switch and a key of its own; off until you switch it on. It is plain HTTP, so use it only in a network you trust ([how](docs/API.md)) |
| Long chats in less memory (`bmllm.ctxmem=`) | Off by default. The int8 cache halves the memory and lost no answers in our tests, but is slower. `horizon` keeps old text in pages and reads the ones that match: faster at long lengths, and with some models it recalls less ([results](docs/phase72/README.md)) |
| Web page over the USB cable (`bmllm.net=usb`) | Works, on the phone, from macOS: chat, saved chats, model choice. Protected by a six-digit code, over plain HTTP, and reachable only from the computer at the other end |
| Unplugging the cable | The console and the page come back by themselves; nothing was lost in 25 forced disconnects and 4 by hand |
| Thermal stop | Works, on the phone: a run was stopped when the temperature rose too fast |
| Failsafes (`bmllm.failsafe=reset`, `bmllm.deadline`, `bmllm.wdt=on`) | The image builder requires all three unless you override it. With them on, panic, infinite-loop and hang drills returned to Android unaided on the phone (December 2026, recorded in [`docs/deployment.md`](docs/deployment.md); raw logs were not kept) |
| Touch input | Works on the phone: typing with two thumbs, scrolling, Stop and every page, last tested on 24 December 2026. Finger to screen in 10 ms at the median and 44 ms at most, in 11 taps during a reply. On by default in the touch interface (`bmllm.mode=tui`), off in every other mode; `bmllm.touch=off` turns it off |
| Keyboard and touch input in QEMU | Works, emulated (virtio input) |

## Models

| Model | Formats |
|---|---|
| Qwen3.5 0.8B (hybrid DeltaNet + attention, thinking mode) | Q4_K_M, Q4_0, F16 |
| SmolLM2 135M (base and instruct) | Q8_0, Q4_0 |
| TinyLlama 1.1B | Q8_0, Q4_0 |
| TinyStories 15M / 260K | F32, F16, Q8_0, Q4_0 |
| Granite 3.1 1B-A400M (mixture of experts) | Q8_0, on a computer only |
| Loyal 6GB (27B ternary, `LoyalAI/loyal-6gb`) | TQ1_0 with Q3_K and Q2_K, on a computer and on the phone (8 GB model), needs about 6.5 GB of RAM |
| LFM3-Omni-2B (text, pictures, sounds, speech) | Q4_0, with its Q4_0 encoder file; on a computer and on the phone. LFM Open License 1.0, which limits commercial use by larger companies |

Models are standard GGUF files. On the fixed test prompts, the Llama-family
models produce exactly the same tokens as llama.cpp. Loyal agrees with its
patched llama.cpp on 31 of 32 test tokens; the other is a near tie
([details](docs/phase24/PARITY.md)). Large mixture-of-experts
models (for example Qwen3-30B-A3B) are not supported. Formats tested per model
and their evidence status are in
[`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md). Details:
[`docs/inference.md`](docs/inference.md) and [`models/README.md`](models/README.md).

## How fast is it?

**Alpha 2 on a POCO F3.** Android SmolLM2 135M Instruct Q4_0, four workers, 32 generated tokens. Medians of five measured runs per mode after warmup. All measured token sequences matched.

| Backend | Prompt tokens/s | Decode tokens/s |
|---|---:|---:|
| ARM64 CPU | 468.33 | 260.78 |
| Adreno GPU | 160.28 | 47.64 |
| 50% GPU share | 245.17 | 63.09 |

Use CPU first for this workload. In a separate [RAM-only Stories15M Q4_0 comparison](docs/PERFORMANCE.md#phase-58-on-alioth), four workers generated the same 64 tokens with 53% less combined KV and scratch memory using `bmllm.fit=on`. The models differ, so these results do not measure OS overhead. See [device evidence and endurance limits](docs/phase50/README.md).

### Other workloads

### On the phone, without Android

POCO F3, measured from 23 to 25 December 2026:

| Model | Runs on | Reading the prompt | Writing the reply |
|---|---|---:|---:|
| LFM3-Omni-2B Q4_0 | CPU | 43 to 46 tok/s | 13.9 to 18.8 tok/s |
| Loyal 27B (ternary) | CPU and GPU | 6.4 to 7.0 tok/s | 2.1 to 2.9 tok/s |

LFM3: four runs of 64 tokens after a 10-token prompt, so its prompt speed is a
rough number ([report](docs/lfm3/REPORT.md)); 18.8 is one run of the newest
version from a cool phone, and long prompts heat it down to 10 to 17. Loyal: thirteen runs of 64 tokens
after a 261-token prompt; the best are from a cool phone, and a long chat on a
warm one fell to about 1.6 tok/s ([report](docs/phase27/SESSION-15.md)).

### Under Android, against llama.cpp

POCO F3, Android, CPU only, 4 threads, 512-token prompt, 32 tokens written,
16-bit K/V cache in both programs. llama.cpp is commit `5f5aa6d`, built for the
same phone. Medians of five rounds, 25 December 2026
([record](benchmarks/results/phase28-android/2026-12-25-normal-clocks-final/README.md)):

| Model | | baremetal.llm | llama.cpp |
|---|---|---:|---:|
| Qwen3.5 0.8B Q4_K_M | reading the prompt | **195.3 tok/s** | 156.5 tok/s |
| | writing the reply | **40.4 tok/s** | 33.3 tok/s |
| Qwen3.5 0.8B Q4_0 | reading the prompt | **216.3 tok/s** | 208.8 tok/s |
| | writing the reply | **47.7 tok/s** | 39.1 tok/s |
| SmolLM2 135M Instruct Q8_0 | reading the prompt | 829.9 tok/s | **870.3 tok/s** |
| | writing the reply | **128.4 tok/s** | 94.0 tok/s |

Over 30 minutes with the same work per minute, Qwen3.5 Q4_K_M averaged 171.8
tok/s reading and 37.7 writing, against 129.6 and 30.3
([record](benchmarks/results/phase28-android/2026-12-25-sustained-qwen-q4km/README.md)).

**At equal CPU clocks** (both held at 614/1056/1190 MHz, Qwen3.5 0.8B Q4_K_M,
five rounds, 24 December 2026,
[record](benchmarks/results/phase28-android/2026-12-24-qwen-q4km-f16-low/README.md)):

| Prompt | Reading: ours | llama.cpp | Writing: ours | llama.cpp |
|---:|---:|---:|---:|---:|
| 32 tokens | **92.6 tok/s** | 71.6 tok/s | **29.7 tok/s** | 23.6 tok/s |
| 512 tokens | **93.6 tok/s** | 76.8 tok/s | **28.7 tok/s** | 21.3 tok/s |
| 2,048 tokens | **83.8 tok/s** | 72.0 tok/s | **24.5 tok/s** | 17.8 tok/s |

Before this work, on 22 December, llama.cpp was faster in this test
([details](benchmarks/results/alioth-baremetal/phase25-hardware/2026-12-22-fair-short/README.md)).

This is one phone and three models, not a general speed claim. SmolLM2 read
long prompts 5 to 10 % more slowly than llama.cpp in these tests; since a
[later change](docs/phase30/ATTENTION.md) it is level with it at
512 and 2,048 tokens. All results, other prompt lengths and missed targets:
[phase 28](docs/phase28/PERFORMANCE-RESULTS.md).

On bare metal the CPU clocks are held at fixed, conservative steps with
temperature limits, so those runs are not directly comparable. A 10-minute
bare-metal run of Qwen3.5 averaged 26.5 tok/s, peaked at 65.5 °C and produced
no wrong tokens.

The prompt-reading rows come from
[`2026-12-20-prefill-chunk`](benchmarks/results/phase22-device/2026-12-20-prefill-chunk/)
and the reply-writing row from
[`2026-12-20-qwen-decode`](benchmarks/results/phase22-device/2026-12-20-qwen-decode/),
two separate campaigns on the same phone. The JSON records there are
labelled `host-development` because of a since-fixed labelling bug; see the
[errata](benchmarks/results/phase22-device/EVIDENCE-ERRATA.md). The method is
in [`docs/benchmarking-methodology.md`](docs/benchmarking-methodology.md). To
measure your own computer, run `target/release/bmllm bench --model <file.gguf>`
(see the quick start below); numbers from a computer or from QEMU say nothing
about the phone.

## Quick start (your computer)

The full walkthrough is in [`docs/QUICKSTART.md`](docs/QUICKSTART.md). You need
[Rust](https://rustup.rs) (stable; `rust-toolchain.toml` adds the
ARM64 targets). The model script also needs `git`, `curl`, Python 3 and CMake:
it downloads pinned models, checks their SHA-256, and builds the pinned
llama.cpp tools to convert and quantize them.

```sh
tools/models/fetch.sh                      # download and prepare the models (git-ignored)
cargo build --release -p platform-hosted

target/release/bmllm run --model models/stories15M-q4_0.gguf \
    --prompt "Once upon a time" -n 64
target/release/bmllm run --model models/qwen3.5-0.8b-q4_k_m.gguf \
    --prompt "What is the capital of France?" -n 64
```

Run `target/release/bmllm` with no arguments to list every command (`info`,
`tokenize`, `run`, `bench`, `models`, and more).

### The bare-metal kernel, emulated

With `qemu-system-aarch64` installed:

```sh
tools/qemu-infer.sh     # boot the kernel in QEMU and run a model inside it
```

## Android app

You need the Android SDK and NDK `28.2.13676358`, JDK 17, and `cargo-ndk`.

```sh
apps/android/build-release.sh --dev  # builds the Rust library and a local developer-signed APK
adb install -r "apps/android/app/build/outputs/apk/release/baremetal.llm-$(cat VERSION)-android-arm64-dev-signed.apk"
```

Import a GGUF model from the app's model menu. See
[`docs/android.md`](docs/android.md).

## Bare metal on the POCO F3

> [!WARNING]
> This needs a phone with an unlocked bootloader and the risks that come with
> it. Read [`docs/deployment.md`](docs/deployment.md) in full first. Only ever
> use `fastboot boot`, which loads the image into RAM. **Never `fastboot
> flash`**: nothing here needs to write to the phone. If a boot hangs, hold the
> power button to restart into Android.

In short: you extract your own phone's device tree, build a boot image with
`tools/alioth-bootimg.sh`, and boot it into RAM. The kernel never writes to the
phone's storage, and its thermal limits stop a run if the temperature climbs too high or too fast.

## Checking your changes

```sh
tools/verify-public.sh     # public gate for pull requests (no private dependencies)
tools/verify.sh            # format, lint, tests, kernel build, QEMU boots, Android library
tools/verify.sh --strict   # every stage, as used for releases
tools/release-gate.sh      # the full release check (clean work tree required)
```

## Known limitations

- The Android endurance trial stopped after 330 seconds at its 40 °C battery cutoff. One-hour endurance and energy per token remain unverified.
- Two-phone validation remains open. [Save and restore both KV partitions](docs/DISTRIBUTED.md#checkpoint-and-resume) on one trusted host. [Troubleshooting](docs/TROUBLESHOOTING.md) covers worker errors.

- Bare metal supports one phone, the POCO F3 (`alioth`). Other phones are untested and unsupported.
- Touch is on by default only in the touch interface (`bmllm.mode=tui`).
- The GPU helps only the 27B ternary model, and an image with it holds your
  phone's own firmware, so such images must not be shared. There is no NPU
  acceleration. The optional accelerator integrations are experiments and are
  not part of the default build.
- The phone slows itself down when warm and may pause between long replies.
- LFM3's picture encoder misses the accuracy limit we set beforehand with its
  Q4_0 file (4.3 % against 3.6 %); its test answers match the reference.
- Large mixture-of-experts models (for example Qwen3-30B-A3B) are not supported.
- Performance results come from one phone and a few workloads; they are not a
  general comparison with llama.cpp.
- This is an alpha for developers, not a product. Expect breaking changes.

## Repository layout

| Path | Contents |
|---|---|
| `crates/` | The shared engine: inference core, GGUF parsing, tokenizer, benchmark runner, file systems, chat interface |
| `backends/` | Scalar and AArch64 NEON/dot-product compute kernels |
| `kernel/` | The freestanding bare-metal kernel |
| `platform/` | Platform layers: command line (`hosted`), Android JNI, QEMU, the POCO F3 |
| `apps/android/` | The Android app |
| `drivers/` | Bare-metal device drivers |
| `integrations/` | Optional accelerator experiments ([OpenUnifiedNPU](docs/ounpu-audit.md)), kept out of the main build |
| `tools/` | Model fetching, QEMU, benchmark and release scripts |
| `benchmarks/` | Benchmark records with full provenance |
| `docs/` | Architecture, hardware notes, reports for each development phase |

## Learn more

- [Documentation index](docs/README.md) · [FAQ](docs/FAQ.md) · [Roadmap through Phase 60](docs/ROADMAP.md)
- [Paced Android inference, Adreno, Hexagon and app generation](docs/phase54/README.md)
- [Phase 60 release decision](docs/ROADMAP.md#phase-60-release-decision) · Alpha 2 remains a developer preview.
- [Phase 59 candidate audit and endurance results](docs/phase59/README.md)
- [Alpha 2 device results and limitations](docs/phase50/README.md)

- [Board inventory and Joyeuse device-tree inspection](docs/phase40/README.md)
- [Distribute inference requests across API workers](docs/phase41/README.md)
- [Schedule requests by worker speed and heat](docs/phase42/README.md)
- [Split a dense Llama model between hosted workers](docs/phase43/README.md)
- [Reuse a distributed KV prefix](docs/phase44/README.md)

- [Quick start](docs/QUICKSTART.md): hosted CLI, QEMU and developer-signed Android APK
- [Architecture](docs/ARCHITECTURE.md): crates, platforms, optional integrations and data flow
- [Compatibility](docs/COMPATIBILITY.md): hardware, host OS, toolchain, Android levels, models and quantisations
- [Troubleshooting](docs/TROUBLESHOOTING.md): common build, model, thermal and deployment errors
- [Recovery](docs/RECOVERY.md): getting back to Android after a bare-metal boot
- [Security policy](SECURITY.md) and [contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [Kernel](docs/kernel.md) and [hardware capability matrix](docs/hardware/alioth-capability-matrix.md)
- [Inference engine](docs/inference.md) and [compute kernels](docs/kernels.md)
- [Thermal safety](docs/thermal.md)
- [Project status](docs/STATUS.md)
- [`unsafe` inventory](docs/unsafe-inventory.md). Security and unsafe-code reviews
  were internal and AI-assisted, not an external audit; the reports are not published.

## Star history

<a href="https://star-history.com/#quanliew28/baremetal.llm&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=quanliew28/baremetal.llm&type=Date&theme=dark">
    <img src="https://api.star-history.com/svg?repos=quanliew28/baremetal.llm&type=Date" alt="Star history chart for baremetal.llm">
  </picture>
</a>

## License

Apache-2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Third-party
material (fonts, pinned tools) is listed with its licences in
[`docs/provenance.md`](docs/provenance.md). Model weights are not
distributed with this repository.

This project is not affiliated with Xiaomi, Qualcomm or the llama.cpp project.
