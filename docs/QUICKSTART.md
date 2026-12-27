# Quick start

[Documentation index](README.md) · [Common questions](FAQ.md) · [Try two local inference stages](DISTRIBUTED.md)

This guide gets you from a fresh checkout to a generated reply on your
computer, the same engine in QEMU, and a developer-signed Android APK. The
bare-metal phone path is separate and carries warnings; read
[Bare metal on the POCO F3](#bare-metal-on-the-poco-f3) below first.

Everything here runs on the host. No step talks to a phone unless you choose
to install or boot on one yourself.

## 1. Hosted CLI in five minutes

Prerequisites: [Rust](https://rustup.rs) (the `stable` toolchain and targets
come from [`rust-toolchain.toml`](../rust-toolchain.toml)), plus `git`, `curl`,
Python 3 and CMake for the model script.

```sh
# Download pinned models, verify their SHA-256, and build the pinned
# llama.cpp conversion/quantization tools. Models go to models/ (git-ignored).
tools/models/fetch.sh

# Build the command-line tool.
cargo build --release -p platform-hosted

# Generate 64 tokens with TinyStories 15M.
target/release/bmllm run --model models/stories15M-q4_0.gguf \
    --prompt "Once upon a time" -n 64

# Or try Qwen3.5 0.8B (Q4_K_M).
target/release/bmllm run --model models/qwen3.5-0.8b-q4_k_m.gguf \
    --prompt "What is the capital of France?" -n 64
```

`tools/models/fetch.sh` publishes TinyStories (`F32`, `F16`, `Q8_0`, `Q4_0`),
TinyLlama 1.1B and SmolLM2 135M (`Q8_0`, `Q4_0`; add `--with-f16` for large
`F16` files), and Qwen3.5 0.8B (`Q4_0`, `Q4_K_M`). Weight files are never
committed; see [`models/README.md`](../models/README.md) for the pinned
revisions and hashes. Run `target/release/bmllm` with no arguments to list
every command (`info`, `tokenize`, `run`, `models`, `data`, and more).

Real output excerpt from running the TinyStories command above on an
Apple-silicon Mac (hosted CPU backend, 2026-12-20). The timings only show the
output format: they are from one unrecorded run, are not a benchmark result,
and will differ on your machine (benchmark records live in `benchmarks/`):

```text
repack: q4_0x4 43 tensors, 8543232 bytes, 2 ms; q8_0x4 1 tensors, 9792000 bytes, 2 ms
, there was a little girl named Lily. She loved to play outside and explore the world around her. One day, she went on a walk in the forest and saw a big, scary bear. She was scared and didn't know what to do.
backend: aarch64-neon-dotprod-fp16
decode: 2217.25 tok/s (63 tokens in 28.414 ms)
memory: kv_cache=1769472 B scratch=1184176 B session_total=2953648 B weights=18350208 B
generated_tokens: 64
```

Timings are a single run on this host and are not a benchmark result. The
model outputs depend on the sampling flags; the default is greedy decoding.

## 2. Bare-metal kernel in QEMU

Prerequisite: `qemu-system-aarch64` on `PATH` (and the model from step 1; the
script runs `tools/models/fetch.sh` itself if `models/stories15M-q4_0.gguf`
is missing).

```sh
tools/qemu-infer.sh
```

The script builds the kernel with the embedded stories15M Q4_0 model, boots it
under QEMU `virt` with 4 cores and 1 core, and requires both runs to emit the
same 64 token IDs as `tests/vectors/stories15M-q4_0.json` (the llama.cpp
reference vectors).

Real output excerpt:

```text
[smp4] BMLLM: MODEL name=embedded-model.gguf weights=18350208 kv_cache=1769472 scratch=505008 peak_alloc=3570012 live_alloc=3568187 workers=4 backend=aarch64-neon-dotprod-fp16
[smp4] BMLLM: TIMINGS label="Emulated (QEMU TCG) — not a hardware measurement" prefill_tok_s=212.99 decode_tok_s=128.17 ttft_ms=23.857 prefill_ns=23475008 decode_ns=491545024 decode_steps=63 generated=64 tokens=64
[smp4] BMLLM: INFER PASS
[smp1] BMLLM: MODEL name=embedded-model.gguf weights=18350208 kv_cache=1769472 scratch=505008 peak_alloc=3570012 live_alloc=3568187 workers=1 backend=aarch64-neon-dotprod-fp16
[smp1] BMLLM: INFER PASS
qemu-infer: PASS (smp4 == smp1 == llama.cpp reference vectors, 64 tokens)
```

QEMU is emulation (`EMULATED`), not a phone measurement; the numbers vary with
host load. Other scripts under `tools/` run the kernel TUI, benchmark mode and
disk tests; see [`docs/kernel.md`](kernel.md) and
[`docs/phase17/filesystem.md`](phase17/filesystem.md).

## 3. Android APK (developer-signed)

Prerequisites: JDK 17, an Android SDK with `compileSdk` 36 (the app sets
`minSdk` 26, `targetSdk` 36), Android NDK `28.2.13676358`, the
`aarch64-linux-android` Rust target (installed by `rust-toolchain.toml`), and
`cargo-ndk` on `PATH`.

```sh
apps/android/build-release.sh --dev
```

The script builds `platform/android` with `cargo ndk -t arm64-v8a build
--release`, checks the JNI symbols, copies `libbmllm_android.so` into the app,
runs Gradle, writes the APK checksum, and verifies the signature with
`apksigner`. On first use `--dev` generates a local developer key under
`~/.bmllm-android/` and a git-ignored `apps/android/keystore.properties`; this
key is for local development only. The output is:

```text
apps/android/app/build/outputs/apk/release/baremetal.llm-<VERSION>-android-arm64-dev-signed.apk
```

To install it on an Android device with USB debugging enabled:

```sh
adb install -r "apps/android/app/build/outputs/apk/release/baremetal.llm-$(cat VERSION)-android-arm64-dev-signed.apk"
```

Import a GGUF model from the app's model menu. If an older build signed with a
different key is installed, uninstall it first; uninstalling erases the app's
imported models and results (see
[`docs/phase23/android-release.md`](phase23/android-release.md)). The
build step was last checked on 2026-12-22 from the exported public snapshot
with empty Cargo and Gradle caches (macOS arm64); the install step was not
run in that check.

See [`docs/android.md`](android.md) for build details, the emulator workflow
and benchmark driver, and [`docs/phase23/android-release.md`](phase23/android-release.md)
for signing, versioning and release provenance.

## Bare metal on the POCO F3

> [!WARNING]
> Bare-metal deployment supports only the Xiaomi POCO F3 (`alioth`, also sold
> as Redmi K40 CN and Mi 11X India with the same board). It needs an unlocked
> bootloader and carries the risks that come with it. Read
> [`docs/deployment.md`](deployment.md) in full first, and
> [`docs/RECOVERY.md`](RECOVERY.md) for getting back to Android.
>
> Only ever use RAM-only `fastboot boot` with an explicit `--serial` or
> `ANDROID_SERIAL`. **Never run `fastboot flash`, `fastboot erase`,
> `fastboot --set-active` or any other command that writes the phone.** The
> kernel never writes to the phone's storage. If a boot hangs or the screen
> is unrecognisable, hold Power for 10–15 seconds to return to Android.

In short: extract your own phone's device tree, build an image with
`tools/alioth-bootimg.sh --dtb <your-alioth.dtb>`, and boot it into RAM
yourself. The thermal guard stops a run if the phone gets too hot or heats
too fast; keep those limits unchanged. See
[`docs/deployment.md`](deployment.md) and the
[hardware capability matrix](hardware/alioth-capability-matrix.md).

## Where to go next

- [Compatibility](COMPATIBILITY.md): supported host, toolchain, Android levels,
  models and quantisations, with their evidence status.
- [Architecture](ARCHITECTURE.md): crates, platforms and data flow.
- [Contributing](../CONTRIBUTING.md): development setup and
  `tools/verify-public.sh` before a pull request.
- [Project status](STATUS.md): what is verified and what is still open.
