# baremetal.llm 0.1.0-alpha.2 — release notes (DRAFT, not published)

> Draft for the owner. The source is public. This draft describes prospective release artifacts. See the
> [release decision](ROADMAP.md#phase-60-release-decision) and [changelog](../CHANGELOG.md).

**baremetal.llm** is an LLM inference engine in Rust that runs on a phone's
CPU with no operating system underneath, and also as an Android app and a
command-line tool. This is an early developer preview.

## Planned artifacts

| Artifact | What it is | Who it is for |
|---|---|---|
| `baremetal.llm-0.1.0-alpha.2-source.tar.gz` | Source code (public snapshot with [export policy](../tools/release/public-manifest.toml)) | Everyone |
| `bmllm` hosted CLI archive (built for the staging machine; the release workflow targets Linux x86-64) | Run and benchmark GGUF models on a computer | Developers |
| QEMU kernel archive | The bare-metal kernel for the emulated ARM64 `virt` machine | Developers without the phone |
| Android APK | The app, signed with the project's release key **only if the owner has configured it**; otherwise a developer-signed build that must not be distributed as a consumer download | Android developers |
| `SHA256SUMS`, `BUILD-PROVENANCE.json`, SBOMs, `THIRD-PARTY-NOTICES.txt` | Checksums, build inputs, dependency inventory and licence texts | Everyone |

**Not included:** model weights (download them with `tools/models/fetch.sh`),
and any phone boot image. Bare-metal images for the POCO F3 must be built
locally from your own phone's device tree; they are not offered as a download.

## Highlights

- The [candidate audit](phase59/README.md) recorded 6,204 matching 64-token iterations in ten minutes on a POCO F3. The flight recorder now skips busy slots under contention to prevent mixed events.
- Fixed CPU workloads can use [smaller memory allocations](PERFORMANCE.md#phase-58-on-alioth). The [split inference trial](DISTRIBUTED.md) demonstrated local takeover and remote rejoin after a worker stopped. Physical cable removal remains untested.

- [Alpha 2 measurements](phase50/README.md) cover Android Adreno, RAM-only inference and a split model across a Mac and a POCO.
- [Joyeuse validation](PORTING.md) runs on the host. The sole bare-metal phone target remains Alioth.
- [Adaptive request scheduling](phase42/README.md) and bounded replay support experimental distributed workloads.

- Same inference core on four targets: bare-metal POCO F3, Android, hosted
  CLI, QEMU.
- Quantized NEON and dot-product kernels (Q8_0, Q4_0, K-quants) tested
  bit-identical to the scalar reference; F32/F16 and other floating-point
  kernels match it within documented tolerances.
- Qwen3.5 0.8B, SmolLM2 135M, TinyLlama 1.1B and TinyStories models in GGUF.
- On the POCO F3 under Android, writing a Qwen3.5 0.8B reply was measured at
  35.7 tok/s versus llama.cpp's 33.5 tok/s; reading prompts was slower than
  llama.cpp (85% to 93%). One phone, specific workloads; not a general
  comparison.

## Known limitations

- One phone only (Xiaomi POCO F3, `alioth`); other phones are untested.
- Bare-metal touch is on by default only in the touch interface
  (`bmllm.mode=tui`); the other modes take input over USB serial.
- Bare-metal GPU acceleration is workload-specific and requires device firmware. No production NPU acceleration is claimed.
- Large mixture-of-experts models are not supported.
- Bare-metal failsafes (reset on fault, run deadline, hardware watchdog) are
  boot arguments. The image builder refuses to build without them unless told
  otherwise; the kernel itself does not turn them on.
- Not production software; interfaces will change.

## Safety

Bare-metal use needs an unlocked bootloader and is at your own risk. Only
`fastboot boot` (RAM) is ever used; nothing writes to the phone's storage.
Read `docs/deployment.md` and `docs/RECOVERY.md` first.

## Verification

Each artifact is listed in `SHA256SUMS`. `BUILD-PROVENANCE.json` records the
source commit, toolchain versions and build commands. Security issues: see
`SECURITY.md`.
