# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
for its pre-release version tags. Evidence status words follow
[`docs/STATUS.md`](docs/STATUS.md): PHYSICAL VERIFIED, EMULATED, HOST TESTED,
BLOCKED and NOT TESTED. This snapshot summarises what exists now, not every
development phase.

## [0.1.0-alpha.2] - unreleased

[Phase 60](docs/ROADMAP.md#phase-60-release-decision) keeps this version as a developer preview. Bare-metal phone support is limited to RAM boot on POCO F3. Stable publication is on hold.

### Added

- [Phases 61–76](docs/CONTEXT-MEMORY.md) add context memory, off by default: a chat can use an int8 or experimental int4
  cache, a sliding window, or pages of old text that are read when they match, inside a memory budget. The mode can be
  changed in a running chat, and sessions can be saved with consent, not encrypted. `quantized`, `horizon` and `sliding`
  are PHYSICAL VERIFIED on POCO F3; `hybrid`, which adds factual memory in the Android app and is the same as `horizon` elsewhere, is HOST TESTED and was not measured with a model.
  No mode makes a model understand more than it was trained for ([report](docs/phase72/README.md)).

- iPad mini 4 (Apple A8): the app on its own screen with touch, both cores, battery and temperature control, started from
  memory only ([guide](docs/IPAD-MINI4.md)). Qwen3.5 0.8B answers with about 15 tokens per second. PHYSICAL VERIFIED on one
  iPad. Its GPU runs with a driver of our own and gives correct products, but no more speed; it is off by default.
  It charges at 500 mA from a computer (`bmllm.charge=off` turns that off).

- Several devices, one AI ([how to](tools/devices/README.md)): an iPad mini 4, an Android phone and a Mac share questions,
  or each holds some layers of one model, which can be larger than the memory of one. All pairs give the same bits as the
  whole model, and the others go on when a device is lost. The phone takes part under Android or, started from memory,
  without it (`bmllm.mode=work`). PHYSICAL VERIFIED on one iPad and one POCO F3.

- The OpenAI-compatible API has a switch on the CONFIG screen and the web page, a key that can outlive a restart by its
  fingerprint, and a switch and key of its own for Wi-Fi ([how to](docs/API.md)). It takes more of the standard's settings
  and calls from web pages. PHYSICAL VERIFIED on POCO F3 over USB, tool calls included, and over Wi-Fi.

- The idle phone rests by default and is about 10 °C cooler (`bmllm.idle=off` turns that off).

- The phone's settings on its web page, over USB and, if turned on at the phone, over Wi-Fi with the settings alone
  ([use](docs/phase74/README.md#settings-on-the-web-page)). PHYSICAL VERIFIED on POCO F3.

- [Phase 58](docs/PERFORMANCE.md#phase-58-on-alioth) adds opt-in memory sizing for fixed CPU inference and soak workloads, plus a reference check for the fitted session.

- [Phases 55–57](docs/DISTRIBUTED.md) add paired KV checkpoints, local takeover and remote rejoin for a split dense Llama model. The Mac and POCO F3 passed parity over USB and wireless ADB.

- [Phases 51–54](docs/phase54/README.md) add a paced Android benchmark, optional Adreno Q4 texel loads, a Hexagon verification tool and checked numeric controls for Tap applications.

- Alioth Android shard transport, bounded worker retries and thermal scheduling profiles. See [device evidence](docs/phase50/README.md).

### Fixed

- Downloads over Wi-Fi are about 16 times as fast, 9 instead of 0.55 MB/s on one POCO F3 and one network
  ([details](docs/wifi/PHONE.md#faster-downloads-2026-12-30)).
- Wi-Fi on the phone: answers no longer come a second late, because the chip is told again of frames it missed. The access
  point's DTIM is kept to, and a frame the radio has no room for is no longer lost. Broadcasts
  still do not arrive ([details](docs/wifi/PHONE.md#broadcasts-are-lost)).

- [Phase 59](docs/phase59/README.md) rejects failed scanner invocations, malformed reports and empty verification filters. Concurrent flight recorder writers can no longer mix two events in one slot. Public CI checks optional app features together. Use `tools/verify-public.sh --candidate` for the extended local audit.

- Power profiles ask for as many workers as the engine has: on the phone, two of
  the five were refused and "battery saver" changed nothing.
- Builds with Rust 1.100 (the `platform-hosted` crate did not), and is free of
  its Clippy warnings; 1.94 still works.
- `tools/models/fetch.sh` works on Linux: the converter's `exp` differs in the
  last bit by processor, so Qwen3.5's F16 file never had the pinned SHA-256.
  Its Q4_K_M file is pinned separately for macOS and for Linux.

### Changed

- Chips without the dot product instructions run Q4_0 and Q8_0 models about twice as fast, with the same tokens. On an
  iPad mini 4 (Apple A8, Linux from RAM) Qwen3.5 0.8B Q4_0 writes 16.6 instead of 6.4 tok/s
  ([details](docs/kernels.md#chips-without-dot-product)).
- Reading a long prompt with a 16-bit K/V cache is 14 % faster at 2,048 tokens
  on the POCO F3 under Android, level with llama.cpp there. Its last bits differ
  from before; `BMLLM_ATTN=shared` brings the earlier kernel back. See
  `docs/phase30/ATTENTION.md`.
- Without Android the K/V cache is 16 bits wide instead of 32: half the memory,
  about 9 % faster reading and 32 % faster writing for SmolLM2. A reply can be
  worded differently; `bmllm.kv=f32` brings the old cache back.
- With the GPU, a prompt is read 64 tokens at a time instead of 16: about 6 %
  faster for the 27B model, with the same tokens.

### Added

- Wi-Fi without Android (`bmllm.wifi=on`, off by default): the phone starts its
  QCA6390 chip with the user's own firmware, joins a WPA2 network and downloads
  models over it (PHYSICAL VERIFIED with one router). WPA3 is HOST TESTED only. No server of ours answers over Wi-Fi.
- Models can be downloaded on the phone over HTTPS, resumed and checked, through a
  computer on the cable (`bmllm.net_role=helper`). They are kept in memory only.
- An API that programs written for OpenAI's can use, off until a key is made.
- The phone's own microphone, loudspeaker and cameras without Android
  (`bmllm.voice=on`, `bmllm.camera=on`): off by default, a press each time, a mark
  on the screen. They need files from your own phone, so such an image must not be
  shared. A spoken question has not been answered rightly yet.
- The web page records questions, speaks replies while they are written and takes
  pictures with the browser's camera, on `localhost`.
- The last two chats that were left go on without the model reading them again.
- With the GPU switched on, the interface keeps a model on the CPU when the GPU
  would slow it down. `bmllm.gpu_auto=off` turns this off.
- `bmllm.kv=` and `bmllm.attn=` choose the K/V cache and its kernel
  without Android.
- Files over the USB cable without Android: a drive on the computer and WebDAV,
  held in memory and gone at a restart. Models put there can be loaded.
- A frozen main loop restarts the phone, a flight recorder keeps the last events,
  and `/api/health` reports heat, speed and memory.
- Optional rest while idle (`bmllm.idle=on`), a screen that dims and goes black,
  power profiles, and read-only battery readings (`bmllm.battery=on`).
- Chats can be renamed and exported on the web page. Under QEMU chats, settings
  and the chosen model survive a restart, on FAT32 or exFAT. On the phone nothing
  is written to its storage.
- Loyal 6GB (27B ternary Qwen3.8 derivative) from its original GGUF: TQ1_0,
  Q2_K and Q3_K weights with NEON / dot-product kernels, `prism.hadamard`
  activation rotation, split Qwen projections, and `--ram-budget-mib`
  admission. On the phone too, on the CPU and with the GPU.
- LFM3-Omni-2B: text, pictures, sounds and spoken replies, on a computer and on
  the phone; see `docs/lfm3/REPORT.md`.
- Adreno 650 compute without Android (`drivers/adreno`) and through KGSL on
  Android, sharing the ternary matrices with the CPU: 2.1 to 2.9 tok/s for the
  27B model on the phone against about 1 on the CPU, with the same tokens.
- A web page served by the phone over the USB cable (`bmllm.net=usb`).
- Saved chats, a clearer chat screen, and touch as the default input of the
  touch interface.
- The USB console and the page resume after the cable was out.
- Shared Rust inference engine: `no_std` core crates with a portable scalar
  backend and an AArch64 NEON / dot-product / FP16 backend; quantized
  kernels are tested bit-identical to the scalar reference, and F32/F16 and
  other floating-point kernels match it within documented tolerances.
- GGUF model parsing, SentencePiece and GPT-2 byte-level BPE tokenizers,
  Llama-family decoders (including Qwen3.5 hybrid DeltaNet + attention,
  thinking mode and Granite MoE), sampling, KV-cache options, recurrent-state
  checkpoints, paged weights and MTP (hosted, default-off).
- Four platforms over the same core: hosted command-line tool `bmllm`
  (`info`, `tokenize`, `run`, `bench`, `models`, `data`), the Android
  Jetpack Compose app through JNI, the freestanding bare-metal kernel for
  the Xiaomi POCO F3 (`alioth`), and the QEMU `virt` machine.
- Bare-metal kernel with EL2-to-EL1 entry, MMU, heap, GICv3, timer, PL011
  console, PSCI SMP worker pool, framebuffer TUI, USB CDC-ACM serial console,
  FAT32/virtio-blk model loading under QEMU, read-only TSENS thermal and EPSS
  frequency controls, and fail-closed thermal guard wiring.
- TUI chat, benchmark and system screens on bare metal and Android; benchmark
  records with schema-v2 provenance and `benchcmp` comparison tooling.
- Model fetch and verification scripts with pinned revisions and SHA-256
  checks (`tools/models/`); models are downloaded, not distributed.
- Android release engineering: separated dev and production signing, local
  dev key under `~/.bmllm-android/`, dev-signed APK naming, checksums and
  certificate-digest verification; Gradle `minSdk` 26, `targetSdk` 36,
  `compileSdk` 36.
- Deployment safety guards for the alioth path: explicit serial selection
  (`--serial` or `ANDROID_SERIAL`), Android/fastboot identity checks, boot
  image magic checks, image manifests with SHA-256 and platform, embedded
  variant marker, and destructive-command guards.
- Privacy and repository security tooling: `tools/security/scan-repo.sh`
  with project rules and allowlist, `tools/security/sanitize-evidence.py`
  (stable serial aliases and path placeholders, idempotent, JSON-preserving)
  with tests.
- Optional OpenUnifiedNPU (OUNPU) integration workspaces kept out of the
  default build: OUNPU CPU backend and a Vulkan test program on Android
  (PHYSICAL VERIFIED as a test program, slower than the native CPU engine,
  not in the APK); Hexagon HVX transport code is HOST TESTED with mocks only.
- Documentation for architecture, kernel, inference, kernels, thermal safety,
  Android, deployment, recovery, hardware capability matrices, provenance
  and per-phase reports.

### Changed

- Phase 22 CPU work: prefill improved 1.30x to 1.39x (bare metal) and 1.30x
  to 1.36x (Android) over Phase 21 at 512 tokens with the same tokens
  (PHYSICAL VERIFIED); a 30-minute run passed. llama.cpp still has faster
  prefill on the phone. After a later K-quant change, Qwen3.5 replies were
  measured at 35.7 tok/s against llama.cpp's 33.5.
- Benchmark methodology now labels evidence classes and keeps raw records
  with provenance; cross-session numbers are not compared directly.

### Security

- Repository privacy audit (Phase 23A): tracked evidence sanitized, scan
  rules for serials, personal paths, e-mail addresses, private keys and
  keystore literals; publication strategy documented with no history rewrite.
- Untrusted-input hardening for GGUF parsing, tokenizers, file systems and
  JNI inputs; `unsafe` inventory and independent audits (reports not published).
- No security certification is claimed.
- Release-candidate review (Phase 23.1): fixed an out-of-bounds NEON
  `matmul` access reachable through wrapped length arithmetic, enforced the
  Android session thread-safety invariants at compile time, replaced raw JNI
  handles with generation-checked tables, bounded model layer counts found by
  fuzzing, redacted phone identifiers from a boot photo and a serial log,
  added device-identity and image checks to `tools/alioth-dump.py`, gated
  release signing secrets behind a GitHub environment, and added full
  third-party licence texts to the shipped notices. 

### Known limitations

- Bare-metal touch is on by default only in the touch interface
  (`bmllm.mode=tui`).
- Only one phone model is supported: the Xiaomi POCO F3 (`alioth`, SM8250 /
  Snapdragon 870). Everything else is NOT TESTED; do not deploy to other
  phones.
- The GPU speeds up only the ternary Loyal model and needs firmware from the
  user's own phone, which is not distributed. No NPU acceleration: Hexagon
  HMX/HTA are not supported and HVX was never started. A GPU fault, a hang and
  the 65 C stop are HOST TESTED only. Energy is NOT TESTED.
- Loyal on the phone misses its targets of 3 tok/s writing and 8 tok/s reading
  (2.08 to 2.90 and 6.44 to 6.99), and long use needs pauses for heat.
- LFM3's Q4_0 picture encoder misses the accuracy limit set beforehand, and a
  picture takes 11 to 14 s to the first word. Wi-Fi was
  tried with one router only.
- Paged inference is hosted-only; paged Q4_K_M in the kernel is NOT
  SUPPORTED. Persistent storage write paths and physical UFS access are
  BLOCKED; `userdata` and Android partitions are never touched.
- Hosted GitHub Actions CI does not currently run (account billing problem);
  local verification and release-gate runs are used instead. This is not a
  test result.
- OpenUnifiedNPU workspaces require the private `OpenUnifiedNPU` repository
  and are not part of the public build; the full internal release gate
  (`tools/release-gate.sh`) expects them.
- Android APKs built with `--dev` are developer-signed and not suitable for
  public distribution; the Hexagon device stages need separate owner
  approval.
- Model weights are not included. Large mixture-of-experts models (for
  example Qwen3-30B-A3B) are not supported.
- The project has no security certification. Security and conduct reports go
  through GitHub private vulnerability reporting (`SECURITY.md`).
