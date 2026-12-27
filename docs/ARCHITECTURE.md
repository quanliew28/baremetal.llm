# baremetal.llm — Architecture and Contracts

[Runtime overview](../README.md#the-short-version) · [Distributed data flow](DISTRIBUTED.md) · [Hardware contracts](PORTING.md)

The host coordinator owns scheduling and retry decisions. Each resident Llama stage advances its own session once per token. The first returns a residual row, the last returns logits. The API pool instead runs a complete model per worker. Neither mode shares a writable cache between workers.

Status: the interfaces below have been stable since 2026-12-15. Changes to a
listed signature are proposed in an issue or pull request and reviewed by the
maintainers.

## Overview

baremetal.llm is one shared `no_std` Rust inference engine used by four
platforms: the hosted command-line tool `bmllm`, the Android app through a
JNI library, the freestanding bare-metal kernel for the Xiaomi POCO F3
(`alioth`), and the QEMU `virt` machine. The root workspace members below are
the shared engine and host tools; the platforms and the optional OpenUnifiedNPU
integrators live outside the root workspace (root `Cargo.toml` `exclude`).

### Diagram

```mermaid
flowchart TB
  subgraph Entry["Entry points"]
    App["apps/android (Kotlin / Compose)"]
    Hosted["platform/hosted (bmllm CLI)"]
    Kernel["kernel (no_std aarch64-unknown-none)"]
  end

  subgraph Platforms["Platform layers"]
    AndroidJni["platform/android (JNI cdylib, std)"]
    QemuVirt["platform/qemu-virt"]
    Alioth["platform/alioth"]
    Drivers["drivers/framebuffer · drivers/input · drivers/sm8250"]
  end

  subgraph Core["Shared engine (root workspace)"]
    Tui["crates/tui"]
    Bench["crates/benchmark"]
    Infer["crates/inference-core"]
    ModelFormat["crates/model-format"]
    Tokenizer["crates/tokenizer"]
    Exec["crates/exec-graph"]
    Paged["crates/paged-weights"]
    Telemetry["crates/telemetry"]
    BackendApi["crates/backend-api"]
    Compute["crates/compute"]
    PlatformApi["crates/platform-api"]
    Scalar["backends/scalar"]
    Aarch64["backends/aarch64"]
    MockAccel["backends/mock-accel"]
  end

  subgraph Storage["Storage and model loading"]
    StorageApi["crates/storage-api"]
    BlockDevice["crates/block-device"]
    ModelStore["crates/model-store"]
    Gpt["crates/gpt"]
    Fat32["crates/fs-fat32"]
    Exfat["crates/fs-exfat"]
    FsMount["crates/fs-mount"]
    Persist["crates/persist"]
  end

  subgraph Services["Device and service crates"]
    UsbAcm["crates/usb-acm"]
    TouchTransform["crates/touch-transform"]
    QcomIpc["crates/qcom-ipc (not in public snapshot)"]
  end

  subgraph HostTools["Host tools and tests"]
    Benchcmp["tools/benchcmp"]
    Mkdisk["tools/mkdisk"]
    Reliability["tests/reliability"]
  end

  subgraph OUNPU["Optional integrations/ (separate workspaces, private OUNPU git dependency)"]
    OUNPUKernel["integrations/ounpu-kernel"]
    OUNPUAndroid["integrations/ounpu-android"]
  end

  App --> AndroidJni
  Hosted --> Infer
  Hosted --> Bench
  Kernel --> QemuVirt
  Kernel --> Alioth
  Kernel --> Tui
  Kernel --> Infer
  Kernel --> Bench
  AndroidJni --> Infer
  AndroidJni --> Bench
  AndroidJni --> Tui
  QemuVirt --> PlatformApi
  Alioth --> PlatformApi
  Drivers --> PlatformApi
  Tui --> Infer
  Bench --> Infer
  Infer --> ModelFormat
  Infer --> Tokenizer
  Infer --> Exec
  Infer --> Paged
  Infer --> Telemetry
  Infer --> Compute
  Infer --> BackendApi
  Scalar --> Compute
  Aarch64 --> Compute
  MockAccel --> BackendApi
  ModelStore --> ModelFormat
  ModelStore --> StorageApi
  Persist --> StorageApi
  FsMount --> Fat32
  FsMount --> Exfat
  FsMount --> Gpt
  Fat32 --> StorageApi
  Exfat --> StorageApi
  Gpt --> StorageApi
  StorageApi --> BlockDevice
  Benchcmp --> Bench
  Mkdisk --> Fat32
  Mkdisk --> Exfat
  Reliability --> Bench
  Reliability --> Infer
  OUNPUAndroid -.->|"opt-in adapter, not in the APK"| BackendApi
  OUNPUKernel -.->|"opt-in kernel variant"| Kernel
```

### Platforms

| Platform | Location | Role |
|---|---|---|
| Hosted CLI | `platform/hosted` | `bmllm` tool (`info`, `tokenize`, `run`, `bench`, `models`, `data`, ...) using the shared crates with `std`. |
| Android | `platform/android` + `apps/android` | JNI cdylib over the shared engine, called by the Jetpack Compose app; built for `aarch64-linux-android` and packaged as `libbmllm_android.so`. |
| Bare metal | `kernel/` + `platform/alioth` | Freestanding `aarch64-unknown-none` kernel for the POCO F3 (alioth): boot/MMU/GIC/timer/UART, TUI, thermal guard and CPU frequency control. |
| QEMU | `kernel/` + `platform/qemu-virt` | The same kernel on QEMU `virt` (emulated; never counted as phone evidence). |
| Drivers | `drivers/*` | Framebuffer, input and SM8250 device support used by the kernel/alioth board. |

### Root workspace members

These are all members listed in the root [`Cargo.toml`](../Cargo.toml):

| Member | Purpose |
|---|---|
| `crates/platform-api` | Platform traits: clock, console, framebuffer, input, model store, thermal sensor, CPU frequency, worker pool, platform info. |
| `crates/touch-transform` | Touch coordinate transforms shared by the kernel and host tests. |
| `crates/usb-acm` | USB CDC-ACM console support. |
| `crates/compute` | `Backend` trait, GGML block layouts, weight/activation types and numerical contracts. |
| `crates/backend-api` | Accelerator interface (`AcceleratorBackend`, `OpGraph`, fallback policy, `CpuAdapter`); no hardware access. |
| `crates/exec-graph` | Prebuilt execution graphs, placement plans, scheduler and counted fallbacks. |
| `crates/model-format` | Bounded GGUF parser (single and split shards), tensor views and model config. |
| `crates/tokenizer` | SentencePiece and GPT-2 byte-level BPE tokenizers, UTF-8 streaming. |
| `crates/inference-core` | `Model`/`Session`, Llama/Qwen3.5/Granite-MoE execution, KV and recurrent state, sampler, quarantine. |
| `crates/benchmark` | Benchmark config/records, schema and JSON, thermal gate/guard and governor. |
| `crates/telemetry` | Inference, memory, storage and thermal metrics with bounded histories. |
| `crates/tui` | Chat, benchmark, system and config screens, themes, fonts and input gestures. |
| `backends/scalar` | Portable reference implementation of the compute backend. |
| `backends/aarch64` | NEON / dot-product / FP16 backend, runtime feature-detected. |
| `backends/mock-accel` | Test-only accelerator backend used by host tests. |
| `platform/hosted` | The hosted `bmllm` command-line binary. |
| `drivers/framebuffer` | Framebuffer device support. |
| `drivers/input` | Input backend and driver support. |
| `drivers/sm8250` | Qualcomm SM8250 drivers used on alioth (thermal, touch, frequency, storage paths). |
| `tools/benchcmp` | Benchmark record comparison and strict validation tool. |
| `tools/mkdisk` | Disk image builder for FAT32/exFAT test images. |
| `crates/block-device` | Block device abstractions. |
| `crates/storage-api` | Storage and file-store traits. |
| `crates/gpt` | Read-only GPT parser with bounded checks. |
| `crates/model-store` | Bounded header inspection, streaming SHA-256 verification and model source. |
| `crates/paged-weights` | Out-of-core weights with LRU/MRU eviction and prefetch (hosted). |
| `crates/fs-fat32` | Read-only FAT32 file system. |
| `crates/fs-exfat` | exFAT file system: reads everywhere; writes under QEMU and on the host only ([EXFAT.md](phase31/EXFAT.md)). |
| `crates/fs-mount` | Mount/aggregate view over the in-tree file systems. |
| `crates/persist` | Versioned crash-safe persistence records over a file store. |
| `crates/net-http`, `crates/net-tls`, `crates/net-download`, `crates/net-fetch` | HTTP client, TLS with certificate checks, resumable checked downloads, and the manager that joins them. |
| `crates/openai-api` | Requests and answers in the form of OpenAI's API. |
| `crates/pcm`, `crates/image-prep` | Sound (rings, resampling, voice detection) and picture preparation. |
| `crates/lpass-dsp` | Starts the phone's audio DSP from its own signed firmware and talks to its services. |
| `drivers/audio`, `drivers/camera` | Microphone, loudspeaker, spoken turn; cameras, exposure, raw development. Host-tested against models of the hardware. |
| `tests/reliability` | Reliability and fault-injection tests. |
| `crates/qcom-ipc` | Qualcomm IPC transport, DMA and service traits; no device adapter yet. A separate research workspace (not a root workspace member) held back from the public source snapshot pending licensing review. |

### Optional integrations

`integrations/ounpu-kernel` and `integrations/ounpu-android` are separate
Cargo workspaces and are excluded from the root workspace. They are the only
places that depend on the private OpenUnifiedNPU Git repository (pinned to one
revision); default builds resolve no OpenUnifiedNPU package. They sit behind
`crates/backend-api`: the Android adapter was PHYSICAL VERIFIED as a test (not
in the APK), the kernel variant is EMULATED in QEMU only, and bare-metal
Hexagon/HVX work is BLOCKED/NOT TESTED (`docs/STATUS.md`).

### Data flow

```mermaid
flowchart LR
  File["GGUF weights: embedded in boot image, host file, Android import, or FAT32/exFAT disk image"] --> Parse["crates/model-format: Gguf::parse / parse_shards (bounded)"]
  Parse --> Store["crates/model-store / crates/paged-weights: header check, SHA-256, resident or paged weights"]
  Prompt["Prompt text"] --> Tok["crates/tokenizer: encode (SentencePiece or BPE)"]
  Tok --> Session["crates/inference-core: Model::load -> Session (KV cache / recurrent state, memory ledger)"]
  Store --> Session
  Session --> Graph["crates/exec-graph: prefill/decode plan"]
  Graph --> Compute["crates/compute Backend: backends/aarch64 or backends/scalar; optional backend-api accelerator"]
  Compute --> Logits["logits"]
  Logits --> Sampler["crates/inference-core: Sampler (greedy, temperature, top-k, top-p)"]
  Sampler --> Text["crates/tokenizer: piece_bytes / Utf8Stream -> text"]
  Text --> Out["Output: bmllm CLI, Android app, kernel TUI/serial, benchmark record"]
```

The sections below record the frozen interface contracts and the additions of
each development phase; they are detailed engineering references for the same
architecture.

## 1. Layering

```
 apps/android (Kotlin/Compose) ──JNI──▶ platform/android (cdylib, std)
                                              │
 platform/hosted (std: bmllm CLI) ──────────────┤
                                              ▼
 kernel (no_std, aarch64-unknown-none) ──▶ crates/tui ─▶ crates/benchmark
   ├─ platform/qemu-virt (board)                │              │
   ├─ platform/alioth   (board)                 ▼              ▼
   └─ drivers/*                         crates/inference-core ◀┘
                                         │      │       │
                          crates/tokenizer  crates/model-format
                                         │
                                  crates/compute  (Backend trait, GGML blocks)
                                   ▲         ▲         ▲
                         backends/scalar  backends/aarch64  backends/ounpu (later)
                                         crates/platform-api (traits only)
```

Storage stack (Phase 17): `crates/block-device` ◀ `crates/fs-fat32` / `crates/gpt`
◀ `platform/qemu-virt/src/virtio_blk.rs`; `crates/model-store` and
`crates/persist` sit over `crates/storage-api`.

Rules:

* `platform-api`, `compute`, `model-format`, `tokenizer`, `inference-core`,
  `benchmark`, `tui`, `backends/*` are `#![no_std]` (+ `alloc` where needed)
  and **must build for `aarch64-unknown-none`**. They contain no OS code.
* Inference mathematics exists once (`inference-core` + `backends/*`). No
  platform forks maths. Android and bare metal link the same crates with the
  same `[profile.release]`.
* `unsafe` is forbidden in all shared crates except
  `benchmark::alloc_counter` and `backends/aarch64` (intrinsics). Kernel and
  driver `unsafe` must carry a `// SAFETY:` comment and an entry in
  `docs/unsafe-inventory.md` (owner, invariant, bounds).
* No GPL-derived code in Apache-2.0 crates. Linux/mainline sources may be read
  as *documentation* for register sequences; cite the file + commit in
  `docs/provenance.md`. Copied code requires licence review by Agent H.

## 2. Frozen public interfaces

| Crate | Contract |
|---|---|
| `platform-api` | `Clock`, `Console`, `Framebuffer`/`FramebufferInfo`/`Rect`, `InputSource`/`InputEvent`, `ModelStore`, `ResultSink`, `ThermalSensor`, `CpuFrequency`, `WorkerPool` (fork-join), `PlatformInfo`/`BootEnvironment`/`CpuFeatures` |
| `compute` | `GgmlType` (F32, F16, Q4_0, Q8_0), GGML block layouts, `WeightMatrix`, `Activation`, `Backend` trait (including additive defaulted `matmul` batched matvec and `attention_head` contiguous per-head attention) + **numerical semantics in crate docs** |
| `backends/scalar` | reference implementation of `Backend`; defines correctness |
| `model-format` | `Gguf::parse(&[u8], &Limits)`, `TensorInfo::as_matrix`, `LlamaConfig::from_gguf` |
| `tokenizer` | `Tokenizer::from_gguf`, `encode`, `piece_bytes`, `Utf8Stream` |
| `inference-core` | `Model::load`, `Session::{new, prefill, decode, logits, reset, memory}`, `StepHook`/`CancelFlag`, `Sampler`/`SamplerConfig` |
| `benchmark` | `BenchConfig`, `BenchRecord` (schema v1), `json::to_json`, `CountingAlloc` |
| `tui` | `input::{Gesture, UiAction, KeyCap}`, `render::Theme` |

Changing a listed signature needs maintainer review. Additive items (new
functions, new modules inside a crate) are fine.

## 3. Ownership (one writer per path)

Original A–H implementation ownership (historical):

| Agent | Owns |
|---|---|
| A | `kernel/`, `platform/qemu-virt/`, `platform/alioth/` (boot/MMU/SMP/timer/GIC/UART), `tools/qemu*`, `tools/alioth-bootimg*`, `docs/hardware/` (Phase 0 matrix), `docs/deployment.md` |
| B | `crates/tui/src/{render,app.rs,screens}`, `drivers/framebuffer/` |
| C | `crates/tui/src/input/`, `drivers/input/`, `drivers/sm8250/` (touch path) |
| D | `crates/{model-format,tokenizer,inference-core}`, `platform/hosted/`, `tools/models/`, `tests/` (parity vectors) |
| E | `apps/android/`, `platform/android/` |
| F | `crates/benchmark/`, `tools/benchcmp/`, `benchmarks/`, `docs/benchmark-schema.md` |
| G | `backends/aarch64/`, `backends/ounpu/`, `docs/ounpu-audit.md` |
| H | audit reports, not published (read-only review of everything else) |

## 4. Execution model (bare metal)

* The TUI event loop polls its input backends, ticks the app (at most one
  decode token or one prefill chunk), then renders dirty regions
  (`kernel/src/tui_mode.rs`). `StepHook::between_layers` is interleaved on
  decode; on batched prefill the chunk's hooks run before its compute, so
  input/cancel granularity is one decode token or one prefill chunk
  (`crates/inference-core/src/lib.rs`, F16-05).
* With `bmllm.smp=on` the main program can move from boot core 0 to Prime
  core 7 and worker work is restricted to a core mask; secondaries (PSCI
  `CPU_ON`) run `WorkerPool` tasks and never touch devices
  (`kernel/src/main.rs`, `platform/alioth/src/boot.rs`).
* Memory: identity-mapped normal-WB RAM, device-nGnRE MMIO, framebuffer as
  normal-NC (write-combining) or WB + explicit `dc cvac` in `present`.

## 5. Verification levels

Phase 16–17 use these evidence classes:
**SOURCE VERIFIED / HOST TESTED / EMULATED / PHYSICAL VERIFIED / BLOCKED**.
Older documents use `HostDevelopment` < `Emulated` < `PhysicalDevice`. A claim
is labelled with the level it was actually verified at; QEMU evidence never
completes a physical milestone, and no Phase 16–17 workstream claims
PHYSICAL VERIFIED (physical runs happen only in an owner-approved session on
the phone).

## 6. Single verification command

`tools/verify.sh` — fmt, clippy (`-D warnings`), host tests, release builds
for `aarch64-unknown-none` (kernel) and `aarch64-linux-android`, and the QEMU
boot smoke test.

## 7. Phase 14 additions (TUI 2.0 & Inference Observatory)

Contracts frozen at `84cac61` (additive, defaulted; existing callers unchanged):

| Where | Addition |
|---|---|
| `platform-api` | `WorkerPool::{worker_stats, reset_worker_stats, inline_work_threshold}`, `WorkerStat`, `CoreInfo`, `CpuTopology`. `run(n, f)` must call `f(i)` exactly once for every `i`. |
| `crates/telemetry` (new, `no_std`) | `InferenceMetrics`, `MemoryBreakdown`, `StorageMetrics`, `ThermalMetrics`, `Snapshot`, `History`/`Ring<T, N>` (`HISTORY_LEN` 120, `MAX_CORES` 16), `Sampler`. Every field is `Option`; only measured values are `Some`; UI shows `None` as N/A. |
| `inference-core` | `Conversation` (persistent KV across turns, turn boundaries, `truncate` with stale-logits guard), `ChatTemplate` (Raw / Zephyr / ChatML; special tokens encoded by id), `CancelOutcome { RolledBack, CommittedPartial { assistant_tokens } }`: cancel during prefill rolls back to the previous boundary; cancel during decode keeps the visible partial reply plus end-of-turn in the KV. |
| `tui::engine` | Engine v2: `backends`, `config`, `reconfigure` (transactional: `Applied` / `SessionRebuilt { history_restored }`, or an error such as `WouldDiscardHistory` — history is never silently dropped), `chat_template`, `metrics`, `last_cancel_outcome`. One `LimitedPool` caps concurrency for both chat and benchmark. |
| `benchmark` | `BenchStepper`: the only measurement loop, stepped in bounded units; used by `bmllm bench`, Android, the kernel `bench` mode and the TUI Benchmark tab. Schema v1 unchanged. |
| kernel | `SerialResultSink`: framed + CRC32 records on the serial console, reported as "sent", never "saved"; `tools/qemu-extract-results.py` verifies the CRC. |

TUI 2.0 structure: four tabs (Chat / Benchmark / System / Config), a
responsive `Layout` (portrait / landscape, runtime framebuffer size via
`bmllm.fb=WxH`), four themes (Phosphor Green default, Amber, Monochrome,
Cyberpunk), Spleen 8x16 / 12x24 / 16x32 bitmap fonts plus an optional `cjk`
feature (Fusion Pixel, OFL), UTF-8 word wrap, a slash-command parser (`/help
/stats /bench /clear /new /model /ctx /threads /backend /theme /temp /memory
/diag`; no shell, no code execution), multi-rectangle dirty tracking, and
touch targets of at least `min_touch_target_px` (7 mm and 48 dp with a known DPI; 108 px on a 1080x2400 panel).

Concurrency notes learned in Phase 14:
the hosted pool's park/join handshakes are SeqCst Dekker pairs (Acquire/
Release was a real lost-wake-up deadlock on AArch64); the PSCI pool issues
`dsb ish` before `sev`, and its `wfe`/`sev` asm is not `nomem`.

Phase 14 ownership (worktrees `p14-a`..`p14-h`): A screens/IA + kernel TUI,
B rendering/themes/fonts, C telemetry + pools, D conversation/engine,
E benchmark runner/export, F touch/input, G Android, H independent audit.

## 8. Phase 16–17 additions

Phase 16: fail-closed thermal policy
`crates/benchmark/src/thermal_guard.rs` wired through `kernel/src/thermal.rs`
and every kernel mode; opt-in fail-closed EPSS frequency guard
(`platform/alioth/src/cpufreq.rs`); schema-v2 benchmark provenance and strict
`benchcmp` (`crates/benchmark`, `tools/benchcmp`); reliability suite
(`tools/validate.sh`); opt-in FT3658U touch probe/init and input backend
(`platform/alioth/src/touch.rs`, `drivers/input`, `drivers/sm8250`); event-driven
alioth TUI with serial diagnostic input (`crates/tui/src/input/source.rs`).

Phase 17: frozen `crates/block-device` and
`crates/storage-api`; read-only `crates/gpt`; in-tree FAT32 `crates/fs-fat32`
and `tools/mkdisk`; QEMU virtio-blk (`platform/qemu-virt/src/virtio_blk.rs`)
with `bmllm.disk=selftest|verify`; `crates/model-store` bounded header-only
inspection, streaming SHA-256 verification, `bmllm.model=<path>` loading and a
host-only paged-cache prototype; versioned crash-safe `crates/persist` with
`bmllm data <dir>` host inspection. Physical alioth storage is blocked (no
write path exists).

## 9. Phase 18 additions

Phase 18 is developed on `phase18` from workstream branches `p18/a`..`p18/f`. Current additions:

* **exFAT reader (`crates/fs-exfat`, `tools/mkdisk --fs exfat`)**; the writer came in phase 31:
  `no_std + alloc`, no `unsafe`, frozen public API `probe(sector0)`,
  `ExFat::mount`, `ExFat::into_device` and `impl FileStore` with every write
  returning `ReadOnly`; `image-builder` feature shared with `tools/mkdisk`.
  Follows Microsoft's published exFAT specification; no third-party code.
  Host tests cover Unicode/case-insensitive lookup, fragmented chains,
  > 4 GiB sparse files, malformed metadata and mutation fuzz. QEMU/exFAT and
  DSU exFAT mounting await workstream B. See `docs/phase18/exfat.md`.
* **Split GGUF, 64-bit ranges, estimator, weight provider
  (`crates/model-format`, `crates/model-store`, `kernel/src/model_store.rs`)**:
  shard naming and `split.no`/`split.count`/`split.tensors.count` validation
  following the llama.cpp `gguf-split` convention (MIT; independent Rust),
  `Gguf::parse_shards` multi-shard view, checked u64 header ranges,
  header-only `estimate` matching `inference-core` formulas with a pre-load
  refusal gate (`OutOfBudgetEstimate`), `WeightProvider`/`ResidentWeights`
  and a design-only `PagedWeightProvider` (out-of-core execution is **not**
  implemented). Split catalogue discovery groups shards and verifies
  per-shard sidecars. See `docs/phase18/large-models.md`.
* **Storage safety and lifecycle hardening**
  (`crates/gpt`, `platform/alioth/src/ufs_*.rs`, `crates/fs-fat32` tests,
  `crates/inference-core`, `tests/reliability`): GPT overlap validation,
  checked liblp metadata bounds, read-only DSU extents with size/alignment/
  overflow checks and a timeout quarantine (no UFS write path; UFS transport
  still only issues READ CAPACITY/READ10), expanded FAT32 malformed corpus,
  stack-formatted tensor names and fallible sampler/conversation allocations.
  Read-only phone-path changes are PENDING physical re-verification. Some review findings are still open (internal record).
* **Accelerator backend interfaces (`crates/backend-api`)**:
  `no_std + alloc`, no `unsafe`, no hardware access; defines
  `AcceleratorBackend` (capability discovery: ops/dtypes/limits/memory;
  host-owned vs backend-owned buffers with explicit `Alignment` and
  generation-checked `TensorHandle`s; `submit_graph`/`submit_op` + fences +
  bounded `wait` timeouts and sticky errors; explicit per-op
  `FallbackPolicy` with `ExecutionReport`, refusing silent numerical change),
  an accelerator-independent `OpGraph`/`GraphOp` description and closure-based
  `GraphIo` host bindings, plus `CpuAdapter`/`ScalarAdapter` proving existing
  `compute::Backend` implementations can be adapted without behaviour change.
  **Not wired into `inference-core`** yet; Android FastRPC/QNN/Hexagon paths
  remain non-portable to bare metal (see
  `docs/phase18/accelerator-architecture.md`).
* **Phase 18 documentation and acceptance**: all Phase 18 POCO F3 checklist items
  were PENDING an owner device window when this was written (internal record).
  Provenance is in the Phase 18 entry of `docs/provenance.md`. Workstreams B (unified mount, exFAT DSU,
  `docs/phase18/storage.md`) and E (profiling/benchmark harness) are still
  pending on `phase18`; no Phase 18 hardware item is PHYSICAL VERIFIED.

## 10. Phase 20 additions

Status per workstream: `docs/STATUS.md`.

```
 platform/hosted ─ paged-bench ─▶ crates/paged-weights (out-of-core, LRU/MRU)
 platform/android ─ npu (feature "npu", dlopen OpenUnifiedNPU; not wired)
                         │
 crates/inference-core ──┼─▶ crates/exec-graph (prebuilt graphs, PlacementPlan,
   mtp.rs  moe.rs        │      scheduler, counted FallbackReason)
   checkpoint/KV types   └─▶ crates/backend-api (CpuAdapter over compute::Backend)
                                  ▲                 ▲
                          backends/aarch64   backends/mock-accel (test accelerator)
 crates/telemetry::memory (ledger + admission, no_std, no alloc)
```

* **Execution graph (`crates/exec-graph`, `no_std + alloc`, no `unsafe` in
  library code)**: every model (Llama, Granite MoE, Qwen3.5 incl. the MTP
  seams) builds its embed/layer/head graphs and CPU placement plans once per
  `Session`; decode/prefill run `execute_planned` with zero allocation per
  token. Any op that does not run where it was placed is counted with a
  `FallbackReason` (contract 12); on the CPU the count is 0. Graph bytes are
  part of `Session::plan` and the model-store estimator.
* **Memory**: `telemetry::memory::MemoryLedger` (12 frozen categories, peak,
  largest free block) is the single source for admission; KV type
  `KvType {F32, F16, Q8_0}` is a `SessionOptions` field, F32 default;
  `RecurrentCheckpoint` keeps a Qwen3.5 conversation recoverable on cancel.
* **Paged weights (`crates/paged-weights`)**: fixed frame budget, per-(tensor,
  expert) keys, pin/evict, prefetch, cancellation without partial frames.
  Hosted only; the kernel has no paged load path.
* **Advanced architectures**: `inference-core::mtp` (greedy speculative
  decoding, default-off) and `inference-core::moe` + `Arch::GraniteMoe`.
* **NPU**: `platform/android/src/npu` is the only Phase 20 code with `unsafe`
  (FFI to `libounpu.so` behind the `npu` feature, Android only; its
  `docs/unsafe-inventory.md` entries are tracked by the final audit). Bare metal has no Android dependency (contract
  11); `backends/mock-accel` exercises the accelerator path in tests.
* **Shared-crate `unsafe` rule unchanged**: the new shared crates have no
  `unsafe` outside test-only counting allocators.

## 11. Phase 22 additions

Dependency direction is unchanged: only `integrations/*` (own workspaces) use
OpenUnifiedNPU, pinned to one revision, and nothing there depends on us.

```
 Android app ── SessionManager ── JNI ── platform/android ─┐
 kernel ── bmllm.accel ── accelerator factory ─────────────┤
                                                           v
                                inference-core (model, KV, recurrent state)
                                  │ AcceleratorState          │ CPU backend
                                  v                           v
                          integrations/ounpu-*         backends/aarch64
                                  │ failed or unproven stop
                                  v
                          quarantine depot (memory and its ledger charge stay
                          until the device is proven stopped)

 crates/qcom-ipc: Transport ─ DmaTable ─ Services (platform traits)
                  no adapter uses it yet; no device code; not in public snapshot
```

* **Quarantine** (`crates/inference-core/src/quarantine.rs`): bounded; a full
  depot refuses new accelerator work before it starts.
* **Transport** (`crates/qcom-ipc/src/{transport,dma,discovery,services}.rs`):
  a buffer belongs either to the CPU or to the device, never to both; every
  failure after the first secure-world call quarantines.
* **Provenance**: requested backend, effective backend and fallback counts are
  reported separately, so CPU work is never labelled GPU or NPU.
* **Release gate**: `tools/release-gate.sh` adds the integrations to
  `tools/verify.sh --strict`; default builds still resolve no OpenUnifiedNPU.

## 12. Phases 36 and 37 additions

* **Network**: [`phase36/NETWORK-ARCHITECTURE.md`](phase36/NETWORK-ARCHITECTURE.md) and
  [`phase36/NETWORK-SECURITY.md`](phase36/NETWORK-SECURITY.md). No outgoing connection without a press.
* **Sound and pictures**: [`phase37/MULTIMEDIA-ARCHITECTURE.md`](phase37/MULTIMEDIA-ARCHITECTURE.md). New device code is behind
  register traits; only `platform/alioth` and `kernel` touch the hardware.
