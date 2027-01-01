# baremetal.llm — Status Report

For active support and known limits see the [documentation index](README.md), [candidate audit](phase59/README.md), [device results](phase54/README.md) and [Joyeuse M3 status](M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md). Dated reports below retain their original scope.

Historical project attribution follows.

Orchestrator: Claude Opus 5.5. Implementation: DeepSeek V4.1 Flash via OpenCode
(`omniapi/opencode-go/deepseek-v4.1-flash`; the requested "1214" revision tag is
not exposed by the provider — the project owner approved this id), run as Orca
workers in isolated git worktrees.

## [Alpha 2 device results and limitations](phase50/README.md)

## Phases 61–76, 2026-12-28 to 30

[Context memory](CONTEXT-MEMORY.md) is off by default. On the POCO F3 `full`, `quantized`, `horizon` and `sliding` ran; `paged` and `hybrid` are HOST TESTED only. Results, limits and what was not run: [report](phase72/README.md).

## Phases 40–44, 2026-12-26

[Board inventory](phase40/README.md) ran on Alioth under Android. Joyeuse is limited to host inspection and a freestanding crate build.
[Distributed inference](phase41/README.md) passed with two local API servers. A physical two-phone trial remains open.
[Adaptive scheduling](phase42/README.md) passed local API tests with simulated thermal transitions in unit tests.
[Layer sharding](phase43/README.md) and [KV prefix reuse](phase44/README.md) matched full scalar logits on local SmolLM2 and Stories15M runs. USB Mac-to-Android execution subsequently passed. SSH and two-phone execution remain unverified.

## Phase 39, 2026-12-26

[Original Tap generation, compiler feedback and host trials](phase39/README.md).
The new path is opt-in. The 200-case development run passed 131 cases. Independent evaluation and device endurance remain open.

## Phase 38, 2026-12-26

[Host and emulator results, commands and open device checks](phase38/README.md).
Phone persistence and device endurance remain unverified.

## Phases 36 and 37, 2026-12-25

On the POCO F3 without Android unless marked. Report: [`phase36/FINAL-REPORT.md`](phase36/FINAL-REPORT.md). Start: [`phase36/BASELINE.md`](phase36/BASELINE.md).

| Item | Result |
|---|---|
| HTTPS downloads from Hugging Face, resumed after a cut, checked by SHA-256 | VERIFIED HOST-ASSISTED: the phone does DNS, TCP, TLS and the check; a program on the computer passes the bytes on: [`phase36/HARDWARE-VALIDATION.md`](phase36/HARDWARE-VALIDATION.md) |
| Internet through the computer's own sharing | IMPLEMENTED BUT UNVERIFIED |
| API as OpenAI's, off until a key is made | VERIFIED ON BARE-METAL DEVICE with the `openai` program: [`phase36/OPENAI-API.md`](phase36/OPENAI-API.md) |
| Wi-Fi | joining a WPA2 network and downloading over it: VERIFIED ON BARE-METAL DEVICE, with one router. WPA3: IMPLEMENTED BUT UNVERIFIED: [`wifi/PHONE.md`](wifi/PHONE.md) |
| Spoken question and spoken reply through a browser | VERIFIED HOST-ASSISTED with recorded sounds |
| Audio DSP, microphone, amplifiers | VERIFIED ON BARE-METAL DEVICE; whether the loudspeaker can be heard is not known |
| Conversation with the phone's own microphone and loudspeaker | runs from end to end; **no right answer yet**, tried only with a clip from a computer: [`phase37/HARDWARE-VALIDATION.md`](phase37/HARDWARE-VALIDATION.md) |
| Phone's main and front cameras | VERIFIED ON BARE-METAL DEVICE: a picture from the front camera was described rightly by the model; nobody has looked at one |
| Ultra-wide and macro cameras | IMPLEMENTED BUT UNVERIFIED |
| USB microphones and cameras, other sensors | NOT IMPLEMENTED: [`phase37/USB-AUDIO.md`](phase37/USB-AUDIO.md), [`phase37/SENSORS.md`](phase37/SENSORS.md) |

## Phases 29 to 35, 2026-12-25

On the POCO F3 unless marked. VERIFIED ON DEVICE where a page is linked.

| Item | Result |
|---|---|
| Starts, 1 GB file ten times, a file each way while a model writes | [`phase29/PHONE.md`](phase29/PHONE.md) |
| Long prompts under Android | level with llama.cpp at 512 and 2,048 tokens for SmolLM2; writing about 1.4 times: [`phase30/ATTENTION.md`](phase30/ATTENTION.md) |
| K/V cache in 32, 16 or 8 bits | [`phase34/KV-CONTEXT.md`](phase34/KV-CONTEXT.md) |
| Saved chats, settings, model choice on exFAT or FAT32 | VERIFIED IN EMULATION. On the phone they are in memory only: [`phase31/VALIDATION.md`](phase31/VALIDATION.md) |
| Loyal 27B on CPU and GPU | reads a prompt at 7.4 tok/s, 6 % faster than before: [`phase32/PROMPT-CHUNK.md`](phase32/PROMPT-CHUNK.md) |
| DSP without Android | BLOCKED: no firmware |
| OpenAI-compatible API | PHYSICAL VERIFIED over USB with OpenAI's Python and JavaScript libraries, tool calls included, and over Wi-Fi with the Python one: [`API.md`](API.md) |
| Idle wait, screen blank | work; the idle phone is about 10 °C cooler with the wait, which is on by default; energy is not measured: [`phase35/IDLE-SCREEN-PROFILES.md`](phase35/IDLE-SCREEN-PROFILES.md) |
| Battery reading | works, cable in: [`phase35/BATTERY.md`](phase35/BATTERY.md) |

## LFM3-Omni-2B, web page and USB

On the POCO F3, 2026-12-24. Numbers, limits and what was missed: [`lfm3/REPORT.md`](lfm3/REPORT.md).

| Item | Result |
|---|---|
| Text | the reference's tokens, about 14 tok/s; stays on the CPU |
| Pictures | work; slower than estimated (first word after 11 to 14 s); the Q4_0 encoder misses the accuracy limit set beforehand |
| Sounds and spoken replies | work, as files through the web page |
| Web page over the USB cable | works from macOS |
| Cable pulled | 25 forced and 4 real disconnects, nothing lost |
| Wi-Fi | a study then: [`lfm3/WIFI.md`](lfm3/WIFI.md); now see phases 36 and 37 above |

## Phase 24 — Loyal 6GB

HOST TESTED on a Mac; later run on the phone, see phases 25 and 27 below. Workers:
Claude Sonnet 5.6. State, gates and limits: [`phase24/PARITY.md`](phase24/PARITY.md).

## Phase 27 — GPU reliability, speed and long chats on the phone

Full Loyal 27B on the POCO F3, CPU and GPU together, 2026-12-24. BARE-METAL HARDWARE VERIFIED unless marked.
Details and evidence: [`phase27/SESSION-15.md`](phase27/SESSION-15.md).

| Target | Result |
|---|---|
| Loading under 45 s | MET: 19.6 to 22.9 s |
| Decode 3 tok/s | NOT MET: 2.08 (warm) to 2.90 (cool) |
| Prefill 8 tok/s | NOT MET: 6.44 to 6.99 |
| 30 minutes of inference | only with pauses for heat; no fault, at most 63.6 C |
| Touch within 100 ms at p95 | 11 finger taps in a reply, 2026-12-24: at most 44 ms. Too few for a p95 |
| No numerical change | MET: the same tokens in every run |

GPU faults, a hang and a 65 C stop are HOST TESTED only.

Chat history and a clearer chat screen: [`phase27/CHAT-HISTORY.md`](phase27/CHAT-HISTORY.md). On the phone the chats
are in memory only; `tools/alioth-chats.py` saves them to a computer.

## Phase 25 — touch, heat and speed on the phone

HARDWARE VERIFIED on the owner's POCO F3, 2026-12-22 and 23, unless marked.
Evidence: `benchmarks/results/alioth-baremetal/phase25-hardware/`.

| Item | Result |
|---|---|
| Touch interface | On by default in `bmllm.mode=tui`; Stop, scrolling and typing work during a slow Loyal reply; no speed cost (within 0.5%). Details: [`input.md`](input.md) |
| Heat | A fast rise slows the clock instead of ending the reply; 30 minutes of Qwen completes after a fix. No stop limit changed. [`phase25/THERMAL.md`](phase25/THERMAL.md) |
| Loyal 27B speed | 0.97 tok/s decode, 2.73 prefill in a one-shot run. [`phase25/LOYAL-SPEED.md`](phase25/LOYAL-SPEED.md) |
| Slow cores (25E) | Not used: +4% decode, -15% prefill for Loyal. [`phase25/SCHEDULER.md`](phase25/SCHEDULER.md) |
| Fair comparison (25F) | At one low CPU clock, llama.cpp is fastest, our Android build second, bare metal third. Raising the bare-metal L3 clock (`bmllm.l3`, test only) closes most of the gap to our Android build. |

Open: bare metal runs slower than Android once hot (recovery stays below 60 C
and the L3 clock follows the CPU row); llama.cpp reads long prompts about a
third faster than our Android build; 128-token prefill on bare metal is 7%
behind our Android build for an unknown reason. Energy was not measured.

## Phase 22 — in progress

On `main` (merged 2026-12-20; it started from `becb7d4` on a `phase22` branch,
since deleted). Not complete: required gates are open
(below). Per-step evidence is an internal record.

| Workstream | State |
|---|---|
| 22A ownership and recovery | HOST TESTED; gate G-A open for host work only |
| 22B HVX transport | HOST TESTED with mocks; device BLOCKED (internal record) |
| 22C Android integration | PHYSICAL VERIFIED: 19/19 app tests on both APKs; forced Vulkan failure in the app NOT TESTED (no Vulkan in the APK) |
| 22D prepared regions | HOST TESTED; speed NOT TESTED |
| 22E governor | HOST TESTED in simulation, advisory, not connected; limits unchanged |
| 22F CPU work | PHYSICAL VERIFIED: prefill 1.30x to 1.39x of Phase 21 at 512 tokens, same tokens |
| 22G residency | NEGATIVE for dense models; MoE NOT TESTED (no model on this machine) |
| 22H campaign | PHYSICAL VERIFIED for CPU speed, llama.cpp comparison and 1, 10 and 30 minutes; energy and HVX NOT TESTED |

Open gates: the Hexagon device stages (no firmware supplied, separate permission
needed), MoE, energy, and an independent audit of the phone results. Hosted CI does not start
because of an account billing problem; that is not a test result.

## Phase 21 — previous status

Branch `phase21`; report baseline was `p21/q` on top of merged `phase21` at
`0212313` (hardware evidence `4be5be1`, plan M1 design `120a626`, R1/R2
report commits), from Phase 20 baseline `83b41a3`; this revision audits the
later G4b and M2-M7 merges (139 commits in `83b41a3..phase21`). The plan, contracts C21-1..10 and full report are internal records; physical
window results are in `benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md`.
Evidence classes as before (C21-8). The owner-approved POCO F3 window on
2026-12-19 physically verified the items in `benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md` and the rows that cite it or its `-memclk` sibling; no other Phase 21 item is PHYSICAL VERIFIED.
**Strict verification (commit `169dc67`):** `tools/verify.sh --strict` 26/26
PASS; `tools/ci/integrations.sh` PASS (both workspaces); `tools/qemu-ounpu.sh`
PASS (64/64 tokens, 0 fallbacks, max logit difference `3.290176392e-05`);
covers `169dc67`, including M2-M7. Plan Q6 result: **EMULATED
PASS for resident Qwen3.5-0.8B Q4_K_M under QEMU** (16/16 tokens exact vs
vector case 1 and hosted aarch64; 31.6 s wall; `k-quants.md` §11,
`b14161b`/`84f8a4c`); **paged Q4_K_M in the kernel is NOT SUPPORTED** (no
kernel paged inference mode); bare-metal physical K-quant run **PASS** (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19-memclk/README.md`).

The internal Phase 21 plan defines **plan** workstreams A–F plus plan X, K,
G, Q and W; the owner mission defines **mission** workstreams A–I, including
mission G (unified memory/scheduling), mission H (native Adreno feasibility)
and mission I (Qwen/paging/MoE). Plan labels are written `plan G`, `plan Q`,
`plan K`, `plan W`, `plan X`, etc; step IDs such as plan X8, K4, G4, Q6, W1
are internal plan steps. 

| Plan workstream / area | What exists | Evidence and limits |
|---|---|---|
| Plan A — portable core (OUNPU `bmllm-integration` @ `361cc52`) | `ounpu-core`/`ounpu-ops` no_std+alloc, portable correctly rounded `sqrt`/`round`, `ounpu-cpu-kernels` f32/f16 GEMM/GEMV split with re-exports, OUNPU `portable-core` verify stage (`OUNPU` docs/portable-core.md) | SOURCE VERIFIED / cross-build HOST TESTED; hardware NOT TESTED |
| Plan B — platform services (OUNPU) | `docs/platform-services.md` spec; `TaskPool`/`SerialTaskPool` + CPU backend `Par` adapter implemented (`361cc52`, OUNPU `d7356d5`) | Spec SOURCE VERIFIED; TaskPool HOST TESTED; capability flags, DMA/typed addresses, coherence, timeout poisoning, mock and Android adapters are spec-only (C21-7 PARTIAL) |
| Plan C — Android adapter audit | Audit `dd4c2ff`; later OUNPU Android adapter/hook and host tests under plan X8–X8c (`76f1e33`, `dfe5f89`, `2264c04`) | HOST TESTED / **PHYSICAL VERIFIED** Android device tests (`android/ounpu-*.log`): cpu 7/7 PASS, vulkan 6/7 with 1 FAIL `1.449584961e-4 > 1.43e-4`; APK/JNI session NOT TESTED |
| Plan D — native CPU audit | OUNPU CPU kernel inventory and host A/B (`2050ea4`); only overlapping exact-contract op is f32 matmul; Q8_0 contracts differ | HOST TESTED (unprepared single-thread M5: m=1 bare 0.271 ms vs OUNPU 0.574 ms; m=64 7.568 vs 6.793 ms); QEMU/device NOT TESTED in plan D1 |
| Plan E — SM8250 HVX feasibility | Research `c22e7ac`: cDSP/v66 HVX, mainline SMEM/SCM/MDT/GLINK/FastRPC/SMMU/RPMh mechanisms, staged plan 1–9; HMX/HTA NOT SUPPORTED | SOURCE VERIFIED research; native HVX NOT TESTED/PENDING (2026-12-19 window did not cover DSP; future device window required) |
| Plan F — Adreno feasibility | Research `7bac3fd`: native Adreno 650 **not implementable today**; requires signed firmware, secure-world auth, GPUCC/RPMh, SMMU and CP/PM4; shaders reusable at GLSL/contract level only | SOURCE VERIFIED / NOT IMPLEMENTED; no hardware work |
| Plan X — accelerator dispatch | X1–X7 design/lifecycle/dispatch (`37960e5`, `d4960f7`, `6e42e20`, `59154b4`, `9d52d2d`, `099fd51`, `f1d97e5`, `d01daf8`); X8/X8b/X8c Android adapter and teacher-forced tests (`76f1e33`, `dfe5f89`, `2264c04`); X9 as plan K1; X10 isolation gate (`b3dbcd2`); integration trait fix + `tools/ci/integrations.sh` (`966a787`) | Host tests PASS; isolation gate HOST TESTED PASS at plan X10; **PHYSICAL VERIFIED** Android adapter tests (`android/ounpu-*.log`): cpu 7/7 PASS, vulkan 6/7 with 1 FAIL; APK/JNI session NOT TESTED |
| Plan K — bare-metal OUNPU adapter | K1 excluded `integrations/ounpu-kernel` adapter (`7b1f227`); K2 design (`c9d88e1`); K3 kernel lib split + `bmllm.accel` refusal (`c23e357`); K4 variant bin/image, streaming pack/caller scratch, zero-alloc test, `tools/qemu-ounpu.sh` (`b1f2729`) | Host tests PASS; QEMU EMULATED PASS 64/64 tokens, zero fallback, decode 0 alloc, heap baseline (`native-cpu.md` §7.8); OUNPU kernel variant on alioth hardware PENDING (not run in 2026-12-19 window); slower than native under QEMU (18 vs 43 tok/s decode, one run; source note: internal record) |
| Plan G — prefill GEMM | G2 weak kept (`a4d0ec3`); G3 prefetch reverted (`42d7a5b`); G5 i8mm reverted (`1f609a2`); G6 serial loops parallel (`e3dfdc6`); G7 NEON conv + hosted chunk 64 (`fc8f163`, `251e5dd`); G8 pooled scaling (`e9cefe4`, `4c0e814`); G4 Q8_0x4 repack/kernels (`37baa5e`) | HOST TESTED, bit-identical gates PASS; **PHYSICAL VERIFIED** Android native CPU G2/Q8_0x4/chunk measurements and bare-metal Q4_0 repack on/off (`2026-12-19/`); G2 missed Qwen3.5 1.20× target (kept only for SmolLM2 4-worker gain); G3/G5 negative; kernel-image Q8_0x4 unmeasured |
| Plan Q — K-quants | Q1 design (`cdd865b`); Q2a types/oracle (`23d01bf`); Q2b scalar wiring + Qwen3.5 Q4_K_M parity vector (`cbd8abe`, `38204a2`); Q2c B/U evidence (`e6d44a8`); owner exact-math rule (`665b386`); Q2d f64 reference/gate (`5d90f8a`); Q2e restore 64-step greedy gate (`de4b4ee`); Q3 NEON/SDOT K kernels/Q8_K (`6d92ff3`); Q4 parity (`3769543`); Q5 paged/ledger parity (`375c380`); Q6 kernel/QEMU stage (`b14161b`, merge `84f8a4c`) | HOST TESTED PASS: f64 gate PASS both backends, scalar median/p95/max 0.152640/0.371722/0.622094, aarch64 0.159903/0.344794/0.574273; 64-step gate PASS 19.38 s; Q3 K kernels bit-identical to scalar; **Q6 EMULATED PASS: resident 16/16 tokens exact vs vector case 1 and hosted aarch64, paged kernel mode NOT SUPPORTED (31.6 s wall, `k-quants.md` §11)**; Android Q4_K_M 4-worker 113.6/25.3 tok/s PHYSICAL VERIFIED (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md`); bare-metal physical K-quant run PENDING |
| Plan W — DSP transport | W1 SMEM/SMP2P (`bcce57f`), W2 SCM/PAS/MDT (`9a96f81`), W3a parser relaxations (`369f276`), W3b IPCC/GLINK (`6484d8f`), W4 FastRPC codec/metadata/context table (`6ddf387`), in `crates/qcom-ipc` (not in the public snapshot) | `no_std`, no deps, 46 HOST TESTED tests against synthetic peers + 1000-case mutation loops (internal record); no device/MMIO/SMC/firmware access; physical PENDING |

The C21-1..10 evidence table is an internal record.
C21-1/2/3 are guarded by `tools/ci/ounpu-isolation.sh` (stage
`ounpu isolation (C21-2)` in `tools/verify.sh`) and integration workspaces;
C21-5/6 have host tests and plan K4 QEMU checks; C21-7 is partial (TaskPool
only); C21-8/9/10 are process/doc/safety-guard enforced (internal record). C21-4 is proven by OUNPU `docs/portable-core.md` §2–§5 and its
host/cross-build checks.

Key Phase 21 host numbers (HOST TESTED, shared M5; compare only within one
session — cross-session values are not comparable; internal record):
Plan G6 Qwen3.5 prefill at 4 workers 473.8 → 561.9 tok/s vs llama.cpp 802.2
(load ~3); Plan G7 accepted 1.07×/1.06×/1.03× at 1/2/4; Plan G8 accepted
1.12× at 2 and 1.09× at 4 on Qwen3.5; Plan G4 SmolLM2 Q8_0 prefill
940→1186 / 1461→1971 / 1590→1873 and decode 340→424 at 1 / 443→502 at 4;
Plan Q3 scalar→NEON prefill 12.19→147.99 tok/s at 1 and 42.93→268.29 at 4,
orchestrator Plan Q3 accepted prefill 139/280 vs llama.cpp 186/420 and decode
48/80 vs 63/108. llama.cpp 4-thread Qwen3.5 prefill ranged 602–802 tok/s
across the day. Mission A–I coverage status counts after auditing G4b and
M2-M7: DONE 120, PARTIAL 48, NOT DONE 19, BLOCKED (needs device) 2 (189
rows); (internal record). The 2026-12-19 POCO F3 physical window results are in
`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md`.

### Phase 21 verification status / pending checklist

**Strict verification (commit `169dc67`):** `tools/verify.sh --strict` **26/26
PASS**; `tools/ci/integrations.sh` **PASS (both workspaces)**;
`tools/qemu-ounpu.sh` **PASS (64/64 tokens, 0 fallbacks, max logit difference
`3.290176392e-05`)**; covers `169dc67`, including M2-M7. Plan
Q6 QEMU K-quant result: **EMULATED PASS** (resident 16/16 tokens exact; paged
kernel mode **NOT SUPPORTED**; `k-quants.md` §11); bare-metal physical K-quant run **PASS** (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19-memclk/README.md`). The 2026-12-19 POCO F3 window results are in
`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md`;
remaining physical items below still need an owner-approved window under C21-9
(RAM-only `fastboot boot`, read-only storage, no flash/partition/bootloader/
firmware change, no thermal-policy weakening).
Common alioth setup: `adb exec-out su -c 'cat /sys/firmware/fdt' >
alioth.dtb`; `tools/alioth-bootimg.sh --dtb alioth.dtb --image <Image> --out
target/alioth/<name>.img --cmdline '<bmllm.* tokens>'`; `tools/alioth-run.sh
target/alioth/<name>.img --log <evidence>/<item>.log`.

| Pending item | Exact command / script | Status |
|---|---|---|
| Strict verification (commit `169dc67`) | `tools/verify.sh --strict`; `tools/ci/integrations.sh`; `tools/qemu-ounpu.sh` | **PASS**: verify 26/26; integrations PASS both workspaces; qemu-ounpu PASS 64/64 tokens, 0 fallbacks, max logit difference `3.290176392e-05`; covers `169dc67`, including M2-M7 |
| Plan Q6 QEMU K-quant reproduction | `tools/qemu-kquant.sh` | EMULATED PASS: resident 16/16 tokens exact vs vector case 1 and hosted aarch64; paged kernel mode NOT SUPPORTED; bare-metal physical K-quant run **PASS** (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19-memclk/README.md`); Android Q4_K_M 4-worker timing prefill 113.6, decode 25.3 tok/s (`android/cpu-ab.log`; `k-quants.md` §11, `b14161b`) |
| Host integration workspaces | `tools/ci/integrations.sh` | **PASS (both workspaces)** on `169dc67`; includes M2-M7; script added `966a787` |
| OUNPU QEMU variant reproduction | `tools/qemu-ounpu.sh` | **PASS** on `169dc67`: 64/64 tokens, 0 fallbacks, max logit difference `3.290176392e-05`; EMULATED (`native-cpu.md` §7.8) |
| Plan G2 re-check on POCO F3 | Android native CPU paired runs (`android/cpu-ab.log`, `android/pab.py`) | **PHYSICAL VERIFIED** (2026-12-19, `android/cpu-ab.log`): prefill 1.03-1.04× on SmolLM2 and Qwen3.5 Q4_0, decode unchanged |
| Android Q8_0x4 repack + chunk-16 vs chunk-64 (kernel-image Q8_0x4 pending) | Android native CPU paired runs (`android/cpu-ab.log`) | **PHYSICAL VERIFIED** Android (`android/cpu-ab.log`): Q8_0x4 repack prefill 1.265×/decode 2.099× at 1 worker, 1.169×/1.015× at 4 workers; chunk16 vs64 at 4 workers 0.894× (chunk64 1.033×) SmolLM2, 0.946× (chunk64 1.030×) Qwen3.5; kernel-image Q8_0x4 PENDING |
| Bare-metal physical POCO F3 K-quant run | Requires bare-metal kernel K-quant image and owner window; Android Q4_K_M 4-worker timing in `android/cpu-ab.log` | **PHYSICAL VERIFIED PASS** (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19-memclk/README.md`): 64/64 tokens, decode 20.0 tok/s |
| OUNPU kernel variant on alioth hardware | Host build `BMLLM_MODEL_PATH=models/stories15M-f32.gguf integrations/ounpu-kernel/mkimage-variant.sh --features embed-model`; alioth board feature forwarding and device script not present; then `tools/alioth-bootimg.sh` + `tools/alioth-run.sh` | **PENDING** (not run in 2026-12-19 window); host build/QEMU EMULATED only; hardware NOT TESTED |
| Android OUNPU CPU and Vulkan adapter on device | Device logs committed (`android/ounpu-*.log`); host build `cd integrations/ounpu-android && ANDROID_NDK_HOME=$HOME/Library/Android/sdk/ndk/28.2.13676358 cargo ndk -t arm64-v8a build --release` | **PHYSICAL VERIFIED** (2026-12-19, `android/ounpu-*.log`): cpu tests 7/7 PASS, timing 36.7/26.0 tok/s; vulkan tests first 6/7 (`1.449584961e-4` > the CPU's `1.43e-4`), now 10/10 PASS on its own `2.2e-4` bound (`2026-12-19-memclk/README.md`), timing 5.8-5.9/5.1-5.2 tok/s; no APK/JNI wiring |
| DSP transport physical Stages 1–4 (then 5–9 native HVX) | No device script yet; host codecs `cargo test -p qcom-ipc` (crate not in the public snapshot); Stage 1–9 gates are an internal record; boot/run with `tools/alioth-bootimg.sh` + `tools/alioth-run.sh` once probes exist | **PENDING** (2026-12-19 window did not cover DSP) |
| Native HVX inference benchmark | No script; requires Stages 1–9 then alioth image/run | PENDING / NOT TESTED |
| Native Adreno 650 compute | No script; not implementable today (vendor firmware/auth/driver stack) | NOT IMPLEMENTED |
| HMX / HTA | None; not supported on SM8250/v66 | NOT SUPPORTED |

Phase 20 hardware checklist (internal record): H20-03 and H20-12 were updated to
PHYSICAL VERIFIED for the 2026-12-19 window; H20-01 (3-boot load timing; the
window has 2 boots) and the remaining items remain PENDING and are not repeated
here.

## Phase 20 — previous status

Branch `phase20` (merged to `main` at the end of each wave once strict
`tools/verify.sh` passed). Evidence classes as before. No Phase 20 item was
physically verified during Phase 20; H20-03 and H20-12 were later physically
verified by the 2026-12-19 Phase 21 window (`benchmarks/results/alioth-baremetal/phase21-hardware/2026-12-19/README.md`), while the remaining H20 items stay PENDING.

| Area (workstream) | What exists | Evidence |
|---|---|---|
| 20A storage (S) | FAT32 cluster geometry, coalesced contiguous reads, buffered 64 KiB GGUF header window, keyed caches with `FileStore::refresh` invalidation; kernel prints `MODEL_LOAD ... mib_s=` (`storage-performance.md`) | HOST TESTED; EMULATED (QEMU virtio-blk 47.5 MiB/s incl. SHA-256, `benchmarks/results/emulated/phase20-qemu/qemu-disk-model-7eb07c8.log`); phone PENDING (H20-01/02) |
| 20B CPU (orchestrator) | Q4_0x4 repack (hosted + kernel, on by default), 4-row-aligned pooled matmul, parallel Qwen3.5 prefill attention and DeltaNet heads; vs CPU-only llama.cpp: prefill ~0.6x, decode 0.82x/0.96x (`cpu-optimization.md`) | HOST TESTED; phone **PHYSICAL VERIFIED** 2026-12-19 (H20-03; `alioth-baremetal/phase21-hardware/2026-12-19/`) |
| 20C numerics/hardening (N, O) | Layer-by-layer Q4_0 comparison: no genuine numerical error (`numerical-validation.md`); Q19-R-01/02/03/05 fixed; pinned model ownership, split fingerprint, lifecycle states | HOST TESTED; EMULATED (model-switch lifecycle) |
| 20D memory (D, K, R, H) | Unified memory ledger + admission control; exact `Session::plan` (now incl. exec-graph bytes); opt-in F16 / Q8_0 KV (attention KV ½ / ~0.27x); recurrent-state checkpoints: Qwen3.5 cancel recovers instead of resetting; thinking history policies (`memory-management.md`, `kv-cache.md`, `recurrent-checkpoints.md`) | HOST TESTED; EMULATED (QEMU); phone PENDING (H20-04/06) |
| 20E execution (E, X, U) | CPU through `backend-api`; prebuilt exec-graph plans for Llama, Granite MoE and Qwen3.5 with a scheduler and counted fallbacks (0 on CPU); OpenUnifiedNPU audit + Android NPU adapter, bit-exact but **not wired** (0.55–1.24 s/token call floor, derived from the audited repository's recorded POCO F3 FastRPC latencies, not measured here) (`execution-graph.md`) | HOST TESTED; no regression in the idle A/B; NPU on phone PENDING (H20-11) |
| 20F paged weights (P) | `crates/paged-weights`: out-of-core weights with LRU/MRU eviction; SmolLM2 and Qwen3.5 paged inference token- and logit-identical to resident (Qwen3.5: 69 MB resident peak vs 425 MB of weights) (`paged-inference.md`) | HOST TESTED (hosted only); bare metal NOT FEASIBLE this phase (H20-09) |
| 20G MTP (M) | Qwen3.5 MTP speculative decoding, token-identical, 76–96% acceptance, not faster on host → default-off (`advanced-architectures.md`, `mtp.md`) | HOST TESTED |
| 20G MoE (E) | Routing, expert descriptors, expert-aware paging/prefetch; Granite 3.1 1B-A400M resident parity vs llama.cpp; large Qwen MoE PENDING (`moe.md`) | HOST TESTED |
| 20H CI (C) | GitHub Actions workflow, `verify.sh --strict`, release real-model parity stage, benchmark provenance classes | Local strict run logs: `benchmarks/results/emulated/phase20-verify/`; **GitHub Actions does not run** (account billing) |

Known limits: the QEMU Qwen3.5 stage boots with `-icount` since
`c853139`, so its 30 s no-sensor emulated budget counts guest instructions;
before that it failed whenever host load slowed TCG (instruction-counted
A/B: `benchmarks/results/emulated/phase20-qemu/icount/`). Phase 20 strict run:
23/23 PASS (`benchmarks/results/emulated/phase20-verify/verify-final-c853139.log`).

## Phase 16–17 — current status

This section describes the integrated `phase17` base (Phase 16 A–F plus
Phase 17 A–D, F; docs-only updates on `p17/h`). Other work is still changing
on `p16/g`, `p16/g2` and `p17/e`; items they will change are marked
`pending: <branch>`. Evidence classes:
**SOURCE VERIFIED / HOST TESTED / EMULATED / PHYSICAL VERIFIED / BLOCKED**.
**Nothing in Phase 16–17 is PHYSICAL VERIFIED yet.** Earlier physical logs
cited below belong to earlier phases or were inputs to planning; they do not
close a Phase 16–17 milestone.

### What exists — Phase 16 (reliability, thermal safety, benchmark integrity, touch, TUI)

| Milestone | What exists on this base | Evidence class |
|---|---|---|
| A — thermal safety and frequency management | Fail-closed `thermal_guard` policy (`crates/benchmark/src/thermal_guard.rs`) wired through `kernel/src/thermal.rs` into infer, chat, bench, soak and TUI; TSENS plausibility validation; opt-in fail-closed EPSS guard (`platform/alioth/src/cpufreq.rs`); uniform refusal/stop diagnostics. Detailed: `docs/phase16/thermal-safety.md`. | HOST TESTED (mocked/policy tests); SOURCE VERIFIED for kernel/alioth wiring; real TSENS/EPSS transition timing **BLOCKED**. TUI chat/bench migration to the shared guard is `pending: p16/g`. |
| B — benchmark provenance and comparison integrity | Schema-v2 `provenance` block with explicit measured/unavailable facts (`crates/benchmark/src/provenance.rs`, `docs/benchmark-schema.md`); build-time capture for hosted/Android/kernel; strict-by-default `tools/benchcmp` with `--historical`, divergence refusal, expanded metrics, regression tests; existing schema-v1 records under `benchmarks/results/` still load. | HOST TESTED for schema/parsers/benchcmp; Android and kernel/user-device provenance capture is SOURCE VERIFIED only (needs a collection window). |
| C — reliability and fault injection | `tools/validate.sh` (default and `--long`): model load/drop leak checks, worker-pool stress, allocator failure, context exhaustion, cancellation, thermal failure simulations, benchmark interruption, USB ACM rings/reconnect, QEMU smoke boots. | HOST TESTED for software/simulated cases; EMULATED for repeated QEMU boots; physical cases **BLOCKED** (marked `NEEDS-DEVICE-WINDOW`). |
| D — touchscreen (FT3658U, GENI SPI, TLMM) | Mock-tested FT3658U report/CRC parser, coordinate transforms, GENI SPI/TLMM logic, `TouchInit` state machine, read-only `bmllm.touch=probe` snapshot decoder, and `bmllm.touch=on` behind a disabled-by-default bootarg (UNVALIDATED clock writes). Matrix: `docs/phase16/touch-support-matrix.md`. | SOURCE VERIFIED + HOST TESTED (mock SPI/probe decoders); physical touch **BLOCKED** — GCC SE4 clock enable, PM8150A L1/L10 RPMh rails, interconnect votes, IRQ routing and chip ACK need hardware validation. |
| E — physical bare-metal TUI | One event-driven loop for QEMU and alioth (`kernel/src/tui_mode.rs`), `InputBackend`/`SerialInput` diagnostic commands, optional touch source, dirty-rect rendering, thermal admission banner, confirmed reboot, `tools/alioth-tui-demo.py` 9-step replay. | HOST TESTED (portrait workflows, input parser, router, dirty-rect tests); EMULATED (QEMU screenshot flow); physical alioth TUI/touch demo **BLOCKED** on an approved window. |
| F — independent audit pass 1 | Audit with 22 findings (F16-01..F16-22), evidence classes and doc-staleness catalogue (internal record). | SOURCE VERIFIED (HOST TESTED where reproduced). Fixes for several findings are `pending: p16/g` (e.g. F16-03/04/05/16/18/19/20 and TUI guard migration) and `pending: p16/g2` (F16-06/07, sampled-hash script); they are not on this base. |

### What exists — Phase 17 (storage, filesystem, models, persistence, boot feasibility)

| Milestone | What exists on this base | Evidence class |
|---|---|---|
| A — storage contracts, GPT, UFS feasibility | Frozen `crates/block-device` and `crates/storage-api` reviewed unchanged; read-only `crates/gpt` with hostile-input bounds; UFS feasibility review, hardware dependency map and the owner-approved four-load `bmllm.ufs=probe` snapshot path. Detailed: `docs/phase17/storage-ufs.md`. | Contracts review and UFS feasibility SOURCE VERIFIED; GPT HOST TESTED; physical UFS probe **BLOCKED** on an owner-approved window; physical UFS backend **BLOCKED** (link ownership, DMA/SMMU mapping, bounded recovery, plaintext partition). |
| B — FAT32 + virtio-blk + disk tooling | In-tree `crates/fs-fat32` `FileStore` (atomic replace, VFAT names, dirty-mount recovery, torn-write tests), `tools/mkdisk` raw FAT32 image builder, QEMU virtio-blk driver (`platform/qemu-virt/src/virtio_blk.rs`), opt-in `BMLLM_DISK_IMAGE` flags. Detailed: `docs/phase17/filesystem.md`. | HOST TESTED (filesystem corrupt/torn-write suite, mkdisk, DMA layout); EMULATED PASS for `tools/qemu-disk.sh` selftest + persisted file across reboot. |
| C — model store, integrity, bounded loading, streaming | `crates/model-store` catalogue, header-only `inspect`, streaming SHA-256 with sidecar states, alignment/budget-checked load; hosted `bmllm models list\|inspect\|verify`; `bmllm.model=<path>` bootarg; host-only paged tensor-block cache prototype and benchmark. Detailed: `docs/phase17/model-loading.md`. | HOST TESTED (catalogue/inspect/verify/parity/paging, exact tokens vs fully loaded); EMULATED PASS for QEMU load from FAT32 virtio-blk disk with verified sidecar and 64/64 reference tokens (`tools/qemu-disk-model.sh`); streaming prototype not in default paths. |
| D — versioned crash-safe persistence | `crates/persist`: CRC-framed versioned records, explicit newer-version refusal, quotas, quarantine, `write_atomic` ordering, conversation/settings/history/log adapters, crash injection at every `FileStore` mutation; host `bmllm data <dir> list\|show\|gc` over a `std::fs` `FileStore`. Detailed: `docs/phase17/persistence.md`. | HOST TESTED (round trips, migration, corruption, quotas, simulated reboot and crash injection over `MemStore`); EMULATED only for the raw disk selftest; a full `persist::Store` reboot over virtio-blk is not yet wired/run (**BLOCKED** on integration). |
| E — TUI model selection and storage management | Not implemented on this base (the TUI has existing `/model`-style chat commands only). A design for Models/Storage sub-tabs, hosts and error states is on `p17/e`. | **pending: p17/e** (design document on branch; implementation not on this base). |
| F — persistent-boot proposal and audits | Proposal (internal record): recommends RAM-only boot plus future host-staged model over USB, defers inactive-slot installation, lists the three owner approvals and recovery steps; licensing/reliability review. | SOURCE VERIFIED; any persistent installation or physical storage access **BLOCKED** pending separate owner approvals; nothing installed. |

### Blocked items and why

1. **Phase 16 physical acceptance window** — no owner-approved device window
   has been run for Phase 16 milestones: thermal guard over-temperature/rapid
   rise/sensor-loss/cool-down behavior, EPSS transition timing, touch probe and
   `bmllm.touch=on` validation, the 9-step alioth TUI/touch demo and confirmed
   reboot, USB disconnect/reconnect edge cases, and repeated boot stress.
   `docs/phase16/ACCEPTANCE.md` is an orchestrator deliverable and is not on
   this base.
2. **Physical touchscreen** — source/host-tested only; GCC SE4 clock enable,
   PM8150A L1/L10 rails, interconnect votes, IRQ routing and FT3658U ACK on
   hardware are unverified. Default touch path is off (`bmllm.touch=probe` is
   read-only; `bmllm.touch=on` is UNVALIDATED).
3. **Physical UFS** — no driver, no DMA/SMMU ownership proof, no approved
   plaintext partition, no write path. The next physical step is only the
   four-register read-only snapshot (`bmllm.ufs=probe`) in an approved window.
4. **Persistence acceptance item 4 integration** — crash injection and
   old-or-new replacement pass on host `MemStore`/`FileStore`, and QEMU proves
   raw file persistence across reboot, but `persist::Store` has not yet been
   exercised over the QEMU FAT32/virtio-blk `FileStore` across a reboot.
5. **Schema-v2 collection on a device/emulator** — Android and kernel
   provenance capture paths are SOURCE VERIFIED only; their on-phone
   records are pending a window.
6. **Branch work not yet integrated** — `p16/g` and `p16/g2` carry remaining
   Phase 16 audit fixes and the sampled-hash check wrapper; `p17/e` carries the
   TUI models/storage design. Nothing from a persistent-boot installation
   path is approved or installed.

### Physical tests still needed

1. Owner-approved Phase 16 alioth window: run the acceptance sequence once
   `docs/phase16/ACCEPTANCE.md` is published — validate the fail-closed thermal
   policy and EPSS guard under a controlled run (including cool-down and
   stop-reason telemetry), the read-only `bmllm.touch=probe` snapshot, then
   (only if separately approved) `bmllm.touch=on` bring-up; run the 9-step
   `tools/alioth-tui-demo.py` demo (System Overview, chat + on-screen keyboard,
   multi-turn, cancel, `/help` scroll, benchmark, diagnostics, config adjust,
   confirmed reboot); exercise USB disconnect/reconnect and repeated boot
   stress; collect schema-v2 Android/bare-metal provenance records.
2. Owner-approved Phase 17 UFS window: first record a normal stage-2 RAM boot
   without the token, then one boot with `bmllm.ufs=probe` and record the
   pre-read marker plus `CAP`, `VER`, `HCS`, `HCE`; stop if inconclusive. Do
   not attempt reads or writes.
3. Any future physical persistence/storage trial requires separate explicit
   owner approval for the exact medium, scope and rollback as listed in the persistent-boot proposal (internal record); none is approved, and
   `userdata`/Android partitions are never touched.

---

## Historical status (pre-Phase 16 — retained for record)

The sections below are the original Phase 0–15 status reports, kept for
history. They describe earlier baselines (including the 12-stage
`verify.sh`, HostDevelopment/Emulated/PhysicalDevice levels and pre-Phase-16
claims); they are superseded by the Phase 16–17 section above. In particular,
later phases did produce physical alioth logs after the Phase 0-only
statements below; see the current section.

## 0. Phase 14 — TUI 2.0 & Inference Observatory (latest for that phase)

The full report, spec and audit (19 findings, all resolved) are internal
records.

* TUI 2.0: Chat / Benchmark / System / Config tabs, portrait + landscape,
  4 themes, UTF-8 + optional CJK font, slash commands, real benchmark runner
  with CRC-verified serial export, live telemetry (N/A when not measured),
  transactional settings, persistent multi-turn conversations with honest
  cancel semantics. Same features in the Android app (Compose, emulator).
* Host multi-worker decode, same-window vs `51baa87` (HostDevelopment):
  stories15M ×2.0, SmolLM2 ×1.3–1.7, TinyLlama ×1.1–1.5 at 4 workers;
  1 worker unchanged. QEMU: no claimed change.
* Fixed a real lost-wake-up deadlock in the hosted thread pool (shared by
  the Android app) and a missing `dsb ish` before `sev` in the bare-metal pool.
* Still **no PhysicalDevice evidence**; alioth boot and physical touch remain
  blocked exactly as in §6 — the UI redesign does not change that.

## 1. What was implemented

| Area | Where | State |
|---|---|---|
| Frozen platform/compute contracts | `crates/platform-api`, `crates/compute` | done |
| GGUF reader (bounded, fuzzed) | `crates/model-format` | done |
| Tokenizers: SentencePiece (llama) + GPT-2 byte-level BPE | `crates/tokenizer` | done |
| Llama decoder: RMSNorm, RoPE, GQA, SwiGLU, KV cache, batched prefill, sampler (greedy/temp/top-k/top-p) | `crates/inference-core` | done |
| F32 / F16 / Q8_0 / Q4_0 | `crates/compute`, backends | done |
| Scalar reference backend | `backends/scalar` | done |
| AArch64 NEON + DotProd(SDOT) + FP16 backend, runtime-detected, I8MM never assumed | `backends/aarch64` | done |
| OpenUnifiedNPU audit (pinned `5c1e160`; no freestanding-reusable code) | `docs/ounpu-audit.md` | done |
| Freestanding kernel: Image header, EL2→EL1, vectors, MMU, heap, GICv3, timer, PL011, PSCI SMP WorkerPool, FDT | `kernel/`, `platform/qemu-virt` | done (QEMU) |
| Kernel modes: selftest / infer / tui / bench | `kernel/src` | done (QEMU) |
| Framebuffer TUI (Spleen font, dirty-row rendering, 5 screens, panic screen) — superseded by TUI 2.0 (§0) | `crates/tui`, `drivers/framebuffer` | done (host + QEMU ramfb) |
| Touch gestures, virtual QWERTY keyboard, event queue, transforms | `crates/tui/src/input`, `crates/touch-transform` | done (host + QEMU virtio-tablet) |
| virtio-mmio input driver | `drivers/input` | done (QEMU) |
| FocalTech FT3658U (alioth) touch report driver + GENI SPI + TLMM + RPMh rail votes | `drivers/input`, `drivers/sm8250`, `platform/alioth/src/touch.rs` | **PHYSICAL VERIFIED** 2026-12-16 with `bmllm.touch=on` (see `docs/phase16/touch-support-matrix.md` §7) |
| Read-only TSENS thermal + EPSS frequency + ThermalGate | `drivers/sm8250`, `crates/benchmark` | done (host-tested) |
| Alioth board: simple-framebuffer @0x9c000000, ramoops log, watchdog (disabled by default) | `platform/alioth` | build-only |
| RAM-only boot image builder (never runs fastboot) | `tools/alioth-bootimg.sh`, `docs/deployment.md` | build-only |
| Android app (Compose: Chat/Benchmark/Settings) + JNI over the same core | `apps/android`, `platform/android` | done (emulator) |
| Scripted headless Android benchmark matrix | `tools/bench-android.sh` | done (emulator) |
| Benchmark runner, schema v1, SHA-256, stats, comparison tool | `crates/benchmark`, `tools/benchcmp` | done |
| Hardware capability matrix (read-only device inspection) | `docs/hardware/` | done |
| Independent audits (2 passes + Phase 14 audit) | reports not published | done |

## 2. What builds

`tools/verify.sh` — 12/12 PASS (on `integration`, and again on `phase14`):
fmt · clippy `-D warnings` · workspace tests · no_std core for
`aarch64-unknown-none` · kernel clippy · qemu-virt clippy · alioth clippy/build
· tools safety guard (no flash/erase/dd) · kernel build · QEMU smoke · QEMU
inference parity · Android library (`aarch64-linux-android`).
Also: `apps/android/build-release.sh` → signed release APK (arm64-v8a, R8, not
debuggable, no INTERNET/storage permissions).

## 3. Verified on host (HostDevelopment)

- Token-for-token parity with llama.cpp (pinned `5f5aa6d`), greedy, 64 tokens,
  scalar **and** NEON backends, workers 1 and 4: stories15M & stories260K ×
  F32/F16/Q8_0/Q4_0, TinyLlama-1.1B × Q8_0/Q4_0, SmolLM2-135M × Q8_0/Q4_0
  (12 model/quant cases × 2 backends, all identical). Re-run by the
  orchestrator after every core merge.
- Tokenizers: 11 SPM + 15 BPE prompts identical to `llama-tokenize`; 424
  adversarial strings in a BPE differential; 15 adversarial SPM prompts.
- GGUF parser: ~62.6 M mutation-fuzz iterations, 0 panics; truncation at every
  byte offset returns `Err`.
- Zero allocation per decoded token; context exhaustion; cancellation
  mid-chunk with retry; f64 reference model tests.

## 4. Verified under QEMU (Emulated)

- Kernel boots without Linux on `virt` (GICv3, cortex-a57/a72/a76, `-smp 1..4`),
  self-tests pass (allocator, timer IRQ, NEON state preserved across IRQ,
  SMP WorkerPool, CPU-feature decode).
- `infer`: stories15M Q4_0 embedded in the kernel generates the **same 64 token
  ids as llama.cpp** with 1 and 4 cores.
- `tui`: ramfb display shows Home and Chat; the prompt is typed by QMP tablet
  taps on the on-screen keyboard; streamed output with measured stats.
- `bench`: schema-v1 JSON, `boot_env=qemu-virt`, `evidence=emulated`.

## 5. Verified on physical hardware

**Only Phase 0 read-only inspection** of the POCO F3 under Android (SoC/board
ids, memory map, PSCI/GIC/timer, panel, FocalTech touch on `spi1.0`,
continuous-splash framebuffer, ramoops, watchdog). Nothing was booted, flashed
or written on the device. Milestones B and C are **not** complete.

**First bare-metal boot (2026-12-16)**: RAM-only `fastboot boot` of the
alioth stage-1 image succeeded on the POCO F3: full diagnostic screen, panel
XRGB8888, entry at EL1, DTB in x0 (board match true), boot CPU Kryo 585
Silver, CNTFRQ 19.2 MHz, no watchdog reset while held. ramoops not recovered
because the manual reset is a cold boot. Details:
`docs/hardware/alioth-first-boot.md`. **Stage 2 + inference also ran on the
phone**: MMU, heap (22 reserved regions excluded), GICv3, timer, screen
console, stories15M `INFER PASS` with reference-identical tokens, prefill
77.4 / decode 21.5 tok/s on one Silver core at ABL clocks. **USB CDC-ACM serial
also works on hardware** (`bmllm.usb=acm bmllm.smmu=usb-bypass`): the Mac
gets `/dev/tty.usbmodem*` and receives the full stage-2 console. It needed a
QSCRATCH VBUS-valid override and an SMMU identity path for USB SID 0 (the
apps SMMU faults unmatched streams and the firmware resets the SoC). **All 8
cores run bare-metal** (`bmllm.smp=on`): stories15M prefill ~600 / decode
~187 tok/s (vs 76 / 21 on the boot core alone), reference-identical, at ABL
clocks (`benchmarks/results/alioth-baremetal/2026-12-16-smp/`). Test runs are
fully unattended (`tools/alioth-run.sh` + failsafe bootargs). **Max CPU
clocks** (`bmllm.cpufreq=max`, EPSS PERF_STATE; ABL had left Gold/Prime at
their lowest 710/844 MHz): prefill ~1206 / decode ~330 tok/s, and a 60 s
soak held ~305 tok/s at 58-59 C with 0 token mismatches
(`benchmarks/results/alioth-baremetal/2026-12-16-cpufreq/`). **SmolLM2-135M runs bare-metal** with all 64 tokens identical to
llama.cpp; after moving the main program to the Prime core, using only
the A77 cores, parallelising attention and emitting NEON loads as LD1/ST1
(the bare-metal target's `+strict-align` had turned them into byte loads)
it decodes at ~182 tok/s, faster than Android's ~125; stories15M ~1190
tok/s (`benchmarks/results/alioth-baremetal/2026-12-16-cores/`,
`-strict-align/`).
**Bare-metal chat:** `bmllm.mode=chat` runs SmolLM2-135M-Instruct as a
multi-turn chat typed over USB serial (`tools/alioth-chat.py`), streamed to
serial and to the neon screen console (~86 tok/s, ~70 at 365 tokens of
context; `benchmarks/results/alioth-baremetal/2026-12-16-chat/`, `-cores/`).

**Android baseline (2026-12-15, `abdcb8e`)**: `tools/bench-android.sh` ran on
the POCO F3 — SmolLM2-135M q4_0 w1 decode 67.8 tok/s, prefill 144 tok/s
(`benchmarks/results/android/2026-12-15/`). Multi-worker runs were 3–10×
*slower* than w1; root cause and fix (branch `phase15-android-scaling`) in
`docs/performance/multicore-scaling.md` §10. Re-measured on the phone in the
same session: w4 decode 9.9 → 131.5 tok/s (1.95× over w1), full 48-cell
matrix in `benchmarks/results/android/2026-12-15-phase15/`. Pooled attention
(Phase 15b) then restored scaling at p1024: w4 decode 28.0 → 66.0 tok/s
in a same-session phone A/B (`multicore-scaling.md` §11).

## 6. Remaining blockers

1. **Phone unplugged** (owner's choice) — blocks the Android baseline, the
   RAM-only boot, physical display and every PhysicalDevice measurement.
2. ~~**Physical touchscreen**~~ — resolved 2026-12-16: with `bmllm.touch=on`
   the kernel votes the SE4 GCC clocks and the PM8150A L10C/L1C rails (RPMh,
   vendor-DT values) and the owner drove the TUI by touch on the phone. Still
   open: GIC interrupt delivery (polled edge latch is used), interconnect votes
   (not needed at 4.8 MHz), multi-finger/swipe not measured on hardware.
3. **Unverified boot assumptions** (first boot will tell): entry EL, x0 = DTB on
   the `fastboot boot` path, whether the APSS watchdog is armed at handoff
   (~20 s bark), framebuffer byte order, TSENS/EPSS enabled at handoff.
4. **Frequency equivalence**: bare metal runs at whatever clocks ABL leaves
   (no DCVS); Android runs its governor. Unless equalised, results are an
   end-to-end platform comparison, not pure OS overhead.
5. Accelerators (Hexagon/Adreno) not started — out of scope for the CPU-only
   primary benchmark by design.

## 7. Required user actions (phone day)

1. Reconnect the POCO F3, authorise USB debugging, battery > 50 %.
2. Android baseline (done at `abdcb8e` and after the worker fix):
   `tools/bench-android.sh --serial <serial> --model models/smollm2-135m-q4_0.gguf`
   (installs the release APKs, pushes the model; never changes settings/root).
3. Extract your own DTB: `adb exec-out su -c 'cat /sys/firmware/fdt' > alioth.dtb`.
4. Build: `tools/alioth-bootimg.sh --dtb alioth.dtb` → `target/alioth/bmllm-alioth-boot.img`.
5. Approve and run yourself, after reading `docs/deployment.md`:
   `adb reboot bootloader` then `fastboot boot target/alioth/bmllm-alioth-boot.img`
   (RAM-only; **never** `fastboot flash`). Recovery: hold power 10–15 s.
6. After returning to Android, collect the log:
   `adb shell su -c 'cat /sys/fs/pstore/*'`.

## 8. Reproduce

```sh
tools/models/fetch.sh            # pinned models (git-ignored)
tools/verify.sh                  # 12-stage gate
tools/models/parity.sh           # llama.cpp parity (builds pinned llama.cpp)
tools/qemu-infer.sh              # bare-metal inference parity under QEMU
tools/qemu-tui-shot.sh           # TUI screenshots -> target/qemu-shots/
tools/qemu-bench.sh              # emulated bench JSON
apps/android/build-release.sh    # release APK
cargo build --release -p platform-hosted -p benchcmp
target/release/bmllm run --model models/stories15M-q4_0.gguf --prompt "Once upon a time" -n 64
target/release/benchcmp --out benchmarks/report benchmarks/results
```

## 9. Benchmark results that exist

Full tables: `docs/benchmark-report.md`; raw schema-v1 JSON:
`benchmarks/results/`; generated report/CSV/SVG: `benchmarks/report/`.
84 genuine records — 74 HostDevelopment, 4 QEMU (Emulated), 6 Android
Emulator (Emulated). **0 PhysicalDevice records.** The primary comparison
(Android app vs physical bare metal on the POCO F3) is **not yet measured —
physical device required**; speedups are N/A, never estimated.

Selected medians (5 reps + 1 warm-up; prompt 128 / gen 128 unless noted):

| model | where | evidence | workers | prefill tok/s | decode tok/s |
|---|---|---|---:|---:|---:|
| SmolLM2-135M Q4_0 | Mac host | HostDevelopment | 2 | 773.5 | 255.1 |
| TinyLlama-1.1B Q4_0 | Mac host | HostDevelopment | 4 | 133.5 | 55.8 |
| stories15M Q4_0 (p32/g16) | freestanding kernel, QEMU TCG | Emulated | 4 | 464.0 | 144.6 |
| SmolLM2-135M Q4_0 (p128/g32) | Android Emulator app | Emulated | 1 | 550.4 | 260.2 |

Cross-platform functional parity: 18/18 groups produced identical token ids
across host, QEMU bare metal and the Android emulator app.

Observations to check on the phone (not conclusions):
- Host decode is fastest at 2 workers for SmolLM2 and drops at 4–8 (small
  model, pool overhead, Mac efficiency cores).
- On the Android **emulator**, decode collapses with more workers (260 → 91 →
  30 tok/s for w1/w2/w4 at p128). Likely an emulator vCPU-scheduling artifact,
  but the Android edition uses the same hosted thread pool on the phone, so
  worker scaling must be validated there first.
