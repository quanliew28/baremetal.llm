# Development roadmap

## Delivered in the Alpha 2 source tree

| Milestone | Evidence |
|---|---|
| 36–39 | [Phone API](phase36/OPENAI-API.md), [application builder](phase38/README.md) and [original program trials](phase39/README.md) |
| 40–44 | [Board inventory](phase40/README.md), [adaptive scheduling](phase42/README.md), [model partitioning](phase43/README.md) and [prefix reuse](phase44/README.md) |
| 44.5–47 | Worker deadlines, thermal rechecks, [Adreno measurements](PERFORMANCE.md), [USB shard transport and prompt replay](DISTRIBUTED.md) |
| 48–50 | Scheduling policies, test hardening, [device validation](phase50/README.md) and [public integration](https://github.com/quanliew28/baremetal.llm/pull/7) |
| Joyeuse M3-B.3 | [Host validator](PORTING.md) merged separately. Runtime evidence outstanding |

Earlier milestones and their original constraints are in the [status archive](STATUS.md).

## Results from Phases 51–54

The [validation report](phase54/README.md) includes the scripts, trace, scores and test conditions.

| Phase | Result and remaining work |
|---|---|
| 51 | Completed an hour of paced Android inference. Active speed declined 13.3%, above the 10% target |
| 52 | Q4 texel decode beat global loads by 4.0% and 8.8% on Alioth. The target of beating CPU remains open |
| 53 | Verified exact HVX INT8 execution through an external probe. CPU was faster |
| 54 | Passed 200/200 counter cases and 7/10 separate requests. General generation still needs work |

## Phases 55–57 on one phone and a Mac

| Phase | [Distributed inference results](DISTRIBUTED.md) |
|---|---|
| 55 | USB and wireless ADB matched the full reference. Two physical phones remain untested |
| 56 | Both workers restored their F32 KV partitions after a process restart. The continuation reused five positions |
| 57 | A dropped remote worker triggered local takeover. The next request returned to the phone with no repeated result |

## Phase 58 on POCO F3

[Fixed-workload memory sizing](PERFORMANCE.md#phase-58-on-alioth) reduced combined KV and scratch allocation by 53% with matching output in QEMU and RAM-only Alioth inference. The original Joyeuse ownership, handoff and recovery work remains deferred. It is still required before attempting a Joyeuse RAM boot.

## Phase 59 candidate audit

The [audit report](phase59/README.md) covers clean builds, scanner failure handling, optional app features, repeated inference and worker recovery. Physical cable removal remains untested. Publishing a stable release still needs a decision from the owner.

## Phase 60 release decision

**28 December 2026 · Hold stable publication.** Keep `0.1.0-alpha.2` as a developer preview. The [Phase 59 audit](phase59/README.md) supports repeatable inference on the tested hardware. Interfaces can still change between builds, and the recovery trial stopped a client process while the USB cable stayed connected. We cannot promise recovery after physical disconnection.

| Target | Scope of the preview |
|---|---|
| POCO F3 (Alioth) | Build locally for RAM boot on an unlocked phone. The 10-minute inference test does not establish overnight reliability or calibrated thermal limits. |
| Other phones | No bare-metal support claim. Joyeuse remains host validation only. |
| Hosted CLI and QEMU | Check the packaged host tool and emulated ARM64 image separately from phone results. |
| Android | A developer-signed APK is for testing only. Exclude it from consumer distribution. |

For a stable proposal, document which interfaces will remain compatible and which recovery behaviors users can rely on. Either verify physical USB reconnection or explicitly exclude it from the guarantee. A second phone is unnecessary for an Alioth-only scope.

Before publication, select the version, repeat the [candidate audit](RELEASE.md#candidate-audit) on the exact commit, and verify the [staged artifacts](RELEASE.md#4-verify-artifacts-before-asking-for-publication-approval). Record owner approval for the tag and the specific files to distribute. A successful build alone authorizes neither.

## Phases 61–76: context memory

[Final report](phase72/README.md). Status on 28 December 2026: working on the host. `full`, `quantized`, `horizon` and `sliding` also ran on a POCO F3; the rest has not. Nothing is on by default: without a choice, a session uses the full cache as before. Start with [Context memory](CONTEXT-MEMORY.md).

| Phase | Result | Verified |
|---|---|---|
| 61 | One interface for all context memories, with a budget per kind of memory | Host |
| 62 | F16, int8 and experimental int4 rows, keys and values independent | Host |
| 63 | [Paged history](HORIZON-KV.md) in RAM or in files | Host; no physical storage |
| 64 | Choosing pages by the attention their keys would get | Host |
| 65 | Read-ahead and write budgets. Cooperative, on the calling thread | Host |
| 67 | [Factual memory](phase67/README.md) as text records | Host, experimental |
| 68 | [Hybrid](HYBRID-MEMORY.md) of pages and records, 64, 128 and 256 MiB budgets | Host, experimental |
| 69 | [Saved sessions](SESSION-PERSISTENCE.md), only with consent, not encrypted | Host |
| 70 | NEON kernels, four queries at a time | Host and POCO F3 |
| 71, 76 | [Benchmarks](CONTEXT-BENCHMARKS.md) and `bmllm context-lab` | Host |
| 72, 74 | Context Manager in the [terminal UI](phase74/README.md), [Android app and web chat](phase74/ANDROID.md) | Host tests |
| 73, 75 | Checked configurations, profiles, Auto, switching with rollback | Host |

Open before any of this can become a default: RULER with enough prompts (a short run found `quantized` equal to the full cache and `horizon` clearly worse with Granite), and long runs of the remaining modes on POCO F3.
