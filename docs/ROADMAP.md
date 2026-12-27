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

## Proposed work

These are proposed acceptance criteria, with no committed release dates.

| Phase | What would demonstrate progress |
|---|---|
| 60 | Consider a stable release after mandatory gates and owner approval |
