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

## Proposed work

These are proposed acceptance criteria, with no committed release dates.

| Phase | What would demonstrate progress |
|---|---|
| 51 | Sustain a 60-minute Android run within thermal stops and publish the temperature trace |
| 52 | Demonstrate repeatable Adreno gains over CPU with matching outputs on a named workload |
| 53 | Establish Hexagon access and measure a verified offloaded operation |
| 54 | Reach at least 90% strict app-generation accuracy and report an independent evaluation |
| 55 | Run a split model on two physical phones and compare logits with a full reference |
| 56 | Restore distributed KV state after restart and verify the continuation |
| 57 | Rebalance work after worker loss and rejoin without duplicate output |
| 58 | Establish Joyeuse ownership, handoff and recovery evidence before attempting a RAM boot |
| 59 | Repeat security, compatibility, endurance and failure-injection checks on a clean candidate |
| 60 | Consider a stable release after mandatory gates and owner approval |
