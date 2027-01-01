# baremetal.llm documentation

Start with the [quick start](QUICKSTART.md) to generate a reply on a computer. A phone is optional. The [compatibility guide](COMPATIBILITY.md) covers model formats, supported platforms and toolchains.

| What do you want to do? | Start here | Then read |
|---|---|---|
| Run a model | [Choose weights](../models/README.md) | [Inference](inference.md) · [Android](android.md) |
| Try a freestanding kernel | [QEMU and host builds](QUICKSTART.md) | [Kernel](kernel.md) · [Chat interface](tui.md) |
| Boot a POCO F3 | [Hardware evidence](PORTING.md) | [Recovery](RECOVERY.md) · [RAM-only deployment](deployment.md) |
| Hold long conversations in little memory | [Context memory](CONTEXT-MEMORY.md) | [Benchmarks](CONTEXT-BENCHMARKS.md) · [Saved sessions](SESSION-PERSISTENCE.md) |
| Use the phone as a server | [API setup](API.md) | [Distribute work](DISTRIBUTED.md) |
| Build a Tap app | [Builder](phase38/README.md) | [Original programs](phase39/README.md) · [Evaluation](phase54/README.md) |
| Compare backends | [Performance guide](PERFORMANCE.md) | [Methodology](benchmarking-methodology.md) · [Thermal guard](thermal.md) |
| Trace inference | [Architecture](ARCHITECTURE.md) | [Compute kernels](kernels.md) · [Platform contracts](M3B2-BOOT-CONTRACT.md) |
| Diagnose a problem | [FAQ](FAQ.md) | [Troubleshooting](TROUBLESHOOTING.md) · [Security](../SECURITY.md) |
| Contribute or release | [Contributing](../CONTRIBUTING.md) | [Release guide](RELEASE.md) · [Changelog](../CHANGELOG.md) |

## Reading the evidence

Use the [candidate audit](phase59/README.md), [device results](phase54/README.md) and the [roadmap](ROADMAP.md) first. The [status archive](STATUS.md), numbered phase directories and benchmark records describe specific revisions. A passing host test exercises software contracts. QEMU tests an emulated machine. Only a run on the named device demonstrates that hardware path. A result for one model, quantization and prompt length does not establish performance for another.
