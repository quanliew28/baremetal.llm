# Phase 59 candidate audit

The audit covered the Alpha 2 source tree on an ARM64 Mac and one POCO F3 on 27 December 2026. The starting public commit was `50a2fc9`. The final RAM boots used a clean build of `ada8667` from the candidate branch. The candidate includes the fixes below. The [release guide](../RELEASE.md#candidate-audit) explains how to repeat the host checks. No stable version was tagged or published.

## Findings and fixes

| Finding | Change | Verification |
|---|---|---|
| Overlapping flight recorder writers could mix a core ID with another event’s data | Writers claim a slot once and skip busy or stale slots. Interrupts never wait. The error indicator still updates | Added deterministic contention and stale-writer tests. The nine recorder tests passed 1,000 consecutive runs |
| A mistyped stage filter could return success without running a check | An empty selection returns 2. Candidate mode rejects filters | Tests cover a nonexistent name, an invalid expression and a partial candidate |
| Scanner crashes or incomplete reports could be mistaken for clean output | Propagate scanner and pipeline errors. Reject missing Gitleaks reports and malformed findings | Tests simulate failed commands and invalid output for tree and history scans |
| Optional app screens failed Clippy under Rust 1.101.0 | Remove two redundant callback borrows. Check the combined feature set in public CI | The app-screen suite passed on the corrected tree |

The dependency audits found no known vulnerabilities in the root and Android lockfiles at the time of the run. Dependency policy checks allowed duplicate versions in four root dependency families and one Android family. The unsafe-code inventory stayed within its baseline. The tracked tree and isolated candidate history passed the privacy scan using the project allowlist. Scanners and dependency advisories cannot prove the absence of vulnerabilities.

## Compatibility and failure recovery

- Host checks covered ARM64 builds, x86-64 Linux cross-target linting, optional Tap screens, Android ARM64 JNI symbols, storage, numerical parity and freestanding builds. Linux cross-target linting alone provides no Linux runtime evidence.
- QEMU covered repeated startup, fixed-workload inference, model switching, Qwen3.5, FAT and exFAT model reads, saved chats and touch-driven apps.
- All 18 long reliability checks passed, including 100 SmolLM2 load/drop cycles, worker pools of one to eight workers, allocation failures, cancellation, missing or overheating sensors, interrupted benchmarks, USB queue faults and ten QEMU smoke boots.
- Synthetic load, generate and unload loops returned to the initial live allocation after each cycle in runs of 10, 100 and 1,000 cycles. The separate storage tests exercised catalogue refresh, cancelled uploads, handover and full storage.

## Endurance evidence

**Mac.** The host endurance test used the starting public commit. A [30-minute host run](host.csv) completed 720,998 decode steps with no token mismatch. It used SmolLM2 135M Instruct Q4_0, four workers, a 128-position context and repeated greedy 32-token replies to `hello`. Other builds ran concurrently, so the rates are unsuitable as a performance baseline.

**POCO F3.** A [RAM-only run](soak.txt) of Stories15M Q4_0 completed 6,204 iterations in 600.1 seconds. Each iteration generated 64 tokens. The first sequence matched the independent reference and all subsequent sequences matched the first. The thermal guard recorded 600 samples, a 49.6 °C peak, zero invalid samples and zero throttling events. The sensor retains the [Phase 58 calibration limitation](../PERFORMANCE.md#phase-58-on-alioth). A [second RAM boot](recheck.txt) matched all 64 reference tokens. Both runs returned to Android. The ten-minute run used four workers and default clocks, with the watchdog, reset failsafe and a 720-second deadline.

Check the saved evidence without touching a device. The Phase 58 baseline supplies the original memory comparison.

```sh
python3 -B tools/phase58/compare.py docs/phase58/baseline.txt docs/phase59/recheck.txt \
  --soak docs/phase59/soak.txt --soak-seconds 600
```

**Worker loss.** Before the recorder fix, the [USB recovery trial](recovery.json) interrupted the last-stage client mid-request. The Mac resumed locally and the phone rejoined for the next request. Both outputs matched full-model logits. See [reproduction steps](../DISTRIBUTED.md#mac-and-poco-f3-results).

## Remaining release decisions

The USB tests exercised simulated disconnects and a real client process interruption. Physical cable removal and reattachment during a run remain untested. A second phone, overnight operation, calibrated thermal measurements and Joyeuse RAM boot are outside this evidence. Review these limits against the intended support scope before approving a release.
