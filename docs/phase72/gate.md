# Release gate, 28 December 2026

`tools/release-gate.sh` on this branch with the int8 cache of `9b70f17b`.

| Stage | Result |
|---|---|
| Clean work tree, one OpenUnifiedNPU revision | Pass |
| `cargo deny`, `cargo audit` | Pass |
| `verify.sh --strict` | Pass: 3344 tests passed, 0 failed, 56 ignored; QEMU, kernel and Android stages pass |
| OUNPU tests, its kernel in QEMU, both JNI libraries | Pass |
| Privacy and secret scan | Failed first, passes after the fix |

The scan found a temporary folder of the build machine in the `command` field of `docs/phase71/quantized-before.json`. The folder was removed from that field, and the scan was run again on the commit that holds this page. The other stages were not repeated: only that field and this page changed.

The gate tests no device. Phone runs are in the [report](README.md#12-storage-and-heat).

## 29 December 2026, `014d58cf`

With the leaner window and the lab's state copy: every stage passes, the scan included, in one run. `verify.sh --strict`: 3346 tests passed, 0 failed, 56 ignored. Only this section was added afterwards.

## 29 December 2026, `abcc05df` and `2eb815fd`

With RULER, the agent's context modes and the phone's 32K and heat runs. At `abcc05df` `verify.sh --strict` passes: 3347 tests passed, 0 failed, 56 ignored. The OUNPU integration tests failed: two Android lock files lacked `openai-api`, a crate of this repository that the hosted crate now uses. `2eb815fd` adds it to both. There every other stage passes with `tools/release-gate.sh --fast`. `verify.sh` was not repeated: only the two lock files changed, and its Android build had already written and used the same lock.
Afterwards only this page and `fuzz/Cargo.lock`, which missed two crates of this repository and is not part of the gate, changed.

## 29 December 2026, `f6a8d548`

With the end of a prompt reading every page in `horizon`, and the Balanced profile on `quantized`: every stage passes in one run of `tools/release-gate.sh`. `verify.sh --strict`: 3350 tests passed, 0 failed, 56 ignored. Only this section and the phone's figure at 32,686 tokens in the report were added afterwards.
