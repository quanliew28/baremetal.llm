# M3-B.3 — Targeted remediation after independent review

**Status: `REMEDIATION PARTIAL — BLOCKERS REMAIN`**

The host-side profile and FDT findings were addressed. B3 now calls M3-A's actual allocation authority and contains no separate B3 ownership proof. That authority is intentionally unconstructible in frozen M3-A, so no complete contract can currently pass the ownership gate. M3-A map completeness also has no proof-bearing interface. No M3-A file was changed, and no positive ownership or Joyeuse runtime handoff is claimed.

This report documents source remediation and host validation only. It is not an approval and does not authorize hardware initialization, device bring-up or payload execution. The independent review at `docs/M3B3-INDEPENDENT-REVIEW.md` remains unchanged and continues to be the review record for the pre-remediation snapshot; a new independent review is required for these resulting hashes.

## 1. Worktree and preservation

| Item | Value |
|---|---|
| Worktree | `/tmp/joyeuse-m3b3` |
| Branch | `codex/m3b3-validator` |
| HEAD | `1eb316ab9241ce82513066fcc92053fa3e0ef972` |
| Cargo temporary directory | `/home/kenky-super/joyeuse-validation-tmp/m3b8` |
| Cargo target directory | `/home/kenky-super/joyeuse-build/m3b7` |

The pre-existing `ROADMAP.md`, `platform/joyeuse/src/lib.rs`, owner documents, M3-A source, M3-B.2 specification, historical M3-B.3 document and independent review were preserved. No manifest, lockfile, workspace configuration, Alioth, QEMU, shared kernel or driver file was modified.

## 2. Finding-by-finding disposition

| Independent-review finding | Remediation and disposition |
|---|---|
| HIGH — Known handoff claims were not checked against a selected profile | **Addressed at host-policy level; hardware evidence remains UNKNOWN.** B3 now requires one explicit profile policy, `CandidateEl1NonSecureMmuOffScalarSingleCore`, and rejects absent or unsupported IDs. It checks exact execution state, EL, security state, CPU identity encoding, GPR policy, DAIF, MMU, D/I-cache, coherency, FP/ASIMD, secondary-CPU and PSCI policy. It also requires a bounded required-register set and supplied values for CurrentEL, DAIF, SCTLR, VBAR, CPACR and MPIDR, then cross-checks them against profile state. These are policy and host-input checks, not reads or proof of the phone's state. No production snapshot/evidence constructor exists; the candidate profile is not claimed to be supported by Joyeuse firmware. |
| MEDIUM — Custom map was incomplete and separate from M3-A | **Direct authority integrated; positive ownership remains BLOCKED by frozen M3-A.** B3's duplicate RAM/reservation map and both B3 ownership-token types were removed. The contract now uses `memory_model::MemoryMap<N, R>`, `PhysRange` and `MemoryError` from M3-A, and calls M3-A `check_allocatable()` for payload, stack, vector and requested allocation ranges. M3-A `AllocatorOwnershipProof` has a private field and no constructor; `MemoryRegion::new` stores no proof. A well-contained candidate therefore gets `OwnershipEvidenceUnavailable`. M3-A also exposes no map-completeness proof. B3 does not manufacture either proof or infer completeness. A future positive result requires a separately authorized M3-A evidence design and review. |
| MEDIUM — FDT property padding was skipped | **Resolved.** `dtb.rs` verifies all bytes from property payload end to its four-byte boundary are zero and rejects nonzero padding. A regression mutates the compatible property's padding and checks rejection. |
| LOW — FDT v17 `last_comp_version` accepted invalid lower values | **Resolved.** Version 17 now requires `last_comp_version == 16`; the header test rejects zero. |
| LOW — Strings-block alignment was too strict | **Resolved.** Strings offset no longer has an invented four-byte alignment requirement. A regression inserts a byte before the strings block and verifies the bounded FDT remains accepted. Structure and reservation-map alignment checks remain. |

## 3. M3-A integration result and exact blocker

The B3 implementation imports and uses M3-A's real types from `platform/joyeuse/src/memory_model.rs`. It does not duplicate `AllocatorOwnershipProof`, accept provenance as ownership, or create a test-only substitute. Stack geometry is kept separate in `contract_memory.rs`; it checks only nonzero/overflow-safe bounds, 16-byte SP alignment and downward-stack containment. The resulting range must still pass M3-A `MemoryMap::check_allocatable()`.

Static inspection of frozen M3-A establishes:

- `AllocatorOwnershipProof` is a public type with a private sealed field and no constructor.
- `MemoryRegion::new(range, provenance)` always sets its internal ownership proof to `None`.
- `check_allocatable(candidate)` validates region containment and reservations, then returns `OwnershipEvidenceUnavailable` whenever the region has no proof.
- There is no completeness marker or API to establish that all installed/reserved ranges were supplied.

The B3 call path therefore cannot return `ValidatedContract` with the current frozen M3-A API. This is deliberate fail-closed behavior. Creating an allocator proof producer or a complete-map proof would require changing M3-A and resolving missing hardware ownership evidence; both are outside this authorization. The memory acceptance subtask stops at this interface boundary.

## 4. Handoff profile and evidence boundaries

The validator enumerates one **candidate policy profile**: `CandidateEl1NonSecureMmuOffScalarSingleCore`. It is not an assertion that the device or any boot path supplies EL1, Non-secure state, MMU-off, caches-off, or a single-core handoff. No actual Joyeuse profile is established by this implementation.

For host inputs matching that candidate policy, checks include:

- AArch64, EL1 and Non-secure policy values;
- explicitly encoded MPIDR affinity and the snapshot-only GPR contract;
- aligned entry, stack geometry, VBAR and all-masked DAIF;
- MMU off; D-cache and I-cache off; coherency marked not required only for this cache-off policy;
- FP/ASIMD disabled and unused; secondary CPUs parked; PSCI not used;
- CurrentEL, DAIF, SCTLR, VBAR, CPACR and MPIDR supplied as known values, access allowed by the stated mask, and cross-checked against the policy.

The register mask and values are still caller-supplied host evidence. There is no register reader, capture producer, provenance chain or authenticated loader snapshot. A policy check is not `DEVICE-OBSERVED`. `UNKNOWN` remains rejection. The exact runtime EL/security state, affinity, system-register values/access, MMU/cache state, selected DTB, physical mapping, ownership and recovery path remain `UNKNOWN`.

## 5. FDT supported profile and limits

The parser supports bounded FDT v17 inputs only. It checks magic, total size, offsets and bounded block ranges; required alignment for the structure and reservation map; header/structure/strings overlap; the complete reservation map through its terminator; token parsing and root lifecycle; compatible-string bounds and termination; unique root compatible property; Joyeuse identity and known board conflicts; and zero property padding. FDT v17 requires `last_comp_version` 16. The strings block is not assumed to be aligned.

The parser validates structure and the root identity subset used by this profile. It does not claim semantic validation of every property, correctness of the live hardware description, firmware selection, DTBO application, authenticity, physical address mapping or runtime provenance. A candidate FDT accepted from a byte fixture remains `HOST-TESTED` only.

## 6. Source changes

- `platform/joyeuse/src/boot_contract.rs`: added a private, version-2 snapshot selection for a candidate policy; exact cross-field state checks; typed system-register values and access mask checks; and direct use of M3-A `MemoryMap::check_allocatable()` for payload, stack, vectors and allocation. Removed all B3 allocator/stack ownership proof fields and constructors.
- `platform/joyeuse/src/contract_memory.rs`: reduced the module to stack geometry. It no longer declares a map, ownership proof or allocator authority.
- `platform/joyeuse/src/dtb.rs`: enforced zero property padding and v17 `last_comp_version == 16`; removed the unsupported strings alignment restriction; added regressions.
- `docs/M3B3-REMEDIATION-REPORT.md`: replaced with this finding traceability and validation record.

Unmodified: `platform/joyeuse/src/lib.rs` during this remediation (its pre-existing hash is retained below), M3-A `entry_state.rs` and `memory_model.rs`, `docs/M3B2-BOOT-CONTRACT.md`, `docs/M3B3-INDEPENDENT-REVIEW.md`, `docs/M3B3-VALIDATOR.md`, `ROADMAP.md`, manifests and lockfiles.

## 7. Validation results

All commands ran with `TMPDIR=/home/kenky-super/joyeuse-validation-tmp/m3b8` and `CARGO_TARGET_DIR=/home/kenky-super/joyeuse-build/m3b7` unless shown otherwise.

| Command | Result |
|---|---|
| `cargo test --offline --manifest-path platform/joyeuse/Cargo.toml dtb::tests` | PASS, exit 0: 8 passed, 0 failed. |
| `cargo test --offline --manifest-path platform/joyeuse/Cargo.toml boot_contract::tests` | PASS, exit 0: 4 passed, 0 failed. |
| `cargo test --offline --manifest-path platform/joyeuse/Cargo.toml contract_memory::tests` | PASS, exit 0: 2 passed, 0 failed. |
| `cargo test --offline --manifest-path platform/joyeuse/Cargo.toml` | PASS, exit 0: 33 passed, 0 failed, 0 ignored; doc-tests 0. |
| `cargo test --offline` | PASS, exit 0. Workspace test binaries and doc-tests completed without failures. There is no single aggregate test count in Cargo's output; individual ignored tests remained ignored. Cargo emitted existing unused dependency warnings for `platform-hosted` and `usb-acm` under `tests/reliability`. |
| `cargo check --offline --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none` | PASS, exit 0. This is a compile check, not device functionality evidence. |
| `cargo clippy --all-targets --offline -- -D warnings` | PASS, exit 0 for the root workspace. |
| `cargo clippy --offline --manifest-path platform/joyeuse/Cargo.toml --all-targets -- -D warnings` | PASS, exit 0 for the isolated Joyeuse crate. An initial run found one redundant closure; it was corrected and this final run passed. |
| `cargo fmt --check` | PASS, exit 0 for the root workspace. |
| `cargo fmt --manifest-path platform/joyeuse/Cargo.toml -- --check` | PASS, exit 0. An initial check reported formatting changes in the three edited source files; only those files were formatted, and this final check passed. |
| `git diff --check` | PASS, exit 0. |

The full workspace test was allowed to finish; one GPU-offload stress test took about 229 seconds and passed. These host checks do not demonstrate hardware functionality or handoff validity.

## 8. Final hashes

| File | SHA-256 after remediation |
|---|---|
| `platform/joyeuse/src/lib.rs` | `037c29e96515cde97da9ca864169a6f543c6c4d5ac0138ba94fa1ea429359738` |
| `platform/joyeuse/src/boot_contract.rs` | `654fd9f62311e2d62d0c9bf8797298f8cc5ce56dabbe79dadf8b17008786f974` |
| `platform/joyeuse/src/contract_memory.rs` | `387dc4b62cccf6063640f70d85bcf795f33e927d63dd631b104a8cb618e4e951` |
| `platform/joyeuse/src/dtb.rs` | `65ead30d1520d85771a4ecb4e701cb4147522f9252660a1758e4bb325fb0d8eb` |
| `platform/joyeuse/src/entry_state.rs` (frozen M3-A) | `631f69612cc22ea02cb4568f2603791f5314120302ed50bfc38bb971939165fc` |
| `platform/joyeuse/src/memory_model.rs` (frozen M3-A) | `a78e472523f7926a5ee11a074a6ab0c73b1ed399a9ee209d01bd167eec69ca18` |
| `docs/M3B2-BOOT-CONTRACT.md` | `871517f27a7c027cc07fcaea25afd23036bd7e996011dd0389711027167096e5` |
| `docs/M3B3-INDEPENDENT-REVIEW.md` | `725d8f10fe550f8df21ec80a55dcb0b4b831e8d2d7e7934cea22891b8455e083` |

## 9. Remaining blockers and evidence status

- **M3-A positive allocator ownership:** `BLOCKED` by the frozen interface's lack of a proof producer. B3 now calls that interface and rejects. No synthetic proof is used.
- **Complete handoff memory map:** `UNKNOWN` and not proven complete by M3-A. Ownership rejection prevents the B3 validator from returning success today.
- **Candidate handoff policy facts:** `HOST-TESTED` as policy logic only; no Joyeuse producer or runtime observations exist. The candidate profile must not be presented as supported by firmware.
- **FDT semantics, provenance, authentication and runtime selection:** `UNKNOWN` beyond the implemented structural/root-identity profile.
- **Real payload entry, physical mapping, safe RAM ownership and recoverable return path:** not established. No payload was run.
- **Independent review:** required for these new implementation hashes. No self-approval is claimed.

No device operations, ADB/fastboot, firmware execution, boot, reboot, flash, register access or payload execution occurred. Device bring-up and payload execution remain unauthorized.

**Final status: `REMEDIATION PARTIAL — BLOCKERS REMAIN`**
