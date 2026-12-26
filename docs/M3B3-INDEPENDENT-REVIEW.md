# M3-B.3 — Independent Review of Remediated Host-Side Validator

**Verdict: `NOT APPROVED — HOST-SIDE REMEDIATION REQUIRED`**

This is a read-only independent review of the uncommitted M3-B.3 snapshot. No implementation or existing document was changed for this review. The only file created by the review is this report.

The production-facing API shape is substantially safer than the historical validator: external callers cannot construct an accepted snapshot, the DTB proof is bound to an immutable borrowed slice, and the test-only ownership tokens do not mint production allocator authority. Those properties do not close the M3-B.2 conformance gaps below. In particular, the acceptance path does not validate a selected execution profile, the memory model is not the M3-A memory authority, and the FDT parser both accepts some non-conforming structures and rejects some conforming ones. The current source therefore must not be approved as a complete M3-B.2 validator.

## Review identity and snapshot

| Item | Value |
|---|---|
| Worktree | `/tmp/joyeuse-m3b3` |
| Branch | `codex/m3b3-validator` |
| HEAD / base | `1eb316ab9241ce82513066fcc92053fa3e0ef972` |
| Review type | Static source and documentation review; no source changes |
| Review date | 2026-12-26 |

SHA-256 values below identify the implementation and remediation document reviewed. They were recorded before this report was created.

| File | SHA-256 |
|---|---|
| `platform/joyeuse/src/lib.rs` | `037c29e96515cde97da9ca864169a6f543c6c4d5ac0138ba94fa1ea429359738` |
| `platform/joyeuse/src/dtb.rs` | `2f7f5dbf92ad4e8bb4d5271320ee06dc7e9406c3161391f52980ff8a3f09c0b3` |
| `platform/joyeuse/src/contract_memory.rs` | `ce3e10a3407bd7633406c37c868ef4696cffaa527566fcc099f08f5cf7905dae` |
| `platform/joyeuse/src/boot_contract.rs` | `24acdd68c4a6ede190e7692809fc69d28776701dbfdd6c5919f67bd79af2c38e` |
| `docs/M3B3-REMEDIATION-REPORT.md` | `15aba0991e20b0271b68e7d154c4e42f64800ee9a3eaf0c9516234313a1b093c` |

The five values match the snapshot reported by the implementation work. The exact review state also includes the pre-existing uncommitted `ROADMAP.md` and `lib.rs` changes and owner-provided untracked files; they were not edited by this review. At final inspection the pre-existing paths remained listed by `git status --short`. The new review report is the only additional path.

## Sources inspected

Implementation and current report:

- `platform/joyeuse/src/lib.rs`
- `platform/joyeuse/src/boot_contract.rs`
- `platform/joyeuse/src/contract_memory.rs`
- `platform/joyeuse/src/dtb.rs`
- `docs/M3B3-REMEDIATION-REPORT.md`
- `docs/M3B3-VALIDATOR.md` (historical review/status context)

Contract and frozen M3-A comparison:

- `docs/M3B2-BOOT-CONTRACT.md`
- `docs/M3A-FREEZE.md`
- `platform/joyeuse/src/entry_state.rs`
- `platform/joyeuse/src/memory_model.rs`

The report itself states that the separate original M3-B.3 reviewer artifact was unavailable; I therefore assess the nine reconstructed findings recorded in the remediation report, not unprovided verbatim review text. The M3-B.2 specification and M3-A files named above were present and inspected in this worktree.

For FDT format rules, the review compared the parser with the [Devicetree Specification, flattened format](https://devicetree-specification.readthedocs.io/en/stable/flattened-format.html), especially §5.2, §5.4.1 and §5.5. The specification page is a moving `stable` documentation URL; this report does not claim a pinned source revision.

## Findings

### HIGH — Validation accepts arbitrary known state claims without checking a selected profile

**Location:** `platform/joyeuse/src/boot_contract.rs`, `BootContractSnapshot` fields and `validate`, especially lines 299–310 and 353–389.

**Scenario:** The in-module synthetic test constructor can build a snapshot with `ExceptionLevel::El2`, `SecurityState::Secure`, any `Evidence::Known(cpu_affinity)`, `MmuState::OnWithDeclaredProfile`, cache states, and `SystemRegisterPolicy::RequiredAccessSetValidated`. The validator accepts these values based on enum membership / non-`Unknown` status. It never receives or checks a selected profile that permits the EL/security state, defines the CPU-affinity encoding, translation regime, cache combination, system-register set, coherency requirements, or PSCI relationship. Thus the code accepts combinations without establishing that any selected profile permits them; `OnWithDeclaredProfile` carries no declared translation profile to validate.

**Impact:** This fails M3-B.2 §§2, 4 and 7, which require explicitly permitted profile combinations and rejection of unsupported or contradictory combinations. It is not a present external proof-forging route: snapshot fields are private and the only production constructor is `unknown()` (lines 128–204), which rejects at the snapshot envelope. Nevertheless, the validator's success predicate is incomplete and its test-only accepted path overstates what a future producer could safely establish.

**Required correction:** Model a versioned selected profile with explicit allowed EL/security state, affinity semantics, translation/cache/coherency policy, register access set, vector/stack requirements and optional-feature policy. Validate the cross-field constraints rather than treating a non-`Unknown` enum as proof. Keep the production evidence producer absent until independently sourced facts can populate it. Add rejection tests for contradictory known values.

**Verdict effect:** Blocks approval as an M3-B.2-complete host validator.

### MEDIUM — The validator's memory map is neither complete nor integrated with M3-A authority

**Location:** `platform/joyeuse/src/contract_memory.rs`, `MemoryMap::new` / `check_allocatable` (lines 110–185); `platform/joyeuse/src/boot_contract.rs`, `validate` (lines 315–327, 333–347, 377–382).

**Scenario:** A test can construct a `MemoryMap` from an arbitrary non-overlapping RAM slice containing a single `RuntimeObserved` region and no reservations. `MemoryMap::new` validates only the entries it is given; there is no completeness marker or provenance tying the slice to a complete handoff map. The validator then checks ranges against this separate model. It does not call M3-A's `MemoryMap::check_allocatable()` or consume M3-A's sealed `AllocatorOwnershipProof`.

**Impact:** Range, overlap and reservation checks within the supplied model are careful, and the production proof constructors are absent. Thus this does not currently let an external production caller obtain allocator authority. It does mean a synthetic “accepted” result does not establish that firmware, secure-world, hypervisor, DMA, CMA, framebuffer, ramoops or other reservations were exhaustively represented. This is the unresolved M3-B.2 completeness and ownership-separation requirement, not merely a missing runtime observation.

**Required correction:** Keep acceptance non-authoritative until the map is built from a documented complete input and linked to the M3-A sealed proof semantics, or revise the validator result so the custom map cannot be interpreted as allocator/ownership authorization. Add tests proving omitted/unknown map coverage cannot become complete by default.

**Verdict effect:** Blocks any production memory or stack ownership claim; contributes to the overall rejection.

### MEDIUM — FDT property padding is skipped without validating the required zero bytes

**Location:** `platform/joyeuse/src/dtb.rs`, `validate_structure`, property handling at lines 341–356.

**Scenario:** For a valid `FDT_PROP` whose payload length is not divisible by four (the root `compatible` property is a practical example), mutate one byte between `value.end` and `aligned4(value.end)` to nonzero. The parser advances to the rounded boundary at lines 353–356 but never inspects the padding bytes, so it can accept this malformed FDT if the remaining structure is valid.

**Impact:** The parser claims structural validation but accepts a structure violating the FDT rule that property padding bytes are zero. This does not bypass allocator proof construction, but weakens the `DtbProof` claim and the M3-B.2 malformed-input rejection requirement.

**Required correction:** Check every property-alignment byte is zero before advancing; add a byte-level regression fixture with nonzero padding and require rejection.

**Verdict effect:** Blocks approval of the full-structure validation claim.

### LOW — FDT v17 `last_comp_version` accepts invalid values

**Location:** `platform/joyeuse/src/dtb.rs`, header checks at lines 407–418.

**Scenario:** A header with `version == 17` and `last_comp_version == 0` passes the current check because it only rejects values greater than 17. The v17 format requires the backward-compatible version field to identify version 16.

**Impact:** A malformed or unsupported header may receive a proof. This is a parser correctness gap, though it does not create physical-memory ownership or device evidence.

**Required correction:** Enforce the v17-defined `last_comp_version` value and add boundary tests for invalid lower and higher values.

**Verdict effect:** Supports the rejection until malformed-header handling is corrected.

### LOW — Strings-block alignment is stricter than the FDT format

**Location:** `platform/joyeuse/src/dtb.rs`, alignment check at lines 420–421.

**Scenario:** A conforming FDT may place the strings block at an offset that is not four-byte aligned. The parser rejects every such image because it requires `strings_offset & 3 == 0`.

**Impact:** This is a false rejection of valid FDT input, rather than unsafe acceptance. The Devicetree Specification §5.5 states that the strings block has no alignment constraints.

**Required correction:** Apply only the alignment constraints required for each FDT block; retain bounded range and overlap checks for strings.

**Verdict effect:** Low severity alone would not block approval, but should be corrected alongside the FDT conformance findings.

## Proof integrity, fail-closed behavior and memory safety

### Public API and proof construction

- `BootContractSnapshot` fields are private. `BootContractSnapshot::unknown()` is the only non-test constructor in this snapshot. An ordinary external caller cannot populate a known accepted snapshot.
- `DtbProof` fields are private, it is not `Copy`/`Clone`, and it borrows the immutable source slice. `is_bound_to` checks the supplied logical address, slice length and pointer. Safe Rust cannot mutate the borrowed slice for the proof lifetime.
- The logical address remains caller-supplied metadata; pointer identity and a number do not establish that the buffer is mapped at that physical address, selected by firmware, authentic, or even the live Joyeuse DTB. `DtbProvenance::SelectedBootPathVerified` is an enum claim; no production producer currently supplies it.
- `AllocatorOwnershipProof` and `StackOwnershipProof` have private fields and only `#[cfg(test)] pub(crate)` constructors. Their subject binding checks exact range and `MemoryMap` object identity. No external production caller can mint them.
- I found no public API path that turns `DeviceObserved`/`RuntimeObserved` RAM declaration into production allocator authority. Provenance values do not mint the sealed proof.

### Fail-closed and range behavior

`PhysRange::new` rejects zero length and checked-add overflow. Map construction rejects overlapping RAM and reservations. Candidate ranges must fit inside one declared region and must not intersect any reservation. Stack SP must be 16-byte aligned, within the inclusive base-to-end bounds for the downward-growing stack, and bound to the exact map/range token. Allocation and payload/vector ownership reject without a proof; no reclaim route exists. Error precedence is deterministic first-failure order in `validate`.

These are useful local invariants. They do not prove the supplied map is complete, make a custom token equivalent to M3-A's proof, or validate a real handoff. No physical allocation occurs in the validator.

### DTB parser review

The parser uses bounded reads, checked offset/length arithmetic, validates the FDT magic and total size, checks header/structure/strings bounds and overlaps, scans reservation entries through the terminator, and enforces a root-node lifecycle with a final `FDT_END`. Compatible parsing rejects malformed strings, empty/duplicate entries, generic-only identity and the known explicit conflicts `alioth`, `gram`, `curtana` and `excalibur`, irrespective of list order. This is materially stronger than the historical enum-only path.

The normative padding and header gaps above mean it is not yet a complete acceptance-grade structural validator. It also does not establish semantic validity of every device-tree property, firmware DTB selection, DTBO application, physical identity or authenticity. The source comments and remediation report generally state those limits accurately.

## M3-B.2 traceability

| M3-B.2 requirement | Review result |
|---|---|
| Bounded versioned snapshot and deterministic rejection | **Partial.** The typed in-process snapshot checks magic/version/size and stable first-error order. It is not a serialized snapshot parser and the acceptance branch is test-only constructible. |
| Entry AArch64 state, permitted EL/security, current PE identity | **Incomplete.** Unknown values reject, but a selected profile and permitted-state cross-checks are absent; known values are claims only. |
| Stack range/SP/alignment/ownership and reservations | **Partial.** Numeric geometry and exact test-token binding are checked. Complete map and production ownership evidence are absent. |
| GPR ABI and profile-defined register availability | **Partial.** `SnapshotOnlyNoImplicitGprInputs` is a narrow statement; `RequiredAccessSetValidated` is not a register-by-register profile or evidence. |
| Actual DTB bytes, full structure, identity, provenance | **Partial.** Actual borrowed bytes and Joyeuse/conflict identity are checked. Parser conformance gaps remain; physical mapping, authenticity, selected path and live DTB provenance are not proved. |
| VBAR and vector ownership | **Partial.** Alignment, range geometry and test-only exact ownership token are checked; no production owner proof exists. |
| DAIF all masked | **Partial.** A supplied enum is checked; no register observation or evidence producer exists. |
| MMU, caches, coherency and register access policy | **Incomplete.** Unknown rejects, but details and profile cross-field compatibility are not validated; known enum labels are not observations. |
| FP/ASIMD, secondary CPUs and PSCI | **Partial.** Unknown rejects and states are represented; runtime feature/access, parking and conduit/function evidence are absent. |
| Complete memory/reservation map and M3-A allocator proof | **Incomplete.** The custom model validates its own supplied entries but completeness and M3-A proof integration are missing. |
| No side effects and synthetic evidence remains host-only | **Met by source inspection.** No MMIO, system-register access/write, allocation, hardware init or payload execution path exists in these modules. |

This review's result agrees with the M3-B.2 requirement that `UNKNOWN` not be converted into a supported profile default. The current validator rejects the `Unknown` enum variants, but that alone does not establish that an arbitrary known enum combination is supported.

## Reassessment of all nine reconstructed historical findings

| Historical finding | Independent assessment |
|---|---|
| HIGH-1 — Public claim-based snapshot fields | **RESOLVED for external production API construction.** Private fields and the sole production `unknown()` constructor prevent external positive snapshot construction in the reviewed source. |
| HIGH-2 — DTB and stack proofs weakly bound to subjects | **PARTIALLY RESOLVED.** Byte slice lifetime/pointer/length/logical-address binding and exact map/range token binding are implemented. Physical mapping, trusted provenance, selected boot path and stack ownership source remain unproved. |
| HIGH-3 — M3-B.2 entry requirements incomplete | **NOT RESOLVED.** Fields were added, but the selected-profile compatibility and actual register-state/access checks remain absent. The HIGH finding is materially still open. |
| MEDIUM-1 — Separate ownership proof | **CONTAINED, NOT INTEGRATED.** Test-only exact-bound tokens do not mint production authority; the separate model is not M3-A's sealed proof type. |
| MEDIUM-2 — No M3-A `MemoryMap::check_allocatable()` use | **NOT RESOLVED.** Current custom model checks ranges, but not through the M3-A authority, and does not prove map completeness. |
| MEDIUM-3 — Full FDT/board proof missing | **PARTIALLY RESOLVED.** Actual FDT bytes and root identity are parsed with substantial bounds/lifecycle checks; the newly identified conformance gaps prevent calling the parser fully structural-validating. Selection, semantics and provenance remain out of scope. |
| MEDIUM-4 — Invalid DTB conflated with missing | **RESOLVED.** Missing input and parse errors return distinct `ContractError` variants and are covered by test source. |
| LOW-1 — Tests overstated as DTB parsing | **RESOLVED.** Current test fixtures construct FDT byte arrays and call the real parser; the documentation distinguishes synthetic fixtures. |
| LOW-2 — Synthetic acceptance confused with runtime handoff | **CONTAINED.** The source and report explicitly mark fixtures as test-only and disclaim real handoff proof. |

## Test evidence and validation status

**`STATICALLY REVIEWED`:** Test code in `dtb.rs`, `contract_memory.rs` and `boot_contract.rs` was inspected, including actual FDT fixtures, conflict ordering, malformed-input paths, range/overlap/overflow, reservation exclusion, stack checks, unknown-state ordering, and allocation-proof absence. Tests are deterministic host fixtures. Their coverage does not include the parser padding/header cases found above or broad selected-profile contradiction cases.

**`HOST-TESTED`: NOT RUN BY THIS REVIEW.** The remediation report records a targeted Joyeuse test run (`cargo test --offline --manifest-path platform/joyeuse/Cargo.toml`): PASS, 38 passed, 0 failed, 0 ignored; and a workspace `cargo test --offline`: PASS, exit 0, with ignored tests remaining ignored. These are implementation-report results, not independently reproduced results in this review.

**`COMPILE-TESTED`: NOT RUN BY THIS REVIEW.** The remediation report records package-scoped `cargo check --offline --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none`: PASS; `cargo clippy --all-targets --offline -- -D warnings`: PASS; and `cargo fmt --check`: PASS. They are reported results, not independently reproduced here.

`git diff --check` was not used as evidence for source correctness. No Cargo commands were rerun as part of this read-only review. No test result in this report should be interpreted as device or runtime validation.

## M3-A preservation and evidence boundary

The reviewed M3-A source files match the hashes recorded by the remediation report and inspected before review:

- `platform/joyeuse/src/entry_state.rs`: `631f69612cc22ea02cb4568f2603791f5314120302ed50bfc38bb971939165fc`
- `platform/joyeuse/src/memory_model.rs`: `a78e472523f7926a5ee11a074a6ab0c73b1ed399a9ee209d01bd167eec69ca18`

No changes to those files are part of the current status. M3-A's header-only DTB proof remains insufficient for early bring-up; allocator authority remains unconstructible; and registered reservations have no reclaim path. The validator does not change those facts. The custom model must not be treated as an M3-A proof substitute.

No device was accessed. No ADB/fastboot, firmware, bootloader, reboot, flash or payload operation was performed. No runtime handoff, installed/live DTB, EL/security state, safe RAM ownership, recovery path or device acceptance was established. Device bring-up and payload execution remain unauthorized.

## Final assessment

The remediated code closes the straightforward public snapshot-forging route and materially improves byte-level DTB, memory-range and test-fixture handling. It is still a host-side candidate, not an accepted M3-B.2 contract validator. The open HIGH profile-validation gap and the memory-map/authority gap are sufficient for rejection; FDT conformance defects independently require correction. No fixes were made during this review.

**`NOT APPROVED — HOST-SIDE REMEDIATION REQUIRED`**
