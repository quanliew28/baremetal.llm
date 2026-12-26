# M3-B.3 — Host-side boot-contract validator

**Status: PARTIAL.** This is a pure host-side validator skeleton for the M3-B.2 contract. It does not prove that Joyeuse can boot the payload and cannot authorize device bring-up.

## Architecture

`platform/joyeuse/src/boot_contract.rs` evaluates an explicit `ContractSnapshot` in deterministic order and returns `ValidationResult::Accepted` or a typed `RejectReason`. It reuses M3-A `BootEntryState`, `ExceptionLevel`, `SecurityState`, `ToggleState`, and `DaifState`. It performs no MMIO, system-register access, allocation, interrupt/cache/MMU changes, or device access; it contains no unsafe code.

Opaque `StackOwnershipProof`, `FullDtbProof`, and `MemoryOwnershipProof` tokens have private fields and no production constructors. The unit tests create synthetic tokens inside the module to exercise the success branch. They are test fixtures, not device evidence and not externally constructible proofs. M3-A `DtbStatus::HeaderValidated` remains insufficient; `DtbEvidence::HeaderOnly` is rejected.

## Validation order and rejection

The validator checks, in order: architecture, exception level, security state, CPU identity, stack ownership, MMU, caches, DAIF masks, full DTB evidence, then allocation ownership. It reports the first failure according to the stable order in `RejectReason`.

Unknown architecture/EL/security/CPU/stack/MMU/cache/DAIF, EL0/EL3, unmasked exceptions, absent/invalid/header-only DTB, and allocation without ownership evidence reject. An accepted result is only evaluation of a supplied host snapshot; it is not proof that the snapshot came from the phone.

## Relationship to M3-A and M3-B.2

The module does not change `entry_state.rs` or `memory_model.rs` semantics. M3-A still has no allocator ownership proof producer, `MemoryMap::check_allocatable()` remains fail-closed, and reservations have no reclaim path. The validator's sealed memory token is not connected to or used to bypass `MemoryMap`.

M3-A only validates an FDT header/reservation terminator/root compatible. It does not fully validate an FDT. M3-B.3 therefore cannot produce `FullDtbProof`; the test-only synthetic proof exercises ordering, not parsing or authenticity. Full FDT structure/overlap validation and a trustworthy runtime DTB provenance mechanism are not implemented here.

## Tests

Six focused tests cover a complete synthetic snapshot, deterministic first error under simultaneous failures, unsupported EL, unknown security state, missing stack ownership, header-only/invalid DTB rejection, and allocation rejection without a sealed ownership proof. The full crate suite also exercises M3-A DTB board-conflict/malformed cases and memory overlap, overflow, and reserved-region exclusion. All synthetic fixtures remain `HOST-TESTED` only.

## Limitations and remaining work

No production evidence producer exists for stack ownership, full DTB validation/provenance, or memory ownership. The snapshot does not contain independently verified VBAR, explicit system-register/access permissions, register ABI, cache coherency detail, or FP/ASIMD access state. It consequently does not yet satisfy all M3-B.2 acceptance conditions. Implement those host-side evidence and validation paths in follow-up work without manufacturing hardware facts. Actual entry EL/security/MMU/cache/DAIF, stack ownership, runtime FDT/DTBO selection, safe RAM, PSCI, RAM-only boot/recovery, and device acceptance remain `UNKNOWN`.

## Independent review status

**Milestone status: `PARTIAL — IMPLEMENTED WITH LIMITATIONS — INDEPENDENT REVIEW REJECTED`.** The implementation exists and passes its current host checks. The independent review verdict is **REJECTED** for the current validator and its acceptance guarantees. It is not approved for production boot validation. Synthetic acceptance tests do not establish validity of a real Joyeuse handoff. Do not use this validator to authorize hardware initialization or payload execution.

### Review findings

**HIGH**

- Public `ContractSnapshot` fields allow callers to supply claim-based validation inputs.
- DTB and stack proofs are not sufficiently bound to the concrete data, address, size, and provenance they are supposed to certify.
- M3-B.2 entry requirements are incomplete: stack bounds/SP, VBAR, system-register policy, cache coherency, and FP/ASIMD state are not adequately validated.

**MEDIUM**

- `MemoryOwnershipProof` is separate from M3-A's sealed `AllocatorOwnershipProof`.
- The validator does not validate the actual memory map through `MemoryMap::check_allocatable()`.
- Full FDT validation and accepted board-identity proof are not integrated.
- Invalid DTB evidence is incorrectly classified as missing DTB.

**LOW**

- Documentation describes abstract DTB evidence tests as if they were actual DTB parsing tests. The tests exercise enum states; they do not parse DTB bytes in the M3-B.3 validator.
- `RejectReason::InvalidDtb` is currently unreachable.
- M3-B.3 remains preserved in this isolated worktree for possible future remediation; the review does not imply failure of the overall Joyeuse project or M3-B milestone.
