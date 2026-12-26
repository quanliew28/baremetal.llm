# M3-A Ownership Evidence — Architecture Decision

**Decision: `NO SAFE HOST-SIDE DESIGN — RUNTIME EVIDENCE REQUIRED`**

This is a read-only architecture investigation. The document describes a conditional future API shape; it does not authorize or implement M3-A changes, create an ownership proof, or establish that any Joyeuse RAM is safe to use.

## 1. Scope and inspected snapshot

| Item | Value |
|---|---|
| Worktree | `/tmp/joyeuse-m3b3` |
| Branch / HEAD | `codex/m3b3-validator` / `1eb316ab9241ce82513066fcc92053fa3e0ef972` |
| M3-A freeze | `docs/M3A-FREEZE.md`, COMPLETE — APPROVED — FROZEN |
| B3 integration | `platform/joyeuse/src/boot_contract.rs`, current uncommitted M3-B.3 remediation |
| Contract authority | `docs/M3B2-BOOT-CONTRACT.md` |

Relevant files were inspected: `platform/joyeuse/src/memory_model.rs`, `platform/joyeuse/src/boot_contract.rs`, `platform/joyeuse/src/contract_memory.rs`, `docs/M3A-FREEZE.md`, `docs/M3B2-BOOT-CONTRACT.md`, and the B3 remediation/review records.

The new document was absent before this investigation. Existing owner-provided and M3-B files were present as untracked or modified work and were left untouched.

## 2. Current M3-A architecture

### Memory map and invariants

`memory_model::MemoryMap<MAX_REGIONS, MAX_RESERVED>` is a fixed-capacity `no_std` map with arrays of optional `MemoryRegion` and `ReservedRegion` entries and separate counts (`memory_model.rs:213–239`). `add_region()` rejects Android `meminfo`, invalid ranges, capacity exhaustion, duplicates and overlapping regions (`:249–276`). `add_reservation()` rejects invalid, duplicate, overlapping and over-capacity reservations (`:278–299`). Adjacent regions are not coalesced.

`MemoryRegion::new(range, provenance)` creates descriptive input and always stores `ownership_proof: None` (`:150–177`). `Provenance` distinguishes `Unknown`, Android statistics, generic DTS, firmware-live-FDT and device-observed declarations (`:23–38`), but its documentation explicitly says provenance does not authorize allocation. `ReservedRegion` records range, exclusion reason and provenance; all reservations remain non-reclaimable (`:179–211`).

The map derives `Copy`. Adding entries mutates its fixed arrays and counts; there is no map-completeness state, inventory source identity, coverage certificate, owner domain, or version/generation that could bind a later proof to the complete map state.

### Proof and allocation gate

`AllocatorOwnershipProof` is a public type whose only field is private `_sealed: ()` (`memory_model.rs:40–47`). There is no constructor. It is not created by `MemoryRegion::new`, `add_region`, `add_reservation`, provenance, `DtbProof`, or device observations.

`MemoryMap::check_allocatable(candidate)` validates the candidate range, requires containment in one region, checks every registered reservation for overlap, then checks the containing region's proof option (`:302–345`). Since the public region constructor always sets that option to `None`, a candidate that passes range and reservation checks ends with `MemoryError::OwnershipEvidenceUnavailable`. An out-of-region or reservation-overlapping candidate can be rejected earlier with its more specific error.

M3-A tests verify that `FirmwareLiveFdt` and `DeviceObserved` declarations do not authorize a candidate, protected reservations remain unavailable, and range/overlap rules fail closed (`memory_model.rs:350–515`). Those tests establish host behavior, not an ownership source.

## 3. Current B3 integration

B3 now imports M3-A `MemoryMap`, `PhysRange` and `MemoryError`; its `BootContractSnapshot` holds a reference to the real M3-A map (`boot_contract.rs:169–200`). Validation calls M3-A `check_allocatable()` for the payload range, computed stack range, VBAR vector range and any requested allocation (`:500–516`). `contract_memory.rs` performs stack geometry only; it has no map or ownership proof.

This is the correct fail-closed integration. The current B3 test inserts a descriptive `DeviceObserved` region and confirms that validation returns `OwnershipEvidenceUnavailable` (`boot_contract.rs` tests). It does not create an equivalent B3 token.

The integration cannot currently accept a complete contract. This is not a B3 call-site defect: the M3-A authority itself intentionally has no producer. The B3 map reference also cannot establish that its registered entries exhaust all physical RAM and reservations.

## 4. M3-B.2 requirements

The specification separates described RAM, complete installed/reserved memory, allocator-eligible RAM and ownership. It requires a complete handoff memory map reconciled with firmware, secure-world, hypervisor, DMA/CMA, framebuffer, ramoops and other reservations, plus trustworthy ownership evidence for the exact range. It states that `FirmwareLiveFdt`, `DeviceObserved`, a DTB `memory` node and caller assertions do not grant allocation authority (`docs/M3B2-BOOT-CONTRACT.md:68–86`). It also says incomplete or ambiguous maps reject and allocation must use M3-A's sealed proof (`:134–143`).

The same document records the exact installed RAM map and complete runtime reservation set as `UNKNOWN`, and says a complete handoff map tied to the exact boot path and a trustworthy ownership proof mechanism are required (`:59–65`, `:168–171`). No such producer or source is established by the available documents or code.

## 5. Alternatives

| Alternative | Required API changes | Trust and invariants | Host-testable vs runtime-only | M3-A compatibility and risks |
|---|---|---|---|---|
| **A. Add a narrow producer for `AllocatorOwnershipProof`** | Keep the constructor private. Add an M3-A-only producer that accepts a validated, authoritative inventory/evidence object, then creates a proof bound to the exact map snapshot, candidate range, owner class and evidence identity. `MemoryRegion::new` must remain descriptive. `check_allocatable()` consumes only the sealed result. Map mutation must invalidate or make stale any certificate. | The producer must prove the candidate is payload-owned and not reserved, secure, firmware-owned, shared or device memory. A provenance enum or caller-supplied “usable” flag is insufficient. | Host tests can verify parser bounds, range/reservation rejection, proof-to-map/range binding, stale-proof rejection and no upgrade from descriptive provenance. Whether the exact boot path supplies authoritative ownership is not host-testable from synthetic fixtures; it requires reliable exact-path source evidence and may require authorized runtime evidence. | Changes frozen M3-A proof production and possibly `MemoryMap` representation or `Copy` semantics. A constructor added without a trustworthy input would manufacture authority and is unsafe. **Not implementable now.** |
| **B. Add explicit map-completeness evidence** | Introduce a private `CompleteMemoryInventory`/coverage certificate tied to the entire registered map state, not a public boolean. The map can be sealed complete only after every source record and terminator/coverage rule is validated. It should include exact source/path/version and inventory identity. | Completeness means the source actually enumerates all relevant RAM and reservations. A complete map is not itself proof that an unreserved range belongs to the payload; range ownership remains a distinct requirement. Both certificates may be issued from one trusted inventory producer, but their semantics must remain separate. | Host tests can validate completeness accounting for a defined wire/source format, truncation, duplicate/overlap, capacity, and stale map changes. They cannot establish that the real Joyeuse boot source is complete or that an entry is payload-owned. | Changes frozen M3-A. Existing region/reservation counts only count supplied entries and cannot prove that omitted entries do not exist. A caller-set `complete = true` would overstate evidence. **Necessary if the source format has no independently guaranteed completeness, but not sufficient alone.** |
| **C. Reuse an existing M3-A representation** | No API change only if an existing type already sealed both whole-map completeness and exact-range payload ownership. | `Provenance`, `ExclusionReason`, region/reservation entries and `AllocatorOwnershipProof` do not supply those guarantees. The current proof type is an unconstructible marker; provenance is explicitly descriptive. | Existing tests prove rejection properties only. | Preserves M3-A, but there is no equivalent representation. Treating `DeviceObserved`, `FirmwareLiveFdt`, a DTB declaration or a test token as equivalent would violate the documented contract. **Not viable.** |
| **D. Keep allocation unavailable** | No source/API change. Preserve `OwnershipEvidenceUnavailable`; do not issue a proof. | Unknown or incomplete inventory remains unavailable. All existing reservations remain protected. | Host-testable: all unproven maps/ranges reject and B3 remains side-effect-free. Runtime ownership remains unknown. | Fully compatible with frozen M3-A and safest with current evidence. It blocks complete-contract acceptance and any allocator use. **Recommended now.** |

## 6. Conditional minimal API design

There is no safe host-only constructor to recommend today. Once an authoritative source is identified and an M3-A change is explicitly approved, the smallest sound design appears to require two distinct facts:

1. **Complete inventory certificate.** A private M3-A certificate says a specifically identified source was fully parsed and all of its RAM and reservation records were included, with no truncation, unsupported record, overflow, overlap or capacity loss. It binds to the exact immutable map contents/version. Mutating the map invalidates the certificate. “Complete” is derived from source semantics and bounded parse completion, never from a caller boolean.
2. **Range ownership certificate.** A private `AllocatorOwnershipProof` is produced only from that certified inventory plus an authoritative source statement that the exact candidate range is exclusively owned by the payload for the selected boot path. It binds to the exact map certificate, range and owner/lifetime state, and rechecks no reservation overlap. The B3 call site continues to call `check_allocatable()`; it does not construct either certificate.

One private M3-A producer may return both certificates as a bundle, but the completeness statement must not be confused with ownership. The design must also decide how the map's current `Copy` behavior interacts with certificate binding; either proofs bind to immutable content/version and identical copies preserve identical evidence, or certification requires removing/restricting `Copy`/mutation. That compatibility decision needs its own review.

This is only a conditional interface outline. With no source format or ownership statement identified for the exact boot path, specifying a producer's success case would be invented evidence. Do not add a test-only producer for `AllocatorOwnershipProof` merely to make B3 acceptance tests pass.

## 7. Host-testable and runtime-only guarantees

### Host-testable after a future source contract is defined

- Bounded parsing and complete consumption of a specified inventory format.
- Checked arithmetic, capacities, duplicates, overlapping regions/reservations and explicit record termination.
- Certificate binding to map contents/version, candidate range, owner type and source identity.
- Rejection after map mutation, stale evidence, reservation overlap, unknown records, missing coverage or absent ownership.
- Proof that provenance or a descriptive FDT/OS observation alone cannot authorize a range.
- B3 calling the M3-A gate and never allocating or changing hardware state itself.

These tests can verify code against a specified source format. Synthetic inputs do not prove the phone's installed map, firmware behavior or payload ownership.

### Runtime/source evidence that remains unavailable here

- Which exact bootloader/trampoline or firmware interface would provide the complete map for the intended custom payload path.
- Whether that source enumerates all installed RAM and every firmware, secure-world, hypervisor, DMA/CMA, framebuffer, ramoops and other reservation.
- Whether a particular free-looking range is transferred exclusively to the payload, including payload, stack and vector ranges.
- Whether the source is selected and used by the installed Joyeuse firmware, and whether addresses refer to the correct physical map.
- The exact handoff state and lifetime of its ownership declarations.

These facts remain `UNKNOWN`. No device, bootloader or runtime operation was performed during this investigation.

## 8. Required authorization boundary and sequence

1. **Keep the present denial in force.** Do not create a proof, change M3-A, or make B3 acceptance tests pass with a synthetic allocation proof.
2. **Identify an authoritative source first.** The owner must authorize a source-specific investigation. It must establish a complete map and explicit payload ownership for the exact intended boot path; a DTS or Linux free-memory report is insufficient by itself under M3-B.2.
3. **Request explicit M3-A change authorization.** M3-A is frozen. Approval is required before changing its API, map mutation/copy model, proof type, tests or documentation. This task does not grant that authorization.
4. **Review the source contract and threat model.** Define completeness semantics, ownership semantics, reservation classes, stale-evidence behavior and source identity before coding.
5. **Implement and host-test the private producer/gate in M3-A** only after source semantics are verifiable. Keep all no-proof paths fail-closed and use no test fixture as production authority.
6. **Adapt B3 to consume only the resulting M3-A evidence**, then obtain an independent code/security review. Device use, if later proposed, requires a separate authorized procedure and recovery plan.

## 9. Decision

Alternative D is the only safe current implementation choice. Alternatives A and B describe a possible future API but cannot safely mint a producer without an authoritative exact-path memory inventory and payload-ownership source. C is unavailable because no current M3-A representation supplies equivalent guarantees.

M3-A remains frozen. B3 remains fail-closed and cannot accept a full handoff contract. RAM ownership and complete-map status remain `UNKNOWN`; device bring-up and payload execution are not authorized.

**`NO SAFE HOST-SIDE DESIGN — RUNTIME EVIDENCE REQUIRED`**
