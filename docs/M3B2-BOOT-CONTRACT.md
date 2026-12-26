# M3-B.2 — Joyeuse ARM64 payload boot-contract specification

**Status:** Design specification complete; no device bring-up or payload execution.
**Target:** Xiaomi Redmi Note 9 Pro Global, `joyeuse`, Qualcomm SM7125 / Atoll.
**Evidence boundary:** This document defines acceptance requirements. It does not claim that the current firmware supplies them.

## 1. Scope and evidence model

This is a private contract for a future bare-metal payload and its loader/trampoline. It is **not** inferred from the Linux ARM64 boot protocol. The Android/Linux protocol may be used only as a comparison source; it supplies no proof of this custom payload's register, EL, memory, or DTB handoff.

Evidence labels used here:

- `SOURCE-VERIFIED`: a named source declares a property; runtime behavior is not implied.
- `FIRMWARE-INSPECTED`: a local firmware artifact statically contains the property; execution is not implied.
- `HOST-TESTED`: host code or fixtures exercise the rule; the device is not validated.
- `DEVICE-OBSERVED`: read-only observation on this handset; functionality is not implied.
- `DEVICE-TESTED`: functionality tested on this handset.
- `UNKNOWN`: no acceptable evidence establishes the condition.
- `BLOCKED`: validation cannot proceed under the current evidence/safety constraints.

No item below is upgraded to `DEVICE-OBSERVED` or `DEVICE-TESTED` by this specification. Existing firmware and source findings remain static evidence only.

## 2. Contract outcome

A payload may enter platform initialization only after a read-only validator accepts a complete, versioned entry snapshot and all selected-profile prerequisites. The validator returns either a fully validated contract view or a rejection reason. It has no side effects: no MMIO, system-register writes, mode changes, cache configuration, interrupt enabling, device initialization, memory allocation, or payload execution.

Unknown values are represented explicitly. Unknown never means disabled, zero, non-secure, RAM-free, or safe. No default profile may convert `UNKNOWN` into a known value.

The initial contract is intentionally narrower than a general boot ABI:

1. A future loader/trampoline must state the entry address and a supported AArch64 execution profile.
2. The entry snapshot must identify the executing CPU, stack bounds/ownership, interrupt masks, translation/cache state, vector state, and any registers the selected profile relies on.
3. Board identity and DTB content must pass bounded validation and provenance checks.
4. No allocator is enabled until a separate trustworthy ownership proof exists. M3-A currently has no producer for `AllocatorOwnershipProof`, and `MemoryMap::check_allocatable()` therefore fails closed.
5. Any required condition that cannot be established causes rejection before hardware initialization.

## 3. Entry-state fields and classifications

`REQUIRED` means required for every profile that reaches the named stage. `OPTIONAL` means omitted capability must stay disabled. `UNKNOWN / MUST NOT BE ASSUMED` records present evidence, not desired ABI. `NOT REQUIRED` means the contract explicitly does not consume that value.

| Field | Contract classification | Required rule and current evidence |
|---|---|---|
| Entry address and execution state | REQUIRED; current value UNKNOWN | The loader must identify the exact payload entry and transfer in AArch64 state under a named profile. An image file offset or ELF entry field alone is not proof of runtime placement. |
| Current EL (EL1/EL2/EL3) | REQUIRED; UNKNOWN | The selected profile must explicitly permit the observed EL and register-access policy. Do not assume EL1 or EL2. An unsupported or unobservable EL rejects. |
| Security state | REQUIRED; UNKNOWN | Must be explicitly known and permitted by the profile. Do not infer Non-secure from a Linux build, firmware strings, or an EL value. Unknown rejects. |
| CPU identity / affinity | REQUIRED for CPU-local setup; UNKNOWN | Snapshot must identify the executing PE and affinity using a defined handoff value or permitted register capture. Secondary CPUs remain disabled absent a separately verified startup contract. |
| Stack pointer, bounds, alignment, ownership | REQUIRED; UNKNOWN | SP must lie in a bounded, aligned, payload-owned stack range that does not overlap reserved/firmware/secure/DMA memory. A numeric SP or alignment alone is insufficient. |
| General-purpose registers | REQUIRED ABI definition; individual values otherwise NOT REQUIRED | The contract must assign each consumed input register and declare all others unspecified. No Linux register convention is inherited. Code must not rely on unspecified register contents. |
| DTB address, size, bytes, provenance | REQUIRED for board platform initialization; UNKNOWN at runtime | A bounded byte view, complete structural validation, Joyeuse identity, and source/selection provenance are required. A firmware candidate or header proof is insufficient. |
| Boot arguments / handoff metadata | OPTIONAL | May be absent. If present, it must use a versioned, bounded structure with defined lifetime, addressability, and integrity. Unknown fields are ignored only if the versioned format explicitly allows it; otherwise reject. |
| VBAR | REQUIRED before any exception can be taken or unmasked | The selected profile must establish a valid aligned vector table and its ownership before exceptions can be enabled. Entry VBAR is currently UNKNOWN. |
| DAIF | REQUIRED; UNKNOWN | Initial mask state must be known. Initial contract requires D, A, I, F masked; later unmasking is a separate explicit operation after vectors and handlers are ready. Unknown or partially unmasked entry rejects this profile. |
| MMU / translation regime | REQUIRED; UNKNOWN | Must match a declared profile, including translation tables, address interpretation, and permissions. Neither MMU-on nor MMU-off is assumed. Unsupported or unknown state rejects. |
| D-cache / I-cache and coherency | REQUIRED; UNKNOWN | State and required instruction/data synchronization must be specified. Neither cache-off nor coherent visibility is assumed. Validator does not change cache state. |
| Relevant system registers | REQUIRED as a profile-defined set; UNKNOWN | The profile must list every register whose value or access permission affects execution (including control, translation, vector, timer, and feature controls used by that profile). Unlisted registers are not read as assumptions. |
| FP/ASIMD availability and access | OPTIONAL for scalar-only entry; REQUIRED before SIMD use; UNKNOWN at runtime | SIMD code stays disabled until feature availability and access permissions are established and enabled through an authorized setup path. SoC product claims do not establish runtime access. |
| PSCI availability / conduit | OPTIONAL | No PSCI call or SMP startup is permitted unless the exact conduit, function support, CPU IDs, and call context are verified for this handoff. Current availability to a custom payload is UNKNOWN. |

### Evidence required to resolve UNKNOWN fields

- **EL, security state, DAIF, VBAR, MMU/cache and system-register state:** an approved, non-device-executing source contract for the exact loader/trampoline plus an audited entry capture/validation path; later runtime claims require direct device observation. A Linux boot document or DTS is insufficient.
- **Entry address and register ABI:** exact loader source or binary analysis tied to the exact image and a documented transfer path; runtime placement still needs direct observation before being called observed.
- **Stack ownership and RAM:** a complete handoff memory map tied to the exact boot path, reconciled with secure/firmware/hypervisor/DMA reservations and a trustworthy ownership proof mechanism. A DTB `memory` node or Linux free-memory statistic is insufficient.
- **DTB runtime identity:** direct capture of the live handoff bytes and address on the target, with exact boot artifact/build provenance. A candidate in `boot.img` or `dtbo.img` does not identify the selected/merged runtime DTB.
- **CPU identity / SIMD:** defined capture from the current PE and permitted architectural feature/access registers, plus a device test before runtime functionality claims.
- **PSCI:** exact firmware interface description and an authorized device-side validation of the applicable conduit/functions; strings in firmware are only leads.

## 4. Memory ownership and safety

The memory model distinguishes these concepts and never collapses them:

- **Installed RAM:** physical DRAM present in the handset. Current exact map: `UNKNOWN`.
- **Described RAM:** ranges declared by an FDT or firmware table. This is descriptive evidence only.
- **Reserved RAM:** ranges excluded for firmware, secure world, hypervisor, DMA/CMA, framebuffer, ramoops, boot payload, or another reservation. Current complete runtime set: `UNKNOWN`.
- **Allocatable RAM:** a range with explicit, trustworthy payload ownership proof and no reservation overlap. No such proof producer exists in M3-A; therefore no range is currently allocatable.
- **Firmware-owned / secure / shared / device / payload-owned:** distinct ownership domains. Shared or device memory is not implicitly payload-owned; secure and firmware ranges are never inferred reclaimable.

Rules:

1. A DTB memory node establishes only that its producer described a range. It does not prove installation, current availability, exclusive ownership, or safety.
2. Provenance (`FirmwareLiveFdt`, `DeviceObserved`, or other) is metadata and grants no allocation authority.
3. `MemoryMap::check_allocatable()` remains fail-closed. No M3-B.2 document or caller assertion can construct/replace M3-A's sealed `AllocatorOwnershipProof`.
4. Every registered reservation remains excluded. There is no generic reclaim operation. Firmware, secure-world, DMA, CMA, framebuffer, ramoops, and unknown reservations stay protected absent specific proof and a separately reviewed design.
5. Zero-length/overflowing ranges, duplicate or overlapping regions, overlapping reservations, malformed or incomplete maps, ambiguous ownership, and candidates not contained in one validated region reject.
6. Adjacent regions are not implicitly coalesced to manufacture ownership. A candidate spanning regions rejects unless a future reviewed contract explicitly proves a contiguous, same-owner extent.
7. Until a trustworthy map and ownership proof are available, the payload may not create an allocator or use RAM beyond explicitly established loader-owned entry resources (including its stack).

## 5. DTB contract

### Input and checks

The handoff must provide a bounded physical address/byte slice and a size from an independently trusted contract. Bounds are checked with overflow-safe arithmetic before reads. The maximum accepted size is **not a hardware fact and is not set here**: a future profile must choose a conservative policy limit based on its transport/loader contract, and the parser must also remain bounded by the actual supplied slice. No guessed hardware maximum is allowed.

The selected validator must check at least:

- FDT magic, supported header version, total size, offsets, lengths, alignment, and every block boundary;
- reservation map through its actual terminator, with overlap/structure checks;
- structure tokens, nesting, exactly one root and valid termination;
- strings/property bounds, string termination, duplicate root `compatible`, and malformed/empty entries;
- root compatible list contains a recognized Joyeuse identity and no explicitly conflicting board identity;
- no generic SoC/family fallback such as `qcom,sm7125` or `qcom,atoll` establishes board identity alone;
- full-tree parsing required before treating memory/reservation nodes as complete. M3-A's bounded header/reserve-terminator/root-compatible proof is not full FDT validation.

Identity checks must distinguish `xiaomi,joyeuse` from explicit board identifiers `xiaomi,alioth`, `xiaomi,gram`, `xiaomi,curtana`, and `xiaomi,excalibur`; known conflicts reject regardless of list order. Other unknown board identities must not be accepted by a generic fallback. The recognized/conflicting identity set must be traceable to the M2 identity model and updated only from evidence, not guessed aliases.

### Meaning and provenance

A valid DTB proves that the supplied bytes meet parser rules and declare a Joyeuse-compatible root. It does **not** prove that the bytes came from the running boot path, were selected by ABL/XBL, were merged with a particular DTBO, describe the live hardware accurately, or grant memory ownership.

Represent provenance separately from parse result: artifact/path/hash/revision if static; capture method/time and address if device-observed; boot path/selection evidence if available. Current DTB candidates and DTBO contents are `FIRMWARE-INSPECTED`; the FDT actually selected and DTBOs applied at runtime remain `UNKNOWN`. Do not label a candidate as the runtime DTB.

`DtbHeaderProof` from M3-A remains only a bounded validation-result snapshot, not content identity, full FDT validation, runtime proof, or bring-up authority. It cannot authorize early bring-up or allocation.

## 6. CPU and exception-level preconditions

Before any platform-specific code executes, a selected profile must establish:

1. AArch64 execution state and a specifically permitted EL.
2. Explicit permitted security state.
3. Valid, aligned, bounded stack and ownership proof.
4. Known DAIF masks; initially all masked for the current design.
5. Exact MMU/translation, cache and coherency policy.
6. Valid VBAR/vector ownership before any possible exception or unmask.
7. Access permission and defined values for every system register the path uses.
8. Explicit FP/ASIMD permission/enablement before executing SIMD instructions.
9. Current PE identity and explicit SMP policy; secondary CPUs remain parked/unused unless their startup path is independently validated.

No rule assumes EL1, EL2, EL3, Non-secure, MMU off, cache off, interrupt masked, or PSCI available. A profile that cannot reliably detect or establish a required condition rejects. State changes belong to a separately designed and reviewed transition/trampoline; the M3-B.2 validator only checks a supplied snapshot.

## 7. Fail-closed validation sequence

The host-testable validator operates only on supplied bounded data/snapshots and has no hardware side effects:

1. Validate contract magic/version/length and reject unsupported versions, unknown required fields, integer overflow, or truncated snapshots.
2. Validate entry address, AArch64 state, allowed EL, and explicit permitted security state. Reject unknown or unsupported values.
3. Validate current CPU identity and profile-defined register availability/access policy.
4. Validate stack address, bounds, alignment, non-overflow, non-overlap, and trustworthy payload ownership. Reject missing/ambiguous ownership.
5. Require known all-masked DAIF for the initial profile; validate VBAR address/alignment/extent/ownership if required by that profile.
6. Require explicit supported MMU, D-cache, I-cache and coherency states. Reject unknown or unsupported combinations; perform no transition.
7. Validate DTB pointer/slice bounds, full structural integrity, root identity, non-ambiguous board compatible list, and provenance policy. Reject header-only M3-A proof as insufficient.
8. Validate memory ranges/reservations for malformed entries, overflow, duplicates, overlaps, completeness, and ownership separation. Preserve all reservations.
9. If the selected execution path needs allocation, require the sealed ownership proof. In current M3-A this is unconstructible, so allocation must reject.
10. Validate optional boot metadata and requested capabilities. Keep absent optional capabilities disabled; reject malformed or contradictory metadata.
11. Return a read-only validated contract view or a specific rejection. Do not initialize devices or execute the payload as a validation side effect.

## 8. Host-testable acceptance matrix

Tests validate only parser/contract behavior on host fixtures. They must never change evidence labels or treat a synthetic fixture as device evidence.

| Test class | Accept/reject cases |
|---|---|
| Versioned contract | Accept supported complete fixture; reject bad magic/version, truncated input, unknown mandatory extension, and length overflow. |
| Entry state | Accept only explicitly supported AArch64/profile combinations; reject unknown EL, unsupported EL, unknown security state, invalid execution state, or contradictory profile fields. |
| DAIF/VBAR | Reject unknown/partially unmasked DAIF for initial profile; reject missing, misaligned, out-of-bounds, or unowned required vector table. |
| MMU/cache/system registers | Reject unknown state or unsupported policy; verify validator does not mutate supplied snapshot. |
| Stack | Reject zero/overflowed/misaligned/out-of-bounds/overlapping/unowned stack; accept only a fixture carrying an explicit test ownership proof token from a test-only provider. Never expose a production proof constructor. |
| DTB structure | Reject truncated header, bad magic/version, invalid totalsize/offset/size, malformed block overlap, missing reserve terminator, invalid tokens/nesting, missing/duplicate root compatible, malformed strings, and trailing malformed structure. |
| Board identity | Accept Joyeuse plus generic SoC fallbacks; reject Alioth, Gram, Curtana, Excalibur, Joyeuse+conflict in either order, generic-only identity, empty entries, malformed/invalid UTF-8 lists, and duplicate/conflicting identity according to the identity policy. |
| Memory map | Reject zero length, arithmetic overflow, duplicate/overlap, incomplete/ambiguous map, cross-region candidate, and reservation overlap; adjacent non-overlapping ranges remain distinct. |
| Reservations/ownership | Reject allocatable request without proof; assert every firmware/secure/DMA/CMA/framebuffer/ramoops reservation stays unavailable and no reclaim route exists. A test token cannot upgrade production M3-A evidence. |
| Optional features | Absent boot arguments/PSCI/SIMD leave those capabilities disabled; SIMD requests reject until feature and access facts are explicitly supplied. |
| Side effects/evidence | Assert validator uses only fixture bytes/snapshot, performs no MMIO or state mutation, and host tests retain `HOST-TESTED` classification only. |

The current M3-A crate tests cover its implemented entry/DTB and memory primitives, including fail-closed unknown state, Joyeuse conflicts, and allocator proof absence. The table above is the acceptance plan for M3-B.3 implementation; this document alone does not claim those new validator tests have been implemented.

## 9. Current evidence and blockers

- M3-A host implementation: `HOST-TESTED` per `docs/M3A-FREEZE.md`; this does not establish hardware behavior.
- Joyeuse identity, boot image and AVB properties: source/firmware-static evidence as listed in the M1 and M3-B.1 records.
- Actual custom-payload entry EL, security state, MMU/cache/DAIF, VBAR, register handoff, stack address/ownership, live DTB selection, runtime DTBO application, complete installed/reserved memory map, safe free RAM, PSCI to arbitrary payload, and RAM-only fastboot/recovery path: `UNKNOWN`.
- Device bring-up and payload execution: `BLOCKED` / not authorized.

M3-B.2 can define rejection policy while facts remain unknown. It cannot resolve those facts or authorize device bring-up. M3-B.3 may implement host-only validation against this specification; M3-B.4 and M3-B.5 remain separate planned assessments/gates.
