# ROADMAP — baremetal.llm on Xiaomi Redmi Note 9 Pro (joyeuse)

**Project status:** M1 complete with limitations and frozen; M2 complete; M3 partial/in progress with runtime evidence outstanding; M4 in progress (M4.1 host-side model frozen with limitations, M4.2 research in progress); device bring-up not authorized
**Target:** Xiaomi Redmi Note 9 Pro, codename `joyeuse`
**SoC target:** Qualcomm Snapdragon 720G (SM7125 family; confirm exact board/revision from the device)
**Upstream:** https://github.com/quanliew28/baremetal.llm

This fork targets `joyeuse` only. Other Miatoll-family devices are explicitly out of scope unless the project owner changes this decision.

## Ground rules

1. Preserve upstream functionality and keep `alioth` working.
2. Do not assume that `joyeuse` is compatible with `alioth` just because both are Qualcomm ARM64 phones.
3. Do not start with LLM inference. First establish a safe, repeatable boot path and basic hardware output.
4. Distinguish evidence levels in every report:
   - **UNKNOWN** — not investigated.
   - **SOURCE-VERIFIED** — declared or documented by an identified, verifiable source (for example source code, a device tree, datasheet or firmware interface).
   - **HOST-TESTED** — tested on the development host.
   - **EMULATED** — tested in QEMU; this is not evidence of phone compatibility.
   - **DEVICE-OBSERVED** — observed on the actual device; functionality is not necessarily verified.
   - **DEVICE-TESTED** — tested on the actual `joyeuse`.
   - **BLOCKED** — verification cannot proceed; explain the blocker.
5. Never claim a milestone is complete based only on compilation or QEMU.
6. Keep device storage untouched. No `fastboot flash`, partition writes, bootloader modifications, or firmware flashing as part of this roadmap.
7. Prefer read-only inspection and reversible experiments. Any future operation that could alter device state requires explicit owner approval and a documented recovery plan.

## Milestones

### M0 — Establish the fork baseline

**Goal:** Understand and reproduce upstream before changing it.

Tasks:
- Fork/clone upstream and record the exact upstream commit SHA.
- Read `README.md`, `docs/ARCHITECTURE.md`, `docs/deployment.md`, `docs/STATUS.md` (if present), hardware documentation and build scripts.
- Inventory platform-specific assumptions in `kernel/`, `platform/alioth/`, `drivers/` and `tools/`.
- Run the documented host verification and QEMU smoke tests.
- Record toolchain versions, commands, results and known failures.
- Confirm the license and provenance requirements before copying or adapting code.

Exit criteria:
- Baseline commit and toolchain recorded.
- Existing verification commands and results documented.
- No project source changes required to reproduce the baseline, or deviations explicitly recorded.

### M1 — Identify the exact `joyeuse` hardware and boot environment

**Goal:** Consolidate source, firmware and read-only runtime evidence into the M1 inventory. M1 is complete with limitations and officially frozen; no further M1 investigation is in scope.

Status: **COMPLETE WITH LIMITATIONS — OFFICIALLY FROZEN**. `docs/M1-DEVICE-INVENTORY.md` is the frozen evidence record. Device observations do not establish custom-payload functionality.

Remaining limitations: payload entry mechanism/address, entry exception/security level, initial MMU/cache/processor state, DTB handoff, PSCI and secondary CPU startup, direct `CNTFRQ_EL0`, safe RAM ownership, physical UART access, and safe non-persistent loading/recovery remain `UNKNOWN`.

M1 freeze does not authorize M3 device bring-up, payload execution or further device investigation.

### M2 — Define the `joyeuse` platform boundary

**Goal:** Design the smallest maintainable platform port.

Tasks:
- Compare `platform/alioth/` with the actual `joyeuse` boot and hardware requirements.
- Identify reusable architecture-level code versus SM8250/alioth-specific code.
- Confirm whether existing driver crates can be reused, adapted or must remain unsupported.
- Propose the platform layout and interfaces before implementation.
- Keep shared inference crates platform-independent; do not fork inference mathematics for `joyeuse`.

Proposed layout (subject to repository conventions and M2 findings):

```text
platform/
  alioth/          # upstream target; preserve
  joyeuse/         # new board/platform implementation
```

Do not create speculative abstractions or directories for devices outside the project scope.

Exit criteria:
- A short design note documents boot assumptions, reused components, new components and unsupported hardware.
- Maintainer approval is recorded before invasive boot or driver work.

### M3 — Entry point, CPU state and memory handling

**Overall status: `PARTIAL / IN PROGRESS — HOST-SIDE WORK SUBSTANTIALLY COMPLETED, RUNTIME EVIDENCE OUTSTANDING`.** Full device-boot completion is not a prerequisite for separately authorized host-side M4 work. This status does not mean unresolved M3 findings are fixed or that a real Joyeuse handoff has been demonstrated. See `docs/M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md` for the status reconciliation and M4 boundary.

**Goal:** Define and host-validate the smallest entry and memory path once a joyeuse boot contract is supported by evidence.

Tasks:
- Determine the boot image format, header metadata, load address and handoff registers from verified `joyeuse` evidence.
- Implement the minimum AArch64 entry and CPU-state capture; do not assume alioth entry state.
- Parse the passed DTB and validate memory banks/reservations before building an allocator or MMU map.
- Keep image packaging host-only; do not execute the payload on the phone.
- Add host tests for entry-independent parsing/image structures where justified.

Exit criteria:
- Host-testable entry/memory logic and reproducible artifact after the boot contract is verified.
- Image structure validated against joyeuse-specific evidence.
- Unknown memory ranges fail closed; no allocator uses guessed addresses.
- No payload is run on the phone as part of M3.

### M4 — GIC, timer and UART services

**Goal:** Add only low-level services whose registers, interrupts, access level and console route are verified for joyeuse.

#### M4.1 — GICv3 host-side architecture and interface

**Status: COMPLETE — HOST-TESTED — INDEPENDENTLY REVIEWED — APPROVED WITH LIMITATIONS — FROZEN**

This status applies only to the host-side descriptive model and validation.
It does not verify hardware behavior, GIC runtime access, initialization,
routing, ITS/LPI operation or payload usability.

Deliverables:
- Pure descriptive GICv3 architecture model.
- Joyeuse-specific documented configuration separated from architectural data.
- Fail-closed validation for regions, stride, interrupt IDs/types, unknown/incomplete properties, ITS and documentary/runtime provenance.
- Host x86_64 tests for Joyeuse documented data and validation errors.
- `docs/M4.1-GIC-RESEARCH.md`.

This milestone does not implement a hardware driver or establish GIC runtime
access, initialization, routing, ITS/LPI operation or payload usability.

#### M4.2 — ARM Generic Timer architecture research

**Status: IN PROGRESS — ARCHITECTURE RESEARCH**

Current work:
- ARM Generic Timer architecture research.
- Joyeuse evidence reconciliation.
- Host-side API and validation design.
- No Rust module or hardware driver implementation in this phase.

Tasks:
- Reconcile the merged joyeuse DT with exact source revisions and determine GICv3 resources/interrupt routing.
- Read and validate `CNTFRQ_EL0`; confirm timer access under the actual EL/hypervisor environment.
- Identify an exposed UART including pinmux, clock and electrical interface, or document UART as unsupported.
- Keep SMP disabled until PSCI conduit and affinity IDs are independently established.

Exit criteria:
- Host tests cover parsing and register-independent logic; hardware service claims remain separately labelled.
- Every MMIO constant and interrupt ID has a joyeuse source and matching merged-DT node.
- A device test requires explicit owner authorization and a documented recovery plan.

### M5 — Display and input

**Goal:** Show a minimal status screen and, later, accept input.

Tasks:
- First investigate whether the bootloader provides a usable framebuffer and whether its lifetime/format is documented.
- Avoid assuming the panel can be initialized directly from bare metal.
- Document framebuffer dimensions, pixel format, stride and memory ownership before rendering.
- Identify touch controller and required power/clock/reset sequence from verified sources.
- Add input only after display and interrupt paths are stable.

Exit criteria:
- A stable, repeatable on-device diagnostic screen.
- Touch is a separate milestone and is not required for initial boot success.

### M6 — Storage and model loading (read-only)

**Goal:** Load a small test model without risking user data.

Tasks:
- Inspect existing storage abstractions and read-only filesystem support.
- Determine whether a safe model source is available without mounting or modifying Android partitions.
- Validate bounds, checksums, file sizes and memory requirements.
- Begin with a tiny model and conservative memory limits.
- Do not implement storage writes.

Exit criteria:
- Model bytes can be read and verified through a documented read-only path.
- Failure to access storage does not prevent boot or recovery.

### M7 — ARM64/NEON backend on `joyeuse`

**Goal:** Validate the existing AArch64 backend and optional runtime-dispatched features against scalar before optimization.

Tasks:
- Reuse the shared `crates/inference-core` and portable scalar backend as the correctness reference.
- Verify AArch64/NEON feature availability at runtime; do not infer support from the SoC name alone.
- Compare backend outputs against scalar/host reference using deterministic vectors and documented tolerances.
- Add optimizations only after feature presence and numerical correctness are established.

Exit criteria:
- ARM64 backend correctness is established on supported test environments; device performance is not inferred from compilation/QEMU.
- Device inference and thermal measurements move to M8 and require an approved device test.

### M8 — Integration and physical-device validation

**Goal:** Integrate the platform paths and, only after review, validate them on the actual device.

Tasks:
- Connect the joyeuse platform crate to the kernel without changing QEMU/alioth selection.
- Produce and inspect the boot artifact on the host first.
- Prepare the exact device procedure, recovery steps and observable success criteria.
- Stop before any command that executes a payload or changes phone state until the owner explicitly authorizes that test.
- Record repeatability, recovery, logs, inference parity, memory and thermal behavior for authorized tests.

Exit criteria:
- Regression checks show alioth and QEMU paths remain unaffected.
- Any physical claim has `DEVICE-TESTED` evidence and a reproducible record.
- No device operation is run automatically by build/test scripts.

### M9 — Hardening and documentation

**Goal:** Make the port reproducible and safe for contributors.

Tasks:
- Add automated host tests and build checks for `joyeuse`.
- Document known limitations and unsupported peripherals.
- Review unsafe code, memory bounds, boot failure handling and recovery instructions.
- Keep upstream changes isolated and maintain a clear rebase strategy.

Exit criteria:
- A clean checkout can reproduce documented builds.
- All claims are labelled with their evidence level.
- No unresolved critical safety issue is hidden by a “working” status.

## Current priority queue

Milestones proceed in order, gated by evidence and their exit criteria. Device operations remain separately gated by explicit owner authorization.

- [x] M0 — Upstream baseline (`PASS WITH LIMITATIONS`; local ancestry verified, canonical upstream remote not independently verified)
- [x] M1 — `joyeuse` hardware and boot investigation (`COMPLETE WITH LIMITATIONS — OFFICIALLY FROZEN`; payload entry and memory-safety prerequisites remain `UNKNOWN`; M3 device bring-up blocked)
- [x] M2 — Platform design and host-only crate skeleton (`docs/M2-DESIGN-JOYEUSE.md`; `HOST-TESTED`)
- [x] M3-A — Host-only entry-state and memory contract (`COMPLETE — APPROVED — FROZEN`; see `docs/M3A-FREEZE.md`)
- [~] M3-B — Device boot contract and bring-up (IN PROGRESS — DEVICE BRING-UP NOT AUTHORIZED; gated on documented hardware/boot blockers)
- [~] M3-B.1 — Firmware boot-contract investigation (`PARTIAL — INVESTIGATION COMPLETED WITH LIMITATIONS`; static and host-side evidence only)
  - [~] M3-B.1.1 — Firmware artifact recovery and hash verification (`PARTIAL`; seven firmware artifact SHA-256 values verified)
  - [~] M3-B.1.2 — Boot image and initial AVB analysis (`PARTIAL`)
  - [~] M3-B.1.3 — DTB bundle layout and AVB investigation (`PARTIAL`; 13 concatenated FDTs structurally validated)
  - [~] M3-B.1.4 — DTB/DTBO correlation and ABL/XBL static analysis (`PARTIAL`; 30 DTBO entries analyzed, including two Joyeuse variants)
  - [~] M3-B.1.5 — AVB descriptor and signature investigation (`PARTIAL`)
  - [x] M3-B.1.6 — Independent AVB parser and signature validation (`COMPLETE`; descriptors independently parsed and validated, RSA-2048/SHA-256 signature mathematically verified with OpenSSL `Verified OK`, 12 host tests passed)
  - Limitations: AVB trust anchor, device image acceptance, bootloader-selected FDT, runtime DTBO application, payload entry contract, EL/security state/MMU/cache/DAIF/handoff registers, safe RAM ownership, RAM-only fastboot, and experimental recovery path remain UNKNOWN or unverified. These static/host findings are not DEVICE-OBSERVED evidence.
  - Objective: define ARM64 payload entry contract; required/optional information and explicit UNKNOWN handling; DTB and board-identity checks; memory ownership requirements; CPU/EL/MMU/cache/DAIF/stack/interrupt preconditions; fail-closed rejection conditions; and a host-testable specification.
- [x] M3-B.2 — Boot contract design (`COMPLETE — specification only`; see `docs/M3B2-BOOT-CONTRACT.md`; no device bring-up or payload execution authorized)
- [~] M3-B.3 — Host-side boot contract validation/remediation (`PARTIAL — remediation work recorded; independent review remains NOT APPROVED; M3-A ownership evidence unavailable; no real handoff demonstrated`; see `docs/M3B3-REMEDIATION-REPORT.md`, `docs/M3B3-INDEPENDENT-REVIEW.md`, and `docs/M3A-OWNERSHIP-EVIDENCE-DECISION.md`)
- [ ] M3-B.4 — Boot-path feasibility and recovery assessment (planned; not started)
- [ ] M3-B.5 — Bring-up readiness review (GO/NO-GO gate; planned, not started; device bring-up not authorized)
- [~] M3-B.6 — Validator remediation and independent review (`APPROVED WITH LIMITATIONS — HOST-SIDE API ONLY`; no real handoff approved; report remains in its isolated review worktree)
- [~] M3-B.7 — M3-B.6 host-side validation closure (`PARTIAL — original validation incomplete`; do not rewrite the original B7 report as passed)
- [~] M3-B.8 — Validation recovery (`HOST VALIDATION RECOVERY RECORDED`; host checks reported passed after controlled recovery, but this does not retroactively change the original B7 result or establish device/runtime behavior)
- M3 runtime completion remains blocked on a trusted exact-boot-path source for complete memory inventory and payload ownership, valid entry-state evidence, and an authorized safe/recoverable device path. These are not established by host tests.
- [~] M4 — GIC/timer/UART (M4.1 host-side GIC architecture/interface complete; timer/UART and hardware driver work remain)
- [x] M4.1 — GICv3 host-side architecture/interface (`COMPLETE — HOST-TESTED — INDEPENDENTLY REVIEWED — APPROVED WITH LIMITATIONS — FROZEN`; host-side model and validation only)
- [~] M4.2 — ARM Generic Timer architecture research (`IN PROGRESS — ARCHITECTURE RESEARCH`; no Rust implementation yet)
- [ ] M4 — GIC/timer/UART
- [ ] M5 — Display/input
- [ ] M6 — Read-only storage and model loading
- [ ] M7 — ARM64/NEON backend
- [ ] M8 — Integration and device validation
- [ ] M9 — Hardening

## Definition of done for every task

A task is complete only when its report includes:
- What changed and why.
- Files changed.
- Exact commands run.
- Test results and logs (or a clear explanation why a test could not run).
- Evidence level (`HOST-TESTED`, `EMULATED`, `DEVICE-TESTED`, etc.).
- Risks, assumptions and remaining unknowns.
- Whether upstream `alioth` and existing QEMU/host checks remain unaffected.

A successful compile is not proof of hardware support.
