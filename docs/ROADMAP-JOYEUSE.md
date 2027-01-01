# ROADMAP — baremetal.llm on Xiaomi Redmi Note 9 Pro (joyeuse)

> **Historical snapshot:** this document preserves an earlier roadmap status and is not authoritative for the current Joyeuse fork. For current fork status, use [docs/joyeuse-fork/ROADMAP.md](joyeuse-fork/ROADMAP.md). The M1 partial/not-approved entry below is historical and does not supersede the current M1 frozen status.

**Project status:** M1 source research partial; M2 architecture and host-only skeleton complete; device bring-up not started
**Target:** Xiaomi Redmi Note 9 Pro, codename `joyeuse`
**SoC target:** Qualcomm Snapdragon 720G (SM7125 family; confirm exact board/revision from the device)
**Upstream:** https://github.com/quanliew28/baremetal.llm

This roadmap covers only the `joyeuse` port. Other Miatoll-family devices are outside its scope.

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

**Goal:** Build a verified hardware dossier without modifying the phone.

Tasks:
- Confirm device identity, product name, board/platform identifiers, SoC, RAM size and Android build fingerprint using read-only ADB properties.
- Record bootloader state and available fastboot information without unlocking or changing it.
- Identify the exact `joyeuse` device tree(s), kernel source and vendor boot arrangement for the installed firmware.
- Determine display panel, touch controller, storage type, USB configuration, regulators, clocks, interrupt controller and thermal sensors from reliable sources.
- Map source provenance: URL/repository, revision, file path, license and confidence.
- Separate common SM7125/Qualcomm information from board-specific `joyeuse` information.

Exit criteria:
- `docs/M1-DEVICE-INVENTORY.md` contains confirmed source facts, unknowns and provenance, and is reviewed by the owner.
- No guessed register addresses, memory map, panel configuration or boot arguments are treated as facts.
- A read-only device inventory can be reproduced.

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

- [ ] M0 — Upstream baseline
- [~] M1 — `joyeuse` hardware and boot investigation (`PARTIAL / NOT APPROVED`; exact firmware-matched sources and any authorized read-only device inventory pending)
- [x] M2 — Platform design and host-only crate skeleton (`docs/M2-DESIGN-JOYEUSE.md`; `HOST-TESTED`)
- [ ] M3 — Host contracts implemented. Entry and memory ownership still need runtime evidence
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
