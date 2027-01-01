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

### DEVICE EVIDENCE COLLECTION — D1–D6

**Line status:** independent evidence collection; D1 COMPLETE WITH TRANSCRIPT PROVENANCE LIMITATION — identity/environment acquisition recorded, but original transcript bytes unavailable for independent digest verification; D2 PARTIAL — LIVE DTB ACQUIRED — EVIDENCE DOCUMENTED — BOOTLOADER SELECTION/APPLICATION AND MEMORY OWNERSHIP UNKNOWN; D3 PARTIAL — CPU/MEMORY/IRQ EVIDENCE DOCUMENTED — MPIDR/MEMORY OWNERSHIP/PAYLOAD ROUTING UNKNOWN; D4 PARTIAL — D4.1–D4.6 COMPLETE WITH LIMITATIONS (research, evidence and host-side design only) — D3 CROSS-VALIDATION AND FREQUENCY DISCREPANCY UNRESOLVED; D5 PARTIAL — its own discrepancies and limits remain; D6 PARTIAL — provenance and cross-validation gaps remain.

This line collects evidence from the real Redmi Note 9 Pro Joyeuse through Android/Linux and ADB with root privileges, exclusively through read-only operations. It is independent from M1–M4.2 and does not change their statuses. It does not block host-side M4.2 research.

The canonical evidence base remains:
- `docs/M1-DEVICE-INVENTORY.md` for frozen hardware/boot inventory and limits;
- `docs/M2-DESIGN-JOYEUSE.md` for the platform boundary;
- `docs/M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md` for M3 runtime evidence boundaries;
- `docs/M4.1-GIC-RESEARCH.md` for host-side GICv3 model/validation;
- `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md` for Generic Timer research.

D1–D6 documents, when created in a future evidence phase, must reference these canonical documents instead of copying inventories, tables, addresses, architectural descriptions or analyses. Future acquisitions must preserve original artifacts separately and refer to stable identifiers plus SHA-256 hashes.

#### D1 — Device Identity & Environment

**Status:** COMPLETE WITH PROVENANCE LIMITATION — device identity/environment acquisition and observations are documented. The original digest is preserved in SHA256SUMS; the currently available transcript has a different hash and contains later material, including D2. No independent original copy was found, so the original digest cannot be independently checked against the original bytes. This does not invalidate the documented acquisition or observations.

Evidence is recorded in `docs/M1-DEVICE-INVENTORY.md`, §12, subsection `D1 — Device identity and environment evidence`. The original digest `f7c1d95902b0a64b727aa140d4e70b33ba799f39fdde97d73324299ec5615762` is preserved in SHA256SUMS. The currently available transcript has hash `fb71103340670b806ac1ffcf08951cc3d0489f8d6123912967c8f32dfa6eb7b1` and contains material subsequent to the D1 capture, including D2. No independent copy of the original transcript was found. The original digest therefore cannot be independently verified against the original bytes. D1 acquisition and the documented identity/environment observations remain documented. The currently available transcript is not asserted to correspond to the original.

The transcript records host Debian x86_64, ADB `get-state=device`, Android commands through `sudo adb shell su -c`, and `EXIT_STATUS=0` for every command block. It does not save binary DTB/DTBO artifacts or `/proc/config.gz`; it only reads live DT properties and reports a `/proc/config.gz` byte count.

The transcript does not contain `/proc/cmdline` acquisition. DTB/DTBO composition and bootloader behavior remain UNKNOWN.

Collect:
- device and board identity;
- Android build fingerprint;
- Android version;
- kernel version;
- architecture;
- firmware/build information exposed by Android/Linux;
- ADB availability;
- `su` availability and behavior;
- SELinux environment and privilege level;
- initial collection conditions.

#### D2 — Device Tree & Hardware Description

**Status:** PARTIAL — LIVE DTB ACQUIRED — EVIDENCE DOCUMENTED — BOOTLOADER SELECTION/APPLICATION AND MEMORY OWNERSHIP UNKNOWN.

The operator reports `joyeuse-live.dtb` size 607215 bytes and SHA-256 `89f90ca9a7b834fc9e39323a73ffb92c624c43e26b4768ea448372091463aef4`, matching the previously recorded M1 hash. This task did not independently access or rehash the artifact.

Live-DT evidence is documented in `docs/M1-DEVICE-INVENTORY.md`, §12, subsection `D2 — Live Device Tree evidence`. CPU, GIC, PDC, Generic Timer, memory-mapped timer, memory node and reserved-memory implications are recorded. Previously captured kernel GIC redistributor and CNTVCT trapping observations are also recorded.

Material gaps remain: exact bootloader DTB/DTBO selection/application history, exact firmware-matched merged DTB correspondence, GIC runtime access/routing/security, timer PPI mapping/payload delivery, CNTFRQ_EL0, timer access, safe RAM ownership and reserved-memory/mem-offline ownership.

Collect:
- live exposed Device Tree;
- nodes and properties;
- timer;
- GIC;
- CPU;
- memory;
- PDC;
- peripherals;
- overlays and any available overlay application information.

Distinguish live DTB, firmware-extracted DTB and upstream sources.

#### D3 — CPU, Memory & Interrupt Topology

**Status:** PARTIAL — CPU/MEMORY/IRQ EVIDENCE DOCUMENTED — MPIDR/MEMORY OWNERSHIP/PAYLOAD ROUTING UNKNOWN.

Live sysfs/procfs/kernel evidence is recorded in `docs/M1-DEVICE-INVENTORY.md`, §12, subsection `D3 — CPU, memory and interrupt topology evidence`.

Recorded evidence:
- kernel-reported CPU topology package/core/sibling classifications;
- cpufreq driver/governor/scaling/cpuinfo ranges;
- IRQ affinity masks and Linux IRQ/PDC-GIC correlation;
- absent `/sys/devices/system/memory`;
- `/proc/iomem` System RAM resource ranges;
- isolated/nohz_full/RCU callback/HOTPLUG_CPU kernel configuration.

Material gaps remain: MPIDR/direct architectural CPU identity, physical die/package boundaries, payload RAM ownership, GIC register permission/routing, interrupt delivery/payload routing, timer-register access and a verified boot/handoff contract.

Collect:
- CPU online/offline state;
- CPU topology;
- MPIDR and kernel-exposed CPU information;
- available memory;
- reservations and memory regions;
- GIC information exposed by the kernel;
- `/proc/interrupts`;
- interrupt affinity and observable activity.

#### D4 — Generic Timer & Clock Evidence

**Status:** PARTIAL — D4.1–D4.6 COMPLETE WITH LIMITATIONS (research, evidence and host-side design only) — D3 REMAINS PARTIAL — CROSS-VALIDATION AND FREQUENCY DISCREPANCY UNRESOLVED.

Current D4 baseline is recorded in `docs/M1-DEVICE-INVENTORY.md`, §12, subsection `D4 — Clock and timer baseline evidence`, with detailed architecture/research in `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`.

Collected baseline:
- current/available clocksource `arch_sys_counter`;
- per-CPU clockevents `arch_sys_timer`;
- broadcast current_device `arch_mem_timer`;
- `/proc/timer_list` per-CPU/broadcast functions and timer framework fields;
- Linux IRQ 4/6/8 timer/PMU interrupt accounting;
- live-DT 19.2 MHz frequency property and raw PPI specifiers;
- memory-mapped timer frames;
- CPU6/CPU7 CNTVCT trapping logs;
- `/proc/timer_stats` unavailable.

The D4 expansion plan is prepared in M4.2 for:
- architectural system counter;
- ARM Generic Timer;
- memory-mapped timer;
- Qualcomm clock framework;
- runtime/interrupt cross-validation;
- bare-metal design readiness.

Material gaps remain: direct CNTFRQ_EL0/CNTPCT_EL0/CNTVCT_EL0, intended-payload EL/security/trap state, exact timer PPI-to-GIC mapping, timer PPI payload routing, memory-mapped timer ownership, system-counter frequency source/continuity and the relationship between DT 19.2 MHz and Linux mult/shift.

D4 does not block authorized host-side M4.2 development.

D4.1: COMPLETE WITH LIMITATIONS — architecture/source research and baseline arithmetic reconciliation:
- Arm DDI0487/DDI0601/Learn Generic Timer sources identified;
- upstream Linux stable 4.14.190 source inspected;
- exact Xiaomi vendor 4.14.190 source unavailable;
- upstream DT clock-frequency override path documented;
- 19.2 MHz clockevent mult/shift arithmetic reconciled;
- direct CNTFRQ_EL0/CNTPCT_EL0/CNTVCT_EL0 and exact vendor path remain UNKNOWN.

D4.2 architecture research/documentation:
- COMPLETE — architecture research/documentation milestone with limitations;
- physical/virtual timer model and register semantics documented;
- EL1/EL2/EL3 access/trap model documented without Joyeuse assumptions;
- live DT PPI specifier binding and GIC xlate conversion analyzed;
- Linux 4.14.190 source flow and observed callback behavior reconciled;
- memory-mapped timer/broadcast relationship documented;
- exact Joyeuse PPI-to-INTID routing, payload access and vendor-kernel path remain UNKNOWN.

D4.3 memory-mapped timer architecture research/documentation:
- COMPLETE — architecture research/documentation milestone with limitations;
- CNTCTLBase/CNTBase frame model documented;
- Linux 4.14 frame discovery/capability probe and CNTFRQ read documented;
- virtual/physical frame IRQ selection and broadcast callback documented;
- live-DT frame0/frame1–6 evidence reconciled;
- frame ownership, MMIO accessibility, firmware handoff and exact GIC INTID remain UNKNOWN.

D4.4 Qualcomm clock framework research/documentation:
- COMPLETE — bounded architecture/source research with limitations;
- GCC/RPMh clock provider roles distinguished from ARM system counter;
- upstream SC7180 GCC/RPMh declarations and drivers inspected;
- no direct GCC/RPMh -> system-counter dependency established;
- 19.2 MHz DT property remains separate from CNTFRQ_EL0;
- exact vendor-kernel clock topology, firmware-adjusted frequency and payload clock ownership remain UNKNOWN.

D4.5 runtime and interrupt cross-validation:
- COMPLETE WITH LIMITATIONS — research, evidence and host-side design only;
- operator-supplied evidence consolidated in `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`:
  - `arch_sys_counter` (`current_clocksource` and `available_clocksource`);
  - `arch_sys_timer` (CPU clockevent0–clockevent7);
  - `arch_mem_timer` (broadcast clockevent);
  - `qcom,avtimer` (`/soc/qcom,avtimer@62DF0000`) bound to `dev_avtimer`;
  - `timer@17c20000` (`arm,armv7-timer-mem`, size `0x1000`) and seven frame nodes (`frame@17c21000`, `frame@17c23000`, `frame@17c25000`, `frame@17c27000`, `frame@17c29000`, `frame@17c2b000`, `frame@17c2d000`);
  - Generic Timer DT PPI tuples `<1 1 0xf08>`, `<1 2 0xf08>`, `<1 3 0xf08>`, `<1 0 0xf08>`;
  - DT `clock-frequency` property of 19.2 MHz (`0x0124f800`).

D4.6 bare-metal design readiness:
- COMPLETE WITH LIMITATIONS — research and host-side interface design boundary only;
- sufficient for host-side interface design only; does not establish payload timer/counter/frame/AVTimer usability.

Explicit D4.5–D4.6 limitations:
1. 19.2 MHz is a DT property, not a verified `CNTFRQ_EL0` measurement.
2. The PPI tuples are `DEVICE-OBSERVED-AS-DT`; INTID conversion, Linux runtime selection, routing and payload delivery remain UNKNOWN.
3. No direct MMIO, system-register access or timer programming was performed.
4. EL, security state, ownership, hardware access and vendor clock topology remain UNKNOWN.
5. No driver or Rust module was implemented as a result of D4.5–D4.6.
6. No authorization for device bring-up.

D4 as a whole remains PARTIAL until the open runtime and cross-validation questions above are resolved. D3 remains PARTIAL.

Collect:
- clocksource;
- clockevent;
- declared frequencies;
- timer nodes;
- interrupt PPI information;
- kernel-exposed timer information;
- counter information available without direct system-register access.

Do not execute MRS instructions to read system registers. A DT frequency property does not prove the effective CNTFRQ_EL0 value.

#### D5 — Peripheral & I/O Inventory

**Status:** PARTIAL — peripheral evidence is recorded, with D5-specific discrepancies and limitations unresolved. D1 transcript provenance is a documented limitation, not an automatic D5 blocker.

Collect available information about:
- UART;
- USB;
- display;
- DRM/framebuffer;
- storage;
- regulators;
- GPIO;
- peripherals;
- related kernel drivers;
- exposed device nodes.

Do not execute peripheral write tests.

#### D6 — Evidence Consolidation & Validation

**Status:** PARTIAL — consolidation is recorded in `docs/D6-EVIDENCE-CONSOLIDATION.md`; original-acquisition provenance and cross-validation gaps remain. D6 is not complete.

Consolidate:
- original acquisitions;
- SHA-256 hashes;
- acquisition commands and methods;
- collection date and conditions;
- provenance;
- reproducibility;
- comparison with M1–M4;
- discrepancies;
- data still UNKNOWN.

#### Evidence classification

Use:
- **DEVICE-OBSERVED** — directly observed on the device through Android/Linux interfaces.
- **DIRECTLY-OBSERVED-AS-DT** — read from the Device Tree actually exposed by the device.
- **SOURCE-DOCUMENTED** — present in identified sources or documentation.
- **INFERRED** — deduction not directly demonstrated.
- **UNKNOWN** — not established.
- **RUNTIME-OBSERVED** — caller-supplied meaning already used by software APIs; not an independent hardware proof.

DEVICE-OBSERVED does not prove bare-metal access or functionality.

#### Read-only safety policy

Future authorized D1–D6 activities may use:
- `adb shell`;
- `adb pull`;
- `su -c` for read-only commands;
- procfs reads;
- sysfs reads;
- Device Tree reads;
- kernel log reads;
- hashing and analysis on the PC.

Future activities are prohibited from:
- reboot;
- bootloader unlock;
- flash;
- fastboot;
- procfs/sysfs writes;
- mount/remount;
- SELinux changes;
- firmware changes;
- partition changes;
- direct MMIO;
- `/dev/mem`;
- register writes;
- payload execution;
- hardware changes.

Every acquisition must preserve originals. Each future milestone must define its own commands and authorization boundary. ADB authorization is not automatic for all future operations.

#### Relation to M1–M4

D1–D6 are an independent evidence line. They do not change M1–M4.2 statuses.

Results may revise assumptions in existing milestones only through documented, verified updates.

D1–D6 results do not automatically demonstrate:
- bare-metal access;
- peripheral ownership;
- system-register access;
- security state or EL;
- GIC availability;
- timer availability;
- boot-contract satisfaction.

No D1–D6 device command is authorized by this roadmap entry.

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
- [x] M3-B.4 — Boot-path feasibility and recovery assessment (`COMPLETE — APPROVED WITH LIMITATIONS — INVESTIGATION ONLY`; status reported by an external report; original report not present in the current repository; original technical content not verified locally; does not authorize device bring-up; see `docs/M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md`)
- [x] M3-B.5 — Bring-up readiness review (`COMPLETE — DOCUMENTED READINESS ASSESSMENT`; status reported by an external report; original report not present in the current repository; host-side development GO within documented boundaries; executable device plan not approved; device bring-up and payload execution NO-GO; see `docs/M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md`)
- [~] M3-B.6 — Validator remediation and independent review (`APPROVED WITH LIMITATIONS — HOST-SIDE API ONLY`; no real handoff approved; report remains in its isolated review worktree)
- [~] M3-B.7 — M3-B.6 host-side validation closure (`PARTIAL — original validation incomplete`; do not rewrite the original B7 report as passed)
- [~] M3-B.8 — Validation recovery (`HOST VALIDATION RECOVERY RECORDED`; host checks reported passed after controlled recovery, but this does not retroactively change the original B7 result or establish device/runtime behavior)
- M3 runtime completion remains INCOMPLETE and blocked on a trusted exact-boot-path source for complete memory inventory and payload ownership, valid entry-state evidence, and an authorized safe/recoverable device path. These are not established by host tests; device bring-up remains NOT AUTHORIZED.
- [~] M4 — GIC/timer/UART (M4.1 host-side GIC architecture/interface complete; timer/UART and hardware driver work remain)
- [x] M4.1 — GICv3 host-side architecture/interface (`COMPLETE — HOST-TESTED — INDEPENDENTLY REVIEWED — APPROVED WITH LIMITATIONS — FROZEN`; host-side model and validation only)
- [~] M4.2 — ARM Generic Timer architecture research (`IN PROGRESS — ARCHITECTURE RESEARCH`; no Rust implementation yet)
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
