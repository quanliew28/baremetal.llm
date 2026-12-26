# AGENTS.md — Instructions for AI coding agents

## Project identity

This repository is a focused port of `baremetal.llm` to one device only:

- **Target device:** Xiaomi Redmi Note 9 Pro
- **Target codename:** `joyeuse`
- **Target SoC family:** Qualcomm Snapdragon 720G / SM7125 (verify exact hardware on the device)
- **Upstream:** https://github.com/quanliew28/baremetal.llm

Do not add support for `curtana`, `excalibur`, `gram`, `alioth` replacements or other devices as part of this project. Preserve upstream `alioth` support; it is not our target, but it is a regression baseline.

Read `ROADMAP.md` before starting work. Read `docs/ARCHITECTURE.md` and the relevant upstream documentation before changing platform or kernel code.

## Mandatory operating rules

1. Work only on the current approved roadmap milestone. Do not jump ahead.
2. Investigate before implementing. Prefer a short evidence-based report over speculative code.
3. Never invent hardware facts: register addresses, physical memory maps, interrupt IDs, clock trees, panel models, touch controllers, boot arguments or firmware behavior.
4. Label claims with evidence: `UNKNOWN`, `SOURCE-VERIFIED`, `HOST-TESTED`, `EMULATED`, `DEVICE-TESTED` or `BLOCKED`.
5. QEMU success does not prove `joyeuse` compatibility. Compilation does not prove bootability.
6. Do not run destructive or persistent device operations. In particular:
   - Never run `fastboot flash`, `fastboot erase`, `fastboot format`, `dd` to a device block path, partition writes, bootloader unlock/lock, firmware flashing or commands that modify device state.
   - Do not change Android partitions, recovery, bootloader, modem, calibration data or user data.
   - Do not execute a device boot experiment without an owner-approved procedure and documented recovery plan.
   - Do not assume `fastboot boot` works on this device; verify it first.
7. Do not download, redistribute or commit proprietary firmware, vendor blobs, private keys, device identifiers, personal data or model weights without explicit authorization and license review.
8. Do not expose serial numbers, IMEI, account identifiers, Wi-Fi credentials, tokens or other secrets in logs or commits. Redact them.
9. Keep changes small, reviewable and reversible. Do not reformat or refactor unrelated code.
10. Never claim a task or milestone is complete unless its exit criteria and tests are satisfied.

## Architecture rules

- Preserve the upstream shared inference engine. Do not fork inference mathematics for `joyeuse`.
- Keep board-specific behavior inside the new `joyeuse` platform implementation and the smallest necessary driver layer.
- Do not put Qualcomm/board register access into shared inference crates.
- Reuse upstream abstractions only after verifying their assumptions are valid for this SoC and board.
- Do not assume `platform/alioth/` or `drivers/sm8250/` can be reused unchanged on SM7125.
- Avoid speculative generic frameworks and avoid adding support for devices outside the target scope.
- Preserve the existing hosted, Android and QEMU paths unless a change is necessary and tested.
- Follow the upstream Rust edition, toolchain, formatting, lint and `no_std` conventions.
- Every new `unsafe` block must have a precise `// SAFETY:` comment explaining invariants, bounds, alignment, lifetime and hardware assumptions. Follow the repository's unsafe-code inventory policy where applicable.
- Do not copy code from GPL or other incompatible sources into Apache-2.0 files. Record source provenance and license for any adapted implementation.

## Required workflow

Before editing:
1. Read `ROADMAP.md` and identify the active milestone.
2. Inspect the relevant code and existing tests.
3. Search the repository for existing abstractions before creating new ones.
4. State the proposed change, evidence and risk.
5. If required hardware facts are unknown, stop and investigate rather than guessing.

While editing:
1. Make the smallest change that advances the active milestone.
2. Keep platform-specific code isolated.
3. Add or update tests for behavior that can be tested on the host.
4. Do not weaken existing tests, safety checks, compiler warnings or verification gates to make a build pass.
5. Do not silently change public interfaces or shared crate contracts.

Before finishing:
1. Run formatting and the narrowest relevant tests.
2. Run the repository's documented verification command when feasible.
3. Report commands exactly, including failures and skipped tests.
4. List changed files and explain each change.
5. State the evidence level for every hardware-related result.
6. Update `ROADMAP.md` only when evidence justifies a status change.
7. Record significant architectural choices and rejected alternatives in `docs/DECISIONS.md` (create it when needed).
8. Do not commit, push, create releases or open pull requests unless explicitly asked.

## Hardware research requirements

For every hardware fact, record:
- Component or property.
- Value and confidence/evidence level.
- Source URL or repository and exact revision.
- File path, section or device-tree node.
- Whether it is common SoC information or specific to `joyeuse`.
- Any unresolved ambiguity.

Preferred evidence order:
1. Device's own read-only properties and logs.
2. Exact `joyeuse` device tree and kernel source matching the device/firmware.
3. Qualcomm documentation or other authoritative hardware documentation.
4. Maintained community device trees/kernel sources, with revision and caveats.
5. Other sources only as leads, never as sole proof for dangerous hardware operations.

Never treat a device tree for another Miatoll device as proof that the same peripheral or sequence exists on `joyeuse`.

## Testing and reporting format

Use this format in task summaries:

### Result
- Status: DONE / PARTIAL / BLOCKED
- Milestone: Mx
- Evidence: UNKNOWN / SOURCE-VERIFIED / HOST-TESTED / EMULATED / DEVICE-TESTED / BLOCKED

### Changes
- `path`: what changed and why.

### Verification
- `command`: PASS / FAIL / NOT RUN, with relevant output.

### Hardware evidence
- What was actually verified on `joyeuse`.
- What remains inferred or unknown.

### Risks and next step
- Known risks, blockers and the smallest next action.

## Stop conditions

Stop and ask the project owner before proceeding if:
- A step could write to device storage or alter bootloader/firmware state.
- A required hardware detail cannot be established from reliable evidence.
- The only proposed path requires flashing, unlocking or repartitioning.
- A change would break upstream platform behavior or shared crate contracts.
- Source licensing/provenance is unclear.
- The requested task falls outside `joyeuse` support or the active roadmap milestone.
