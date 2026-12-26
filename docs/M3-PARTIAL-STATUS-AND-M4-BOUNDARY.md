# M3 Partial Status and M4 Host-Side Boundary

**Overall M3 status: `PARTIAL / IN PROGRESS — HOST-SIDE WORK SUBSTANTIALLY COMPLETED, RUNTIME EVIDENCE OUTSTANDING`.**

This is a project-status classification, not a claim that unresolved findings have been fixed. M3 has established host-side specifications, validation logic and investigation records, but has not established a real Joyeuse payload handoff, safe RAM ownership, or a tested device boot path. Full device-boot completion is not required before separately bounded host-side M4 development proceeds.

## Milestone status

| Milestone | Status | Evidence and boundary |
|---|---|---|
| M3-A — host entry-state and memory contract | `COMPLETE — APPROVED — FROZEN` | `docs/M3A-FREEZE.md`; host-side contract only. The frozen API has no allocator-ownership proof producer or map-completeness proof. |
| M3-B.1 — firmware boot-contract investigation | `PARTIAL — INVESTIGATION COMPLETED WITH LIMITATIONS` | `docs/M3B1-INVESTIGATION.md`; static and host-side evidence. Bootloader-selected FDT, runtime handoff state, complete RAM ownership and recoverable RAM-only path remain unknown. |
| M3-B.2 — boot contract design | `COMPLETE — SPECIFICATION ONLY` | `docs/M3B2-BOOT-CONTRACT.md`; requirements do not establish that firmware satisfies them. |
| M3-B.3 — host validator and remediation | `PARTIAL — IMPLEMENTED WITH LIMITATIONS — NOT APPROVED` | `docs/M3B3-REMEDIATION-REPORT.md` records partial remediation and host checks. The independent review remains a rejection/not-approval record (`docs/M3B3-INDEPENDENT-REVIEW.md`); a later remediation does not self-clear that verdict. M3-A ownership evidence remains unavailable and no real handoff is demonstrated. A new independent review is required for the remediated snapshot. |
| M3-B.4 — boot-path feasibility | `COMPLETE — APPROVED WITH LIMITATIONS — INVESTIGATION ONLY` | Completed in an isolated worktree and independently approved with limitations; this worktree does not contain that report. No safe RAM-only payload boot path, valid handoff contract or verified device recovery path was established. |
| M3-B.5 — readiness review | `COMPLETE — DOCUMENTED READINESS ASSESSMENT` | Previously reported as host-side development GO with boundaries, executable device plan not approved, and actual device bring-up/payload execution NO-GO. The report remains outside this worktree. |
| M3-B.6 — validator remediation review | `APPROVED WITH LIMITATIONS — HOST-SIDE API ONLY` | Previously reported independent review: no CRITICAL/HIGH/MEDIUM, two LOW findings; host tests were blocked by disk space. This is not a real-handoff approval. Review artifacts remain in their isolated worktree. |
| M3-B.7 — host validation closure | `PARTIAL — ORIGINAL VALIDATION INCOMPLETE` | Preserve the original partial result. The later recovery does not rewrite history or turn the original B7 run into a pass. |
| M3-B.8 — validation recovery | `HOST VALIDATION RECOVERY RECORDED` | The controlled recovery reported the full offline workspace test, package-scoped Joyeuse AArch64 check, Clippy, formatting and diff checks as passing. This is host validation only and does not retroactively close B7's original incomplete run. |
| M3 runtime/device bring-up | `BLOCKED / NOT AUTHORIZED` | No device handoff, payload execution, hardware initialization or recovery operation is authorized by this status transition. |

M3-B.4 and M3-B.5 results above are attributed to previously supplied worktree reports, not documents inspected in this worktree. M3-B.6 through M3-B.8 likewise rely on the supplied prior status/results where their reports are not present here. No report is copied or represented as locally inspected.

## M3-B.3 reconciliation

The remediation report says profile-policy and FDT changes were made and host checks were run. It also explicitly says remediation is partial: the implementation calls the real M3-A `MemoryMap::check_allocatable()` gate, but frozen M3-A provides no producer for `AllocatorOwnershipProof` and no proof that the submitted map is complete. Therefore a fully accepted contract remains unavailable. The historical independent review is not an approval of the remediated source; independent review of the resulting snapshot is still required. Synthetic fixtures establish host behavior only. They do not prove physical mappings, firmware-selected DTB, ownership, runtime entry state or a Joyeuse handoff.

The architectural decision in `docs/M3A-OWNERSHIP-EVIDENCE-DECISION.md` recommends keeping allocation unavailable. A descriptive DTS/FDT, Linux observation, caller declaration or synthetic test fixture cannot safely mint allocation authority. A future M3-A producer needs an authoritative, validated exact-path memory inventory and explicit ownership evidence bound to the exact map and range. M3-A remains frozen until separately authorized.

## M3-B.7 and M3-B.8 reconciliation

Keep the original M3-B.7 result as `PARTIAL — VALIDATION INCOMPLETE`. Its full test run encountered an ENOSPC failure in a temporary fs-exfat fixture and its initial AArch64 check encountered a host-only workspace dependency (`memchr` through `serde_json`/`tools/benchcmp`). Later diagnosis identified package-scoped Joyeuse checking as the relevant target check and a controlled temporary directory as the test-storage approach. These findings do not make the original B7 run pass.

M3-B.8 records the subsequent controlled host-validation recovery: targeted fs-exfat test 1/1; full `cargo test --offline` exit 0 with no failed tests (ignored tests remain ignored); package-scoped Joyeuse `aarch64-unknown-none` check; workspace Clippy with warnings denied; `cargo fmt --check`; and `git diff --check` all reported passing. Exact command output not preserved in this worktree is not reconstructed here. These results validate host code/build checks only. They are not device observations and do not establish runtime handoff, ownership or hardware functionality.

## Why M4 host-side work may proceed

M3's unresolved runtime evidence blocks operations that depend on a real handoff; it does not prevent independent work on pure algorithms and interface contracts. M4 may begin only inside the boundaries below, with any handoff-dependent component isolated behind an explicit interface whose prerequisites remain unknown until evidenced. This transition does not mark M3 complete and does not authorize hardware access.

### Permitted M4 work

- Pure parsing and data structures.
- Timer arithmetic and deterministic host tests.
- Mock GIC, timer and UART interfaces.
- Architecture-independent service contracts.
- Static analysis and host-side validation.

### Prohibited by this transition

- MMIO or system-register access for hardware initialization.
- Actual GIC, timer or UART initialization or interrupt-controller activation.
- Device bring-up, boot, reboot, flashing, recovery operations or payload execution.
- Treating M3 host checks, QEMU, static firmware inspection or candidate policies as proof of a real runtime handoff.
- Assuming verified Joyeuse register addresses, interrupt IDs, EL, security state, MMU/cache state, RAM map, UART route or payload ownership where evidence is absent.

Any M4 work that depends on an unverified handoff must expose that dependency in its API and return an explicit unavailable/unknown result rather than guessing.

## Conditions for resuming M3 runtime work

M3 runtime work may be reconsidered only after all of the following are satisfied:

1. A source-specific, exact intended boot path is identified and its payload entry contract is supported by reliable evidence: entry address/ABI, exception and security level, CPU identity, stack bounds and SP, vector base, DAIF, system-register access policy, MMU/cache/coherency and FP/ASIMD state.
2. An authoritative source establishes a complete physical RAM and reservation inventory for that exact path, including secure/firmware, hypervisor, DMA/CMA, framebuffer, ramoops and other protected ranges, plus exclusive payload ownership of every range proposed for use.
3. Any M3-A API change needed for proof production or completeness is explicitly authorized, reviewed, and preserves sealed, subject-bound, fail-closed allocation authority. No synthetic fixture or caller-supplied claim may be treated as production ownership evidence.
4. The remediated M3-B.3 snapshot receives a new independent review; all blocking findings are resolved or explicitly accepted by the owner without misrepresenting runtime facts.
5. A device-specific, non-persistent and recoverable test path is supported by evidence, with an explicit procedure, observables and recovery plan. Any device operation requires separate explicit owner authorization.

Until then, map completeness, payload RAM ownership, selected runtime DTB, actual entry state, RAM-only boot support, recovery and device acceptance remain `UNKNOWN` or `BLOCKED`; device bring-up and payload execution remain unauthorized.

## Evidence and scope

This status transition changes documentation only. It does not modify M3-A implementation, alter validator behavior, close review findings or authorize M4 hardware work. Existing M3 findings and reports are preserved as historical records.
