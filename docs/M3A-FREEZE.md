# M3-A Freeze — Joyeuse

## Scope and approval

M3-A is **COMPLETE — APPROVED — FROZEN**. Final independent Codex review verdict: `APPROVED`, with no remaining actionable findings. The approved scope is host-only validation and models; it does not establish a bootable payload or device functionality.

## Approved implementation

- `platform/joyeuse/src/lib.rs`
- `platform/joyeuse/src/entry_state.rs`
- `platform/joyeuse/src/memory_model.rs`

The implementation provides boot entry-state representation, fail-closed handling of unknown state, bounded DTB header/root-compatible validation with Joyeuse conflict checks, and a fixed-capacity physical memory model. It does not authorize allocator ownership or reservation reclamation.

## Validation

- `cargo test --manifest-path platform/joyeuse/Cargo.toml` — 19 passed, 0 failed.
- `cargo clippy --manifest-path platform/joyeuse/Cargo.toml --all-targets -- -D warnings` — passed.
- `cargo check --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none` — passed.
- `cargo fmt --manifest-path platform/joyeuse/Cargo.toml -- --check` — passed.
- `git diff --check` — passed.

The implementation uses no `unsafe`, heap allocation, MMIO, or hardware initialization and preserves `no_std` compatibility. M1, M2, Alioth, QEMU, shared kernel, and SM8250 driver files were not changed by M3-A.

## Limitations and security invariants

Approval covers host-only behavior. `DtbHeaderProof` is not cryptographic content identity, full FDT validation, proof of physical accessibility, or authorization for bring-up. `HeaderValidated` remains insufficient for early bring-up. Memory provenance grants no allocator authority; allocation checks fail closed and reservations cannot be reclaimed.

The phone's payload loading and entry mechanism/address, register handoff, exception/security level, MMU/cache/DAIF state, live DTB handoff, safe RAM ownership, firmware/secure-world/hypervisor/DMA ownership, recovery and RAM-only boot path, verified diagnostic channel, and PSCI/SMP behavior remain unresolved. M3-A approval does not authorize device bring-up or payload execution.

## Git state at approval

The reviewed worktree was `joyeuse-m3a`, branch `antigravity/m3a-boot-contract`, at HEAD `1eb316ab9241ce82513066fcc92053fa3e0ef972`. The implementation was present as uncommitted/unstaged work. No commit or merge is claimed.

## M3-B status

M3-B is **NOT STARTED — READY TO BEGIN** as a planning milestone. Device bring-up remains blocked until the documented hardware and boot-contract blockers above are resolved. No device operation or payload execution is authorized by this freeze.
