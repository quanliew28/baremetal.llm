# Phase 40 · Alioth and Joyeuse board inventory

The shared [board module](../../crates/platform-api/src/board.rs) identifies Alioth and Joyeuse. The Android path checks both product and board platform. The device-tree path accepts an exact board token in the root model or compatible list. Conflicting identities and chipset-only names fail. The Alioth kernel consumes the existing device label through this module. The Joyeuse crate uses the same identity rules.

| Device | Android product | Platform | SoC family | Evidence in this phase |
|---|---|---|---|---|
| POCO F3 | alioth | kona | SM8250 | Read-only Android inventory, host tests, kernel build |
| Redmi Note 9 Pro Global | joyeuse | atoll | SM7125 | Prior [inventory](../M1-DEVICE-INVENTORY.md), synthetic DTB and host tests, freestanding crate check |

## Read-only Android inventory

Run `tools/phase40/inventory.sh` with one device selected in ADB. For multiple devices, set `ANDROID_SERIAL` to the chosen device. This reads two product properties, present and online CPU lists, and MemTotal. It does not reboot or write to the phone.

On the connected Alioth the probe reported eight present, eight online, and 7,963,713,536 bytes of Linux memory. The topology adapter preserves sparse CPU IDs and leaves unobserved affinities, frequencies and clusters unknown. The family name comes from the profile. Linux memory is not an allocator budget for a boot payload.

## Inspect a captured DTB offline

```sh
cargo run --locked --manifest-path platform/joyeuse/Cargo.toml --example inspect -- tools/phase40/synthetic.dtb
cargo test --locked -p platform-api
cargo test --locked --manifest-path platform/joyeuse/Cargo.toml
cargo check --locked --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none
```

The 508-byte [fixture](../../tools/phase40/synthetic.dtb) comes from [synthetic.dts](../../tools/phase40/synthetic.dts). Rebuild it with `dtc -I dts -O dtb tools/phase40/synthetic.dts -o tools/phase40/synthetic.dtb`. All fixture addresses are fictitious. The inspector found two memory banks, two fixed reservations including the header entry, and one dynamic pool.

The inspector takes a bounded byte slice and supports FDT v17, two address cells, two size cells, an untranslated reserved-memory node, up to 16 RAM banks and 128 fixed reservations. It rejects truncated data, overlapping RAM, arithmetic overflow, incompatible boards and unsupported layouts. Dynamic reservations are counted without assigning addresses. It reports declarations only and cannot establish which memory the bootloader has released.

## Hardware boundary

Joyeuse supports offline inspection and [host-side boot-contract validation](../M3B3-VALIDATOR.md). The matching boot handoff, memory ownership, initial CPU state, timer access, display ownership and recovery path are still unresolved in the [roadmap](../ROADMAP-JOYEUSE.md). No Joyeuse boot image, MMIO bindings or physical device run are claimed. Do not load an Alioth image on Joyeuse.
