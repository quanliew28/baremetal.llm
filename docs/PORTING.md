# Hardware support and porting

| Target | Evidence | Boundary |
|---|---|---|
| POCO F3, Alioth, Snapdragon 870 | Android and RAM-only bare-metal inference on a physical phone | Use that handset’s own device tree and firmware |
| Redmi Note 9 Pro, Joyeuse, SM7125 | Host inventory, boot-contract validator and freestanding crate build | No validated runtime handoff or boot |
| QEMU ARM64 virt | Emulated kernel and inference tests | No handset peripheral or thermal evidence |
| Hosted computer | CLI, API workers and reference parity | A Mac and an Android POCO also ran one split model over USB |

## Verify the Joyeuse contract offline

```sh
cargo test --locked --manifest-path platform/joyeuse/Cargo.toml
cargo check --locked --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none
cargo run --locked --manifest-path platform/joyeuse/Cargo.toml --example inspect -- tools/phase40/synthetic.dtb
```

The fixture describes two banks, two fixed reservations and one dynamic reservation. It contains artificial addresses. The 36 host tests cover the combined platform crate. [PR #8](https://github.com/quanliew28/baremetal.llm/pull/8) added the [M3-B.3 validator](M3B3-VALIDATOR.md) alongside the inventory inspector. A snapshot passing the validator cannot establish live memory ownership.

Before implementing a new board, collect [firmware-matched evidence](M1-DEVICE-INVENTORY.md), reconcile CPU entry state and memory reservations with the [boot contract](M3B2-BOOT-CONTRACT.md), and document a recovery path. Keep unknown regions unavailable. Follow the [M3 boundary](M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md) and [Joyeuse roadmap](ROADMAP-JOYEUSE.md). Never reuse Alioth addresses or boot images on Joyeuse.

## Alioth only

Read [deployment](deployment.md) and [recovery](RECOVERY.md) before connecting. Select the intended serial explicitly, verify the product and bootloader unlock directly, and stop on uncertainty. Require a matching image manifest and the failsafe arguments. Keep Android partitions untouched.

```mermaid
flowchart LR
  Check[Verify Alioth and image] --> Boot[RAM boot]
  Boot --> Init[Initialize CPU and memory]
  Init --> Infer[Run inference]
  Infer --> Capture[Capture console result]
  Capture --> Android[Reboot and confirm Android]
  Init -->|Timeout| Reset[Watchdog reset]
  Infer -->|Timeout| Reset
  Reset --> Android
```
