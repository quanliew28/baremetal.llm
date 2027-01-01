# Xiaomi Redmi Note 9 Pro (`joyeuse`) — Hardware Architecture

**Document status:** Initial research baseline; incomplete
**Target:** Xiaomi Redmi Note 9 Pro, codename `joyeuse`
**Project:** `baremetal.llm` joyeuse port
**Last reviewed:** 2026-12-25

> This document is a research notebook, not a complete hardware specification. Values marked **TO VERIFY** must not be used as implementation constants. Do not infer the board memory map, register addresses, interrupt numbers, clock configuration, panel sequence or boot arguments from another phone.

## 1. Device identity

| Property | Current value | Evidence |
|---|---|---|
| Commercial name | Xiaomi Redmi Note 9 Pro | Product identity |
| Device codename | `joyeuse` | **TO VERIFY on target device** |
| SoC | Qualcomm Snapdragon 720G | **SOURCE-VERIFIED at product-family level; verify exact board** |
| Qualcomm platform identifier | SM7125 family | **TO VERIFY against device kernel/device tree** |
| CPU architecture | 64-bit Arm (AArch64 capable) | **TO VERIFY exact kernel/userspace and boot mode** |
| GPU | Qualcomm Adreno 618 | Product specification; direct bare-metal access **UNKNOWN** |
| RAM | Configuration-dependent; commonly 6 GB variants exist | **VERIFY actual installed capacity** |
| Display | 6.67-inch FHD+ class panel | Exact panel vendor/model **UNKNOWN** |
| Touch controller | UNKNOWN | Must identify from exact `joyeuse` device tree |
| Storage | UNKNOWN for this unit | Identify exact storage controller/type from DT/kernel |

### Device identity commands (read-only)

Run with Android booted and USB debugging enabled:

```bash
adb shell getprop ro.product.device
adb shell getprop ro.product.vendor.device
adb shell getprop ro.build.product
adb shell getprop ro.product.model
adb shell getprop ro.board.platform
adb shell getprop ro.hardware
adb shell getprop ro.boot.hardware
adb shell getprop ro.build.fingerprint
adb shell cat /proc/meminfo
adb shell cat /proc/cpuinfo
```

Redact serial numbers, IMEI, account identifiers and other private data before sharing output.

## 2. SoC overview

The commercial specification identifies Snapdragon 720G and Adreno 618. This is not sufficient to initialize the SoC bare-metal.

The following details must be extracted from the exact `joyeuse` kernel source, device tree, firmware interface documentation or authoritative Qualcomm documentation:

- Exact SoC/platform and silicon revision.
- CPU cluster topology, MPIDR values and supported exception levels.
- Physical address width and RAM banks.
- Secure/non-secure memory regions and firmware reservations.
- GIC implementation, distributor/redistributor addresses and interrupt routing.
- Generic/system timer availability and frequency.
- Clock, reset, regulator and power-domain topology.
- UART/debug path, if exposed by this board and boot chain.
- IOMMU/SMMU configuration and DMA constraints.
- Storage controller and boot media.
- Display subsystem and panel connection.
- Thermal sensors and safe operating constraints.

**Do not copy SM8250/alioth register maps or initialization sequences into this platform.**

## 3. CPU and execution environment

| Area | Status | Notes |
|---|---|---|
| Instruction set | AArch64 expected | Confirm build target and actual entry state |
| CPU core model/topology | Kernel topology observed | D3 kernel sysfs: package IDs 0/1, core IDs and sibling lists; physical die/package boundaries remain UNKNOWN |
| Exception level at payload entry | UNKNOWN | Depends on boot chain and handoff |
| MMU state at entry | UNKNOWN | Must be measured/documented |
| Cache state at entry | UNKNOWN | Must be handled according to verified handoff |
| Secondary CPU startup | UNKNOWN | Keep SMP disabled until proven |
| NEON/FP | Expected on this class of ARMv8 CPU; verify runtime feature exposure | Gate optimized code on detected features |

For early bring-up, use one core only. Record the entry exception level, relevant system registers, cache/MMU state and core affinity before enabling complex services.

## 4. Memory architecture

The installed RAM capacity is not the same as the RAM region available to a bare-metal payload. Firmware, secure-world components, modem, DSP, GPU, camera and other subsystems may reserve physical memory.

Required investigation:

1. Obtain the exact `joyeuse` device tree matching the installed firmware/kernel.
2. Extract `/memory`, `/reserved-memory`, CMA and relevant firmware carve-outs.
3. Compare device-tree declarations with boot logs and kernel memory initialization.
4. Identify the payload's actual load address and size constraints from the boot chain.
5. Define a conservative initial allocator only after the physical map is supported by evidence.

| Memory item | Address / size | Status |
|---|---:|---|
| DRAM banks | UNKNOWN | Do not guess |
| Secure/firmware reservations | UNKNOWN | Extract from exact DT and boot logs |
| Kernel/payload load address | UNKNOWN | Verify boot image and bootloader handoff |
| Framebuffer region | UNKNOWN | Check bootloader handoff; do not assume |
| DMA-coherent regions | UNKNOWN | Determine from DT/IOMMU configuration |

## 5. Boot chain and deployment

The boot chain is device/firmware-specific. Do not assume a generic Qualcomm flow or assume that `fastboot boot` is supported.

Research and document:

- Current bootloader version and lock state (read-only query only).
- Boot image format and header version used by this firmware.
- Whether the relevant payload is expected in `boot`, `vendor_boot`, `init_boot` or another container.
- Required image header fields, page size, command line and device tree handling.
- Whether a non-persistent boot method is supported for this exact device.
- Recovery path to the normal OS.

**Safety policy:** no `fastboot flash`, `fastboot erase`, partition writes, bootloader unlock/lock, or firmware flashing. Any future boot experiment requires owner approval and a written recovery procedure.

## 6. Device tree and kernel source research

The exact `joyeuse` device tree is a primary source for board-level information. Record the repository URL, exact commit, file path and node for every fact extracted.

Search for:
- `compatible` strings and root model
- CPU and CPU topology nodes
- `/memory` and `/reserved-memory`
- `interrupt-parent`, interrupt controller and timer nodes
- `chosen`, bootargs and stdout-path
- UART, clocks, resets and regulators
- interconnects, power domains and thermal zones
- storage controller and PHY
- display/MDSS/DSI and panel node
- touch controller, GPIOs and regulators
- USB controller and PHY
- IOMMU/SMMU and DMA constraints

A device tree for `curtana`, `excalibur`, `gram` or another Miatoll-family phone is a lead only, not proof that the same board component exists in `joyeuse`.

Suggested research locations (verify current repository and branch before relying on them):
- LineageOS device tree: https://github.com/LineageOS/android_device_xiaomi_joyeuse
- LineageOS kernel source: https://github.com/LineageOS/android_kernel_xiaomi_sm6250
- Xiaomi firmware/device repositories: search for the exact `joyeuse` branch and matching firmware release.

Record exact revisions; branch names can move.

## 7. Peripherals

### 7.1 UART / early console
Status: **UNKNOWN**

Find a documented UART exposed by the board and its pinmux/clock/power requirements. Do not guess GPIOs or MMIO addresses. If no safe console is available, investigate alternative bootloader-provided diagnostics before attempting board-level probing.

### 7.2 Display
Status: **UNKNOWN**

The commercial panel resolution does not identify the panel controller, DSI lane configuration, reset sequence, regulators, clocks or framebuffer format.

First investigate whether the bootloader leaves a framebuffer available and whether its address, format, stride and lifetime are documented. Direct panel initialization is a later milestone.

### 7.3 Touch
Status: **UNKNOWN**

Identify the exact controller and its bus, interrupt GPIO, reset GPIO, regulators and firmware requirements from the exact device tree.

### 7.4 Storage
Status: **UNKNOWN**

Identify the actual storage device and controller from the exact DT and kernel sources. Initial model loading should use a read-only path. Do not write to Android partitions.

### 7.5 USB
Status: **UNKNOWN**

Identify controller/PHY, role configuration, clocks, regulators and whether a usable USB debug path is possible without Android.

### 7.6 GPU / DSP / accelerators
GPU family: Adreno 618 (product-level identification). Bare-metal GPU, DSP, NPU or modem access: **UNKNOWN and out of initial scope**.

The first inference target should be CPU-only using the portable backend. GPU/DSP acceleration must not block basic boot or CPU inference.

### 7.7 Thermal and power
Status: **UNKNOWN**

Find thermal sensors, throttling interfaces and safe operating constraints. Benchmarking must monitor temperature and stop if thermal behavior is unsafe or unknown.

## 8. `baremetal.llm` porting implications

| Upstream area | Initial disposition |
|---|---|
| Shared inference crates | Reuse where platform-independent |
| Portable/scalar backend | Keep as correctness baseline |
| AArch64 backend | Audit feature assumptions; test on target |
| `platform/alioth` | Reference only; do not copy board-specific setup blindly |
| QEMU platform | Preserve for generic tests; not evidence of `joyeuse` support |
| Common Rust abstractions | Reuse only after validating their assumptions |
| Display/storage/console drivers | Reuse only if controller and interface match |

Suggested initial platform boundary, subject to upstream conventions:

```text
platform/
  alioth/       # preserve upstream
  joyeuse/      # new target-specific implementation
```

## 9. Hardware fact ledger

Update this table as evidence is collected.

| Fact | Value | Evidence level | Source / revision | Notes |
|---|---|---|---|---|
| Device codename | `joyeuse` | TO VERIFY | Device read-only properties | |
| SoC | Snapdragon 720G | SOURCE-VERIFIED (product level) | Product specification | Confirm silicon/platform ID |
| Platform ID | SM7125 family | TO VERIFY | Exact kernel/DT | |
| DRAM map | UNKNOWN | UNKNOWN | | |
| Boot entry state | UNKNOWN | UNKNOWN | | |
| GIC | Live-DT declarations observed | D2 live DT / M1 hash match | `docs/M1-DEVICE-INVENTORY.md` D2 | Runtime access, routing, security and initialization remain UNKNOWN |
| Timer | Live-DT and Linux runtime baseline observed | D2 live DT / D4 runtime | `docs/M1-DEVICE-INVENTORY.md` D2/D4 | CNTFRQ_EL0, timer access, PPI mapping, payload delivery and EL/trap state remain UNKNOWN |
| GIC | UNKNOWN | UNKNOWN | | |
| Timer | UNKNOWN | UNKNOWN | | |
| UART | UNKNOWN | UNKNOWN | | |
| Display panel | UNKNOWN | UNKNOWN | | |
| Touch controller | UNKNOWN | UNKNOWN | | |
| Storage controller | UNKNOWN | UNKNOWN | | |
| USB controller | UNKNOWN | UNKNOWN | | |

## 10. References and provenance

Add exact links, commit hashes, file paths and retrieval dates when research is performed. Prefer the exact firmware-matched `joyeuse` sources over generic device-family documentation.

- Product overview: https://www.hdblog.it/schede-tecniche/redmi-note-9-pro_i4329/
- Device tree lead: https://github.com/LineageOS/android_device_xiaomi_joyeuse
- Kernel source lead: https://github.com/LineageOS/android_kernel_xiaomi_sm6250
- Upstream baremetal.llm: https://github.com/quanliew28/baremetal.llm

## 11. Next actions

- [ ] Capture and redact read-only `getprop` and `/proc` output from the actual phone.
- [ ] Confirm `joyeuse` and exact board/platform identifiers.
- [ ] Identify the firmware-matched device tree and kernel revisions.
- [ ] Extract CPU, memory, reserved-memory, timer, interrupt and chosen/boot nodes.
- [ ] Identify the boot image format and non-persistent boot capabilities without changing device state.
- [ ] Replace `UNKNOWN` entries only when supported by traceable evidence.
