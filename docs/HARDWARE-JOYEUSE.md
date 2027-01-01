# Xiaomi Redmi Note 9 Pro (`joyeuse`) hardware dossier

> [Current validation boundary](M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md) · [Run the inspector and tests](PORTING.md)

The canonical M1 inventory, with provenance and evidence limits for each subsystem, is [`docs/M1-DEVICE-INVENTORY.md`](M1-DEVICE-INVENTORY.md). This dossier is a hardware reference; DTS declarations below do not establish device runtime state.

**Status:** M1 source/observed hardware reference; current device observations are consolidated in M1
**Reviewed:** 2026-12-31
**Target source tree:** upstream Linux `torvalds/linux`, commit [`a79543c10b2022bbe6bc557a4c2f945f3b959e9e`](https://github.com/torvalds/linux/commit/a79543c10b2022bbe6bc557a4c2f945f3b959e9e). This is a mainline Linux source snapshot, not demonstrated to match any installed Android firmware.
**Project snapshot:** `baremetal.llm` commit `658faf7057f20fbd82d7a8eeaf0be502d547dc3e` (2026-12-25); working tree already had unrelated deletion/modifications before this task.

## Evidence conventions and limitations

`SOURCE-VERIFIED` means a fact is explicitly present in the cited public source. It does not mean tested on the project owner's phone. `UNKNOWN` means this source set does not establish the fact. No `DEVICE-TESTED` claims are made. The joyeuse DTS is a small board file which includes the SM7125/SC7180 common description; for shared SoC nodes, both files are cited. Device trees describe what a kernel expects and can omit firmware-established state or vendor-only devices.

The exact device identity, Android build, kernel build and live DT model/compatible are recorded in the canonical M1 inventory from read-only observations. Exact firmware-matched merged-DTB correspondence, bootloader behavior, board revision and exact installed partition contents remain UNKNOWN. Public Android trees called `miatoll` also cover curtana/excalibur/gram; a shared node there is not automatically proof for joyeuse. Do not treat any addresses below as a ready-to-use bare-metal map without matching a live joyeuse DTB and handoff.

## 1. Identity and SoC

| Fact | Finding | Evidence and scope |
|---|---|---|
| Board identity | `model = "Xiaomi Redmi Note 9 Pro (Global)"`; `compatible = "xiaomi,joyeuse", "qcom,sm7125"`; `qcom,board-id = <0x50022 1>` | **SOURCE-VERIFIED**, board-specific: [`sm7125-xiaomi-joyeuse.dts`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts#L8-L16). Does not verify the connected handset. |
| SoC family | SM7125, sold as Snapdragon 720G | **SOURCE-VERIFIED** for this DTS compatible. Qualcomm marketing name is corroborated by public product/device references, but the live handset platform ID remains **UNKNOWN**. |
| Mainline SoC description | SM7125 includes `sm7125.dtsi`, which includes `sc7180.dtsi`; all eight CPUs are overridden to `qcom,kryo465` | **SOURCE-VERIFIED**: [`sm7125.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125.dtsi#L1-L14), [`sc7180.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi). |
| RAM size / SKU | **UNKNOWN**; commercial/device-tree family supports multiple capacities. No exact handset SKU or live `/proc/meminfo` was provided. | No physical capacity can be inferred from the generic `memory@80000000` node: it intentionally has size zero for the bootloader to fill. |

## 2. CPU and execution environment

The SC7180 common DTS declares eight CPUs (`cpu@0` through `cpu@700`) with `enable-method = "psci"`, and places all eight in one `cpu-map` cluster. This is the DT logical topology, not a measured physical cluster/cache topology. The compatible override makes them Kryo 465; the detailed microarchitecture/core revision, MIDR values, frequencies, MPIDRs observed on the target, and firmware power behavior are **UNKNOWN** from this board file. Do not infer the two-cluster arrangement or operating frequencies from marketing tables for another Miatoll variant.

| Item | Finding | Evidence |
|---|---|---|
| Execution ISA | AArch64 Linux-compatible platform implied by the arm64 DTS location; exact payload entry state is **UNKNOWN**. | Mainline source is [`arch/arm64/boot/dts/qcom`](https://github.com/torvalds/linux/tree/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom). It does not prove which EL, MMU/cache state, registers or arguments a bare-metal payload receives. |
| CPU count and DT topology | 8 CPUs; `cpu-map` currently lists all eight under cluster0; PSCI enable method. | [`sc7180.dtsi` CPU nodes and map](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L81-L318). |
| Exception levels / boot handoff | **UNKNOWN** for joyeuse. Do not copy alioth's EL1-nonsecure assumptions. | No joyeuse boot log, ABL source contract, or tested handoff is in this checkout/source set. |
| Secondary CPU startup | Device tree says PSCI; conduit/version/function availability and safe bare-metal CPU_ON behavior are **UNKNOWN**. | [`sc7180.dtsi` PSCI and CPU nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L81-L318) and [PSCI node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L585-L596). |
| NEON / FP / crypto / dot product | **UNKNOWN at runtime on target.** AArch64/Kryo 465 implies an ARMv8-class CPU but is not adequate evidence for enabling optional dot-product, FP16, or crypto paths. | Use `ID_AA64PFR0_EL1`, `ID_AA64ISAR0_EL1`, `ID_AA64ISAR1_EL1` or kernel feature exposure on the exact device before dispatch. Current upstream `backends/aarch64` runtime detection can remain a candidate, but its assumptions require audit. |
| Thermal and frequency control | **UNKNOWN** for safe bare-metal use. Android/SoC has thermal and cpufreq machinery, but its exact joyeuse node/firmware contract was not established here. | No driver interaction recommended until exact live DT and source are matched. |

## 3. Physical memory and reservations

The common SoC DTS contains `memory@80000000` with `reg = <0 0x80000000 0 0>` and comment that the bootloader fills the size. Thus **the public mainline DTS does not establish a physical RAM bank size or full map**. It does contain explicit reserved-memory entries, but some values are common-SoC firmware allocations and may be changed/overlaid by Android firmware. The board DTS changes/defines additional reservations.

Joy(euse) common DTS declared reservations include:

| Node | Address / size from DTS | Meaning / caveat |
|---|---:|---|
| `mpss_mem` | `0x86000000 + 0x08400000` | Modem remote processor reservation, `no-map`. |
| `venus_mem` | `0x8ee00000 + 0x00500000` | Video firmware allocation, `no-map`. |
| `cdsp_mem` | `0x8f300000 + 0x01e00000` | CDSP reservation, `no-map`. |
| `adsp_mem` | `0x91100000 + 0x02800000` | ADSP reservation, `no-map`. |
| `wlan_mem` | `0x93900000 + 0x00200000` | WLAN reservation, `no-map`. |
| `gpu_mem` | `0x93b15000 + 0x00002000` | GPU-related reservation, `no-map`. |
| `cont_splash_mem` | `0x9c000000 + 1080*2400*4` (0x009e3400 bytes) | Splash buffer reservation, `no-map`; simple framebuffer node describes same geometry. This is not proof ABL leaves it active for a bare-metal handoff. |
| `pstore_mem` | `0x9d800000 + 0x00400000` | `ramoops` in this mainline common DTS. |
| `rmtfs_mem` | `0xfa601000 + 0x00200000` | Remote filesystem shared memory. |

Source: [`sm7125-xiaomi-common.dtsi`, root/chosen/reserved-memory](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L8-L108). It deletes inherited `ipa_fw_mem` and `rmtfs_mem`, then redeclares `rmtfs_mem` at a joyeuse common address. This is a warning that even the common SoC reservations are board-specific overlays, not a safe static RAM map.

**UNKNOWN:** actual DRAM banks/size; secure-world/hypervisor carveouts in installed firmware; dynamic CMA and DMA pools; payload/kernel load address; allocator-safe usable ranges; whether addresses are relocated by bootloader; framebuffer lifetime/ownership; IOMMU mappings. Before any allocator, obtain a read-only live FDT and kernel `/proc/iomem` from the exact firmware and reconcile all reservations.

## 4. Interrupts and timers

| Item | Finding | Evidence |
|---|---|---|
| Interrupt controller | Common DTS declares `compatible = "arm,gic-v3"` at node `interrupt-controller@17a00000`; it also declares an ITS child. | **SOURCE-VERIFIED** at shared SoC level: [`sc7180.dtsi` GIC](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3708-L3735). This does not establish joyeuse live redistributor layout, security configuration, interrupt routing, or whether the ITS is enabled by its final DTS. |
| GIC register resources / IRQ IDs | Node resources and per-device interrupt declarations exist in common DTS, but **do not use alioth GIC constants or assume any individual interrupt mapping**. Resolve from the merged joyeuse DT. | Same GIC source above plus each peripheral node. |
| Architected timer | Common DTS declares `arm,armv8-timer`; a memory-mapped timer is also present. | **SOURCE-VERIFIED**: [`sc7180.dtsi` timer nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3735-L3755) and [architected timer](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L4875-L4888). |
| Counter frequency and access | **UNKNOWN** for target runtime. Do not import alioth's 19.2 MHz constant or assume physical timer access under Qualcomm firmware. | Read `CNTFRQ_EL0`, inspect `arm,armv8-timer` interrupts in the merged DT, and establish EL/hypervisor behavior using a non-destructive approved test. |

## 5. Boot chain, image format, and non-persistent boot

**UNKNOWN (all joyeuse-specific boot claims):** exact boot stages and versions, Android boot/vendor_boot/init_boot header version, page size, image placement/entry point, required DTB/DTBO handling, kernel command line, bootloader lock state, `fastboot boot` acceptance, payload exception level and recovery behavior. Public existence of Android boot-image tooling or bootloader fastboot mode is not proof that this device accepts a RAM-only custom image.

The mainline joyeuse DTS root has `qcom,board-id = <0x50022 1>`; that is evidence for a DT board selector in this Linux board file only, not a complete ABL DTB selection recipe. Do not reuse the alioth `ANDROID!` header geometry, offsets, appended DTB strategy, `fastboot boot` result, or recovery claim. Obtain version/build fingerprint and read-only boot image metadata / bootloader query output for the actual handset before proposing an experiment. No phone commands were run for this research.

## 6. UART and debug

The common SoC DTS defines a GENI debug UART (`serial@a88000`, compatible `qcom,geni-debug-uart`) and several other GENI UART controllers; presence in SoC description does **not** show that joyeuse board pins, clocks, mux, voltage, or connector expose a usable UART. **Board-level UART availability and pinout: UNKNOWN.** Source: [`sc7180.dtsi` UART nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L925-L950) and [debug UART node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L1318-L1342). The board common DTS does not set `stdout-path`. USB debug may be possible but is not an early console until USB device mode is initialized and host protocol is implemented.

## 7. Display, DSI, and framebuffer

The pinned mainline joyeuse common DTS declares a `/chosen` `simple-framebuffer` with address `0x9c000000`, resolution `1080 × 2400`, stride `4320` bytes and format `a8r8g8b8`; it also declares a corresponding splash reservation. These values are **SOURCE-VERIFIED as DTS declarations only** in [`sm7125-xiaomi-common.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38) at commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. They are not `DEVICE-OBSERVED` or `DEVICE-TESTED`. In particular, `0x9c000000` is **UNKNOWN as a runtime framebuffer address for the target handset** and must not be presented as usable memory or hardcoded. Handoff availability, scanout state, channel byte order, cache attributes and lifetime remain **UNKNOWN**.

The common file also sets `&dispcc { status = "disabled"; }` with a comment about disabling until a panel driver can retain simplefb. It does not describe a joyeuse panel node/driver. Therefore exact panel vendor/model, DSI mode/lanes/timings, init sequence, reset, regulators, and direct bare-metal DSI support are **UNKNOWN**. It is unsafe to copy the alioth POCO F3 panel data or claim that framebuffer handoff works based on this node alone.

Source: [`sm7125-xiaomi-common.dtsi` chosen and framebuffer](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38), [reserved splash](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L85-L100), [display clock override](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L328-L338).

## 8. Storage, USB, and touch

| Component | Source findings | Status for bare metal |
|---|---|---|
| Internal storage | Common DTS enables `ufs_mem_hc` with `jedec,ufs-2.0`, UFS PHY and supplies. Common SC7180 node identifies controller resource at `0x01d84000`, one lane, and interrupt specifier `<GIC_SPI 265 ...>`. These values are DTS source, not a validated active firmware map. | UFS likely based on board DTS, but exact physical part, negotiated mode, live controller state, DMA/SMMU constraints and read-only safe handoff are **UNKNOWN**. Alioth's UFS controller base/attachment code is not reusable unchanged. Sources: [UFS common enablement](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L413-L427), [SoC UFS node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L1548-L1608). |
| Removable storage | Board DTS enables `sdhc_2` (four-bit bus, card detect GPIO 69, supplies). | **SOURCE-VERIFIED** interface; exact card presence and controller state **UNKNOWN**. [SDHC board config](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L345-L351), [controller node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L2829-L2871). |
| USB | Board common DTS enables `usb_1` and DWC3 with `dr_mode = "peripheral"`, `maximum-speed = "high-speed"`; HS and QMP PHY nodes enabled. | **SOURCE-VERIFIED** device-mode configuration in this mainline DTS, not bare-metal gadget behavior. Alioth DWC3 constants/setup may differ; exact connector role/USB-C policy and handoff clocks are **UNKNOWN**. [DWC3 board config](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L429-L450), [SoC USB nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3067-L3150). |
| Touch | No touch controller node appears in the mainline joyeuse common DTS. Absence is not proof hardware is absent; vendor DT/kernel may describe it. | Controller/bus/address/IRQ/reset/regulators/firmware all **UNKNOWN**. Do not assume alioth FT3658U SPI. |

No storage write path or device command was used. Any future storage work must remain read-only and must account for Android's active UFS/SMMU/firmware state.

## 9. ARM64 / NEON implications for inference

The platform is an arm64 SoC and the existing shared engine has a scalar correctness backend plus `backends/aarch64` with runtime feature probing. This is a promising reusable software layer, but no joyeuse device feature registers were read and no inference workload was run. NEON/ASIMD availability, FP16 arithmetic, dot-product, cache line geometry, page size, memory bandwidth, sustained clocks, usable RAM and thermal limits are **UNKNOWN** at device level. Keep scalar available; use only runtime-detected instruction features and validate numerical parity on actual joyeuse before performance claims. GPU/Adreno 618 or Qualcomm DSP/NPU use is outside confirmed evidence and is not required for initial CPU bring-up.

## 10. Provenance index

1. Mainline joyeuse board DTS, GPL-2.0: [`sm7125-xiaomi-joyeuse.dts`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts).
2. Mainline SM7125 device overlay, GPL-2.0: [`sm7125.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125.dtsi).
3. Mainline common platform and peripherals, GPL-2.0: [`sc7180.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi).
4. Mainline Xiaomi board additions, GPL-2.0: [`sm7125-xiaomi-common.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi).
5. Project architecture and alioth implementation: local commit `658faf7057f20fbd82d7a8eeaf0be502d547dc3e`, especially `docs/ARCHITECTURE.md`, `platform/alioth/src/{board,boot,mmu,uart,screen,touch,usb,ufs_*}.rs`, `drivers/sm8250/src/*`, and `docs/hardware/alioth-capability-matrix.md`. These describe alioth, not joyeuse evidence.

## 11. Outstanding evidence checklist

- [ ] Read-only `adb getprop` identity/build fingerprint and redacted `/proc/cpuinfo`, `/proc/meminfo`, `/proc/iomem` from exact phone.
- [ ] Firmware-matched joyeuse DTB/DTBO, kernel repo URL, exact commit and build fingerprint; compare live merged DT with mainline.
- [ ] Bootloader version/state, exact boot image header metadata, and documented non-persistent boot behavior; no experiment without approved recovery procedure.
- [ ] Live DRAM banks, all reservations, payload address constraints, exception level/MMU/cache state.
- [ ] GIC version/resources/redistributors/interrupt map and timer frequency/access policy.
- [ ] Board UART exposure, panel and touch controller identifiers, active framebuffer format/ownership.
- [ ] UFS and SD hardware details, SMMU/DMA setup, USB PHY/role behavior.
- [ ] Read target ARM feature registers and check inference backend dispatch/parity.

## 12. M2 platform skeleton status

`platform/joyeuse/` now exists as an isolated, host-testable Rust crate. **HOST-TESTED:** its pure board-identity matcher accepts the exact mainline joyeuse board compatible and rejects SoC-only `qcom,sm7125` / generic `qcom,atoll` identities. Its topology module records only the eight logical CPU nodes in the cited common DTS; it does not assign physical core types or MPIDRs. It contains no MMIO, `unsafe`, boot entry, allocator, or runnable hardware driver.

The platform crate intentionally has no concrete GIC, USB, timer, DRAM, framebuffer, or ramoops runtime addresses. The pinned mainline DTS does source-declare several such resources, but its correspondence to the installed firmware and entry handoff has not been verified. This is a conservative software boundary, not a claim that the hardware values do not exist.
