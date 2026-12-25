# M1 — Joyeuse hardware and boot inventory

**Target:** Xiaomi Redmi Note 9 Pro Global (`joyeuse`), Qualcomm SM7125 / Snapdragon 720G
**M1 status:** **PARTIAL / NOT APPROVED** — source research is recorded; exact firmware and device inventory are still missing. No phone was accessed for this report.
**Base:** M2 commit `ea475fc88d7ecb45dd10a77cdf941aba972bd131` on the owner-reported `codex/project-setup` baseline.
**Primary source revision:** mainline Linux `torvalds/linux` commit [`a79543c10b2022bbe6bc557a4c2f945f3b959e9e`](https://github.com/torvalds/linux/commit/a79543c10b2022bbe6bc557a4c2f945f3b959e9e). This source is not proven to match the installed stock firmware.

## Evidence and confidence

Evidence labels describe what the cited evidence establishes, not the certainty of runtime behavior:

- `SOURCE-VERIFIED`: explicitly present in a pinned source or the cited project documentation.
- `DEVICE-OBSERVED`: read-only value observed on the actual device; none is claimed here.
- `DEVICE-TESTED`: function tested on the actual device; none is claimed here.
- `HOST-TESTED` / `EMULATED`: host or emulator evidence only; neither proves joyeuse behavior.
- `UNKNOWN`: not established for the target device/runtime.
- `BLOCKED`: currently cannot be established from available evidence.

**Confidence** below is confidence in the narrow statement as written. A high-confidence DTS statement is not a high-confidence claim about live hardware state.

## 1. Device identity and SoC

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Mainline board DTS model is `Xiaomi Redmi Note 9 Pro (Global)`; compatible list is `xiaomi,joyeuse`, `qcom,sm7125`; board ID is `<0x50022 1>`. | `SOURCE-VERIFIED` | [`arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts`, root node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts#L8-L16), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High confidence in that source. **UNKNOWN** whether this is the exact SKU and merged DT on the owner’s handset. Board ID is not a complete bootloader DT-selection recipe. |
| The joyeuse DTS identifies the SoC compatible as SM7125. Snapdragon 720G is the product-family name used by project/product references. | `SOURCE-VERIFIED` (DTS compatible); product naming is secondary-source level. | Same board DTS; local earlier dossier links [HDBlog product overview](https://www.hdblog.it/schede-tecniche/redmi-note-9-pro_i4329/) (no source commit/version recorded). | High for `qcom,sm7125` in the pinned DTS; medium for product-name mapping. Live silicon/platform ID and revision are **UNKNOWN**. Do not conflate this with alioth / SM8250 / `qcom,kona`. |
| A secondary product page lists Adreno 618 for this device family; this is not treated as a verified finding for the target handset. | `UNKNOWN` (secondary product reference only) | [HDBlog product overview](https://www.hdblog.it/schede-tecniche/redmi-note-9-pro_i4329/); exact revision/version **UNKNOWN**. | Low. Exact handset SKU, actual GPU identity, availability and bare-metal GPU support are **UNKNOWN**. Product-page information does not establish runtime behavior. |

## 2. CPU architecture and runtime features

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Mainline DTS is under the arm64 Qualcomm tree. | `SOURCE-VERIFIED` | [`arch/arm64/boot/dts/qcom`](https://github.com/torvalds/linux/tree/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High for the kernel source target; does not establish a custom payload’s entry state. |
| The SM7125 DTS includes `sc7180.dtsi`, changes eight CPU compatibles to `qcom,kryo465`, and the common DTS declares eight PSCI-enabled CPU nodes under one `cpu-map` cluster. | `SOURCE-VERIFIED` | [`sm7125.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125.dtsi#L1-L14) and [`sc7180.dtsi` CPU nodes/map](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L81-L318), same commit. | High for declarations. This does not establish physical cluster layout, core ordering, MPIDRs observed at entry, supported PSCI calls, or safe SMP startup. |
| NEON/ASIMD, FP16, dot-product, crypto features and runtime system-register values. | `UNKNOWN` | No joyeuse device register capture or firmware-matched kernel feature report available. | Must read the target’s architectural feature registers or use exact-device kernel feature exposure before dispatching optional instructions. Do not infer optional features from “Kryo 465” or a product page. |
| Exception level, security state, MMU/cache state, boot arguments and `CNTFRQ_EL0` at payload entry. | `UNKNOWN` | No joyeuse boot log or verified handoff contract. | These block a safe entry implementation. Alioth handoff facts do not transfer. |

## 3. Boot chain and image evidence

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Joyeuse root DTS declares `qcom,board-id = <0x50022 1>`. | `SOURCE-VERIFIED` | `sm7125-xiaomi-joyeuse.dts`, linked above; mainline commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | This is a DTS property only. Bootloader matching rules, DTB selection and overlay application are **UNKNOWN**. |
| Boot ROM/first-stage/ABL versions, bootloader identity, stock boot image version/header/page size, kernel/ramdisk/DTB offsets, command line and exact installed partition arrangement. | `UNKNOWN` | No firmware-matched image metadata, bootloader documentation or device inventory supplied. | Do not infer stock format from Android generation, another Miatoll model or a community build. |
| A LineageOS or other community boot-header configuration, if located, is secondary evidence only. | `BLOCKED` as evidence for stock firmware; exact joyeuse source revision/configuration is not established in this dossier. | Candidate device/kernel trees mentioned in older notes are unpinned leads, not verified evidence. Exact commit SHA: **UNKNOWN**. | It may describe that build’s packaging, not the installed stock image or ABL behavior. Obtain an exact repository/revision and keep the distinction explicit. |
| `fastboot boot` support/reliability and a recovery path for this target. | `UNKNOWN` | No joyeuse-specific reproducible device evidence available. | Do not claim RAM-only boot is supported or reliable. No payload was run. |
| Generic Qualcomm boot stages or EL behavior. | `UNKNOWN` for joyeuse-specific handoff. | No exact ABL/XBL documentation tied to this firmware was supplied. | Generic platform descriptions cannot establish target entry conditions. |

## 4. Physical memory and reserved memory

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Actual physical RAM size/banks and allocator-usable ranges. | `UNKNOWN` | Mainline common `sc7180.dtsi` declares `memory@80000000` with a zero size for bootloader population; this is not a live map. | Need exact live/firmware-matched DT plus read-only kernel memory evidence. No addresses should be used to initialize an allocator. |
| Firmware, secure-world, hypervisor, modem/DSP/GPU carve-outs, CMA and DMA pools on the installed handset. | `UNKNOWN` at runtime. | Pinned mainline [`sm7125-xiaomi-common.dtsi` reserved-memory](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L45-L108), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`, declares several regions including MPSS, Venus, CDSP, ADSP, WLAN, GPU, splash, pstore and RMTFS. | High confidence that those declarations appear in this source; low confidence that they equal the installed firmware’s final runtime map. Some declarations are common/include-level, not a measured physical map. Reconcile all ranges before use. |
| The DTS contains a `simple-framebuffer`/splash declaration using address `0x9c000000` and 1080×2400/4320-byte stride metadata. | `SOURCE-VERIFIED` as a DTS declaration only. | [`sm7125-xiaomi-common.dtsi` chosen/framebuffer and splash nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38), same commit. | **Runtime framebuffer address: `UNKNOWN`.** `0x9c000000` is not verified as the target’s live/usable joyeuse framebuffer address. Do not hardcode or write to it. DTS metadata does not prove bootloader scanout, ownership, pixel byte order, cache policy, or lifetime. |
| Runtime ramoops/pstore address and preservation across reset. | `UNKNOWN` | Mainline common DTS has a pstore declaration; no exact-device runtime evidence. | Do not rely on DTS declaration as persistent diagnostics or write to any region. |

## 5. GIC and timer

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Shared SoC DTS declares GICv3. It declares GICD at `0x17a00000` (`0x10000` bytes), GICR at `0x17a60000` (`0x100000` bytes), and an ITS child at `0x17a40000` (`0x20000` bytes) marked disabled. | `SOURCE-VERIFIED` DTS declarations. | [`sc7180.dtsi`, interrupt-controller node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3708-L3735), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High for source contents only. Live final DT, GIC security/access state, redistributor stride/routing, enabled ITS and required interrupt IDs remain **UNKNOWN**. Do not substitute alioth values. |
| Common DTS declares ARM architected timer (`arm,armv8-timer`) and a memory-mapped timer node. | `SOURCE-VERIFIED` | [`sc7180.dtsi` timer nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3735-L3755), [`arm,armv8-timer`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L4875-L4888), same commit. | High for declarations. Runtime counter frequency, timer interrupt IDs as delivered in final DT, physical/virtual timer access, hypervisor trapping and inherited state are **UNKNOWN**. Do not assume alioth’s frequency. |

## 6. UART and debug

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Shared SoC DTS describes GENI UART controllers, including a `qcom,geni-debug-uart` node at `serial@a88000`. | `SOURCE-VERIFIED` DTS declaration. | [`sc7180.dtsi` UART nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L925-L950) and [debug UART](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L1318-L1342), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High for the common DTS. Joyeuse pinmux, clock, board enablement, voltage, connector/test-pad exposure, baud and console routing are **UNKNOWN**. A SoC UART node is not evidence of physical access. |
| A safe early debug channel and bootloader diagnostic access. | `UNKNOWN` | No target observation or firmware-specific diagnostic documentation supplied. | USB gadget output also requires a working device-mode implementation; it is not established as an early console. |

## 7. Display and framebuffer

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| The mainline common DTS declares framebuffer geometry 1080×2400, stride 4320, format `a8r8g8b8`, with a corresponding splash reservation. | `SOURCE-VERIFIED` DTS declaration only. | `sm7125-xiaomi-common.dtsi` chosen and `reserved-memory` links in §4; commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | Runtime base (including `0x9c000000`), availability, format interpretation, scanout state, cache attributes and ownership are **UNKNOWN**. Do not hardcode or write this address. |
| Exact joyeuse panel vendor/model, DSI lane/mode/timings, init sequence, reset and regulators. | `UNKNOWN` | No matching panel node or firmware-matched device source established here. The common DTS disables `dispcc` and comments on retaining simplefb; this is not a panel identification. | Do not copy alioth panel data or infer a usable direct-DSI path. |

## 8. Touch and input

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Touch controller, bus (I2C/SPI), address, IRQ, GPIOs, regulator and firmware. | `UNKNOWN` | No joyeuse-specific controller evidence established in the pinned mainline common DTS examined. | Absence from this mainline DTS does not prove hardware absence. Do not assume alioth FT3658U. |
| Bootloader-provided input interface. | `UNKNOWN` | No target observation or bootloader documentation. | Keep touch out of early bring-up until identified. |

## 9. UFS, SD and USB

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Common DTS enables a UFS host described as `jedec,ufs-2.0`, with one lane and a UFS PHY. The SoC DTS node declares controller resource `0x01d84000` and an interrupt specifier. | `SOURCE-VERIFIED` DTS declaration. | [`sm7125-xiaomi-common.dtsi` UFS enablement](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L413-L427); [`sc7180.dtsi` UFS node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L1548-L1608), same commit. | High for declarations. Physical flash part, negotiated UFS generation, live host state, security, SMMU/DMA setup, partition layout and safe read-only attachment are **UNKNOWN**. These addresses are not runtime-approved constants. |
| Board common DTS enables `sdhc_2` with four-bit bus and card-detect GPIO declaration. | `SOURCE-VERIFIED` | [`sm7125-xiaomi-common.dtsi` SDHC config](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L345-L351), same commit. | High for source declaration. Card presence, routing, runtime controller state and usable read-only path are **UNKNOWN**. |
| Board common DTS enables USB DWC3 with `dr_mode = "peripheral"` and `maximum-speed = "high-speed"`, and enables PHY nodes. | `SOURCE-VERIFIED` | [`sm7125-xiaomi-common.dtsi` USB config](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L429-L450), same commit. | High for this DTS. Runtime role, USB-C/Type-C policy, PHY clocks/resets, fastboot exposure and bare-metal debug capability are **UNKNOWN**. No USB/fastboot commands were run. |
| Android partition layout, boot-related partitions and bootloader access restrictions. | `UNKNOWN` | No target inventory or stock image metadata supplied. | Do not infer from another device or community ROM. No storage writes are permitted. |

## 10. Source inventory and provenance limits

1. Mainline joyeuse board DTS, GPL-2.0: [`sm7125-xiaomi-joyeuse.dts`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`.
2. Mainline SM7125 include, GPL-2.0: [`sm7125.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125.dtsi), same commit.
3. Mainline common SoC description, GPL-2.0: [`sc7180.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi), same commit.
4. Mainline Xiaomi common board additions, GPL-2.0: [`sm7125-xiaomi-common.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi), same commit.
5. Project M2 architecture: repository commit `ea475fc88d7ecb45dd10a77cdf941aba972bd131`, especially `docs/M2-DESIGN-JOYEUSE.md` and `platform/joyeuse/`. M2 source is not device evidence. The owner-provided `docs/HARDWARE-JOYEUSE.md` is untracked and is not attributed to that commit.
6. Existing `docs/hardware/raw/*` evidence in the repository is labelled for alioth/POCO F3. It is **not joyeuse evidence** and is excluded from this inventory.
7. Antigravity M1 report and follow-up were supplied by the owner in conversation. They are not represented as repository files or Git commits. Their findings are reconciled below; no source revision or commit SHA is attributed to Antigravity.

### Reconciliation of the owner-provided Antigravity report

The report and follow-up are independent research material received in conversation. They did not include device execution, repository changes or commits. The classifications below distinguish corroboration against pinned source from secondary product information and device-runtime unknowns.

| Finding | Evidence classification | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| `joyeuse`, compatible `qcom,sm7125`, and board ID `<0x50022 1>` agree with the mainline joyeuse board DTS. | `SOURCE-VERIFIED` as DTS declarations | [`sm7125-xiaomi-joyeuse.dts`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-joyeuse.dts#L8-L16), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | Corroborates source identity only; exact handset SKU and runtime DT remain **UNKNOWN**. |
| GICv3 and architected timer descriptions agree with the common SoC DTS. | `SOURCE-VERIFIED` as family DTS declarations | [`sc7180.dtsi` GIC and timer nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3708-L3755), same commit. | These are SoC-family source descriptions. Operation, access policy, routing and frequency on this handset remain **UNKNOWN**. |
| USB DWC3 and related resource addresses are platform-source information. | `SOURCE-VERIFIED` as DTS declarations | [`sm7125-xiaomi-common.dtsi` USB configuration](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L429-L450) and [`sc7180.dtsi` controller description](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi), same commit. | Source-level only; runtime initialization, role, PHY state and address usability remain **UNKNOWN**. Do not treat source addresses as runtime-approved constants. |
| A 2× Cortex-A76 / 6× Cortex-A55 configuration, ARMv8.2-A, NEON, FP16 and dot-product capabilities are reported in secondary or architectural material. | Secondary information; runtime status `UNKNOWN` | Antigravity report/follow-up supplied in conversation; exact source URL and verified source revision/commit SHA: **UNKNOWN**. | CPU topology and features actually exposed at runtime remain **UNKNOWN**; no device observation or test was performed. |
| LineageOS `sm6250-common` reports boot header v2, kernel base 0, page size 4096 and an included DTB. | Secondary/community configuration; not stock-image evidence | Antigravity report/follow-up supplied in conversation; source revision and verified commit SHA **UNKNOWN**. | Applies to that community configuration only. Installed stock boot image format and geometry remain **UNKNOWN**. |
| Panel and touchscreen variants are reported for the broader `miatoll` family. | Secondary family information; handset-specific identity `UNKNOWN` | Antigravity report/follow-up supplied in conversation; exact source revision and verified commit SHA **UNKNOWN**. | Family variants do not identify the panel or touch controller fitted to this handset. |
| UFS 2.1 is a product indication, while the pinned mainline common DTS uses `jedec,ufs-2.0`. | Product information is secondary; DTS declaration is `SOURCE-VERIFIED` | DTS: [`sm7125-xiaomi-common.dtsi` UFS enablement](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L413-L427), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. Product indication: Antigravity report/follow-up supplied in conversation; source revision and verified source SHA **UNKNOWN**. | Do not infer the physical device or negotiated runtime generation from either product wording or the DTS compatible string. Exact runtime configuration remains **UNKNOWN**. |
| The follow-up's conclusion that `0x9c000000` was not present in the common DTS is superseded by direct source verification. | `SOURCE-VERIFIED` for declaration; runtime `UNKNOWN` | [`sm7125-xiaomi-common.dtsi` framebuffer declaration](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38); joyeuse board DTS above includes the common DTS; commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | Source declares `framebuffer@9c000000`, 1080×2400, stride 4320 and `a8r8g8b8`. Presence, validity and usability at runtime remain **UNKNOWN**. This is not free RAM and must not be hardcoded as usable memory. |

The Antigravity report/follow-up did not include ADB or fastboot commands, tests on the phone, repository modifications or commits. No Antigravity source SHA is asserted; source SHAs in that material were not verified here and are explicitly **UNKNOWN**. These materials are corroborative research, not device-observed evidence.

Mainline DTS sources are GPL-2.0 and are cited as research. Do not copy implementation code into Apache-2.0 files without provenance and license review.

## 11. Physical inventory proposal (not executed)

No ADB or fastboot command was run. If the owner later authorizes read-only Android capture, these are candidate commands while Android is already running:

| Proposed command | Information | Root / state effects / limitations |
|---|---|---|
| `adb shell getprop ro.product.device` (ripetere per `ro.product.vendor.device`, `ro.build.product`, `ro.product.model`, `ro.board.platform`, `ro.hardware`, `ro.boot.hardware` e `ro.build.fingerprint`) | Product, board and build identifiers. | Normally no root; reads properties only. Fingerprint may identify a custom ROM, not stock firmware. Redact sensitive identifiers before sharing. |
| `adb shell cat /proc/cpuinfo` | Kernel-exposed CPU IDs/features. | Normally no root; read-only. Kernel output may omit architectural feature detail. |
| `adb shell cat /proc/meminfo` | OS-visible memory totals. | Normally no root; read-only. Not a bare-metal usable memory map. |
| `adb shell cat /proc/iomem` | Kernel resource map, if exposed. | Normally no root, but Android may restrict or redact it. Read-only and not a substitute for the live DT/handoff. |
| `adb exec-out cat /sys/firmware/fdt` | Candidate live flattened device tree, if present and readable. | May be absent or permission-restricted; binary output should be handled locally and checked for secrets. Do not dump personal identifiers into reports. |

Fastboot queries may require changing the phone’s boot mode. They are intentionally not proposed as part of this read-only-running-Android capture; any such step needs separate owner approval. Do not execute `fastboot boot` or any payload as part of M1 without explicit authorization and a reviewed recovery procedure.

## 12. M1 blockers and exit criteria

### Blockers

- Exact handset identity, installed build fingerprint, kernel build and merged firmware DT are **UNKNOWN**.
- Actual DRAM banks and all runtime reservations are **UNKNOWN**.
- Bootloader identity, image format, kernel/ramdisk/DTB placement, entry EL/state, and non-persistent boot behavior are **UNKNOWN**.
- GIC/timer declarations are source-level only; live interrupt routing, counter frequency and access policy are **UNKNOWN**.
- Runtime ARM feature registers, exact panel/touch, accessible UART, UFS state and USB debug behavior are **UNKNOWN**.
- Antigravity report/follow-up was received in conversation and is reconciled in §10. Its source revisions are not fully identified; unsupported claims remain secondary or **UNKNOWN**, and no device validation is implied.

### M1 exit criteria

M1 can be proposed for owner review only when:

1. Every hardware claim points to a source URL/repository, exact commit where available, file/node and limitation.
2. Joyeuse-specific data is separated from common SM7125 data and from alioth/SM8250 evidence.
3. Runtime/device observations are distinctly labelled and sensitive identifiers are redacted.
4. Memory and boot handoff claims do not rely on DTS declarations alone; unresolved values remain `UNKNOWN`.
5. RAM-only boot support and recovery are either established from reliable joyeuse-specific evidence or explicitly remain `UNKNOWN` and block M3 device planning.
6. The owner-provided Antigravity report is reconciled as independent evidence without attributing it to a Git commit unless one exists.
7. Owner review explicitly approves M1 completion. This report does **not** claim M1 approval or authorize M3/device testing.
