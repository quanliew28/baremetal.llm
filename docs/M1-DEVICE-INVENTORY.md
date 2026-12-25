# M1 — Joyeuse hardware and boot inventory

**Target:** Xiaomi Redmi Note 9 Pro Global (`joyeuse`), Qualcomm SM7125 / Snapdragon 720G
**M1 status:** **COMPLETE WITH LIMITATIONS** — the device/source/firmware inventory is consolidated. Critical payload-entry and memory-safety prerequisites remain UNKNOWN and block M3 bring-up. No custom bare-metal payload was executed.
**Base:** M2 commit `ea475fc88d7ecb45dd10a77cdf941aba972bd131` on the owner-reported `codex/project-setup` baseline.
**Primary source revision:** mainline Linux `torvalds/linux` commit [`a79543c10b2022bbe6bc557a4c2f945f3b959e9e`](https://github.com/torvalds/linux/commit/a79543c10b2022bbe6bc557a4c2f945f3b959e9e). This source is not proven to match the installed stock firmware.

## Evidence and confidence

Evidence labels describe what the cited evidence establishes, not the certainty of runtime behavior:

- `SOURCE-VERIFIED`: explicitly present in a pinned source or cited project documentation.
- `FIRMWARE-INSPECTED`: artifact contents inspected offline on the host; this does not establish installed-device runtime behavior.
- `DEVICE-OBSERVED`: read-only value observed on the normally booted Android/Linux device or live DTB; this does not establish custom-payload behavior.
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

Actual-device observations are consolidated in §12. They supersede the earlier statement below that runtime features had not been observed; they do not prove feature availability from a custom payload.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Mainline DTS is under the arm64 Qualcomm tree. | `SOURCE-VERIFIED` | [`arch/arm64/boot/dts/qcom`](https://github.com/torvalds/linux/tree/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High for the kernel source target; does not establish a custom payload’s entry state. |
| The SM7125 DTS includes `sc7180.dtsi`, changes eight CPU compatibles to `qcom,kryo465`, and the common DTS declares eight PSCI-enabled CPU nodes under one `cpu-map` cluster. | `SOURCE-VERIFIED` | [`sm7125.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125.dtsi#L1-L14) and [`sc7180.dtsi` CPU nodes/map](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L81-L318), same commit. | High for declarations. This does not establish physical cluster layout, core ordering, MPIDRs observed at entry, supported PSCI calls, or safe SMP startup. |
| Linux `/proc/cpuinfo` exposes `asimd`, `fphp`, `asimdhp`, `asimddp` and the listed crypto/system features. | `DEVICE-OBSERVED` for Linux-reported features; direct architectural feature-register captures and custom-payload availability are `UNKNOWN`. | Owner-provided read-only device observations summarized in §12. | Linux exposure does not prove bare-metal access and does not independently establish ARMv8.2-A. Initial architectural state at payload entry remains `UNKNOWN`. |
| Exception level, security state, MMU/cache state, boot arguments and `CNTFRQ_EL0` at payload entry. | `UNKNOWN` | No joyeuse boot log or verified handoff contract. | These block a safe entry implementation. Alioth handoff facts do not transfer. |

## 3. Boot chain and image evidence

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Joyeuse root DTS declares `qcom,board-id = <0x50022 1>`. | `SOURCE-VERIFIED` | `sm7125-xiaomi-joyeuse.dts`, linked above; mainline commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | This is a DTS property only. Bootloader matching rules, DTB selection and overlay application are **UNKNOWN**. |
| Official EEA package `joyeuse_eea_global_images_V14.0.5.0.SJZEUXM_20230613.0000.00_12.0_eea_a94f3350b5.tgz` was inspected offline; `boot.img` and `recovery.img` are Android boot images with 4096-byte page size, kernel offset `0x8000`, ramdisk offset `0x1000000`. | `FIRMWARE-INSPECTED` for artifact format; exact installed partition contents remain `UNKNOWN`. | Owner-provided inspection corresponds by package/build label to observed fingerprint `V14.0.5.0.SJZEUXM`; see §12 for artifact hashes and DTBO details. | Offsets are image-format offsets, not physical load addresses. This does not establish ABL/XBL handoff, entry EL, MMU/cache state, DTB handoff or payload conditions. Matching package version/fingerprint alone does not independently prove installed partition contents. |
| Offline `file` inspection identifies `dtbo.img` as an Android DTBO artifact, `abl.elf` as 32-bit ARM ELF, and `xbl.elf` / `hyp.mbn` as AArch64 ELF. | `FIRMWARE-INSPECTED` for these artifact formats. | Owner-provided official EEA package inspection; hashes and DTBO metadata are recorded in §12. | Artifact identification does not prove execution, installed contents, or bootloader handoff behavior. |
| `fastboot boot` support/reliability and a recovery path for this target. | `UNKNOWN` | No joyeuse-specific reproducible device evidence available. | Do not claim RAM-only boot is supported or reliable. No payload was run. |
| Generic Qualcomm boot stages or EL behavior. | `UNKNOWN` for joyeuse-specific handoff. | No exact ABL/XBL documentation tied to this firmware was supplied. | Generic platform descriptions cannot establish target entry conditions. |

## 4. Physical memory and reserved memory

The runtime map and reservations observed through Android/Linux are recorded in §12. These observations do not define safe standalone-payload memory.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Live DTB `/memory/reg` declares three RAM ranges totalling 6 GiB. | `DEVICE-OBSERVED` for the live DTB declaration; safe payload-usable ranges are `UNKNOWN`. | Owner-provided live-DTB observation, detailed in §12. | The declaration is not an allocator map. Firmware/secure-world/hypervisor occupancy and active DMA at payload entry, and whether any range can be reclaimed, remain `UNKNOWN`. `/proc/meminfo`, `/proc/iomem` and Android free memory do not establish safe bare-metal RAM. |
| Runtime reserved-memory declarations, five CMA pools (232 MiB total), and a separate 20 MiB QSEECom DMA pool. | `DEVICE-OBSERVED` for the live DTB/kernel reports; payload-time ownership/reclaimability are `UNKNOWN`. | Owner-provided live-DTB and dmesg observations in §12. Pinned mainline [`sm7125-xiaomi-common.dtsi` reserved-memory](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L45-L108), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`, declares several regions including MPSS, Venus, CDSP, ADSP, WLAN, GPU, splash, pstore and RMTFS. | High confidence that those declarations appear in this source; low confidence that they equal the installed firmware’s final runtime map. Some declarations are common/include-level, not a measured physical map. The pinned mainline common DTS and the installed firmware's live DTB are separate evidence sources. The former establishes source declarations only; the latter records the declarations observed on the running device. Their equivalence has not been established. Reconcile all ranges before use. |
| The DTS contains a `simple-framebuffer`/splash declaration using address `0x9c000000` and 1080×2400/4320-byte stride metadata. | `SOURCE-VERIFIED` as a DTS declaration only. | [`sm7125-xiaomi-common.dtsi` chosen/framebuffer and splash nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38), same commit. | **Runtime framebuffer address: `UNKNOWN`.** `0x9c000000` is not verified as the target’s live/usable joyeuse framebuffer address. Do not hardcode or write to it. DTS metadata does not prove bootloader scanout, ownership, pixel byte order, cache policy, or lifetime. |
| Runtime ramoops/pstore address and preservation across reset. | `UNKNOWN` | Mainline common DTS has a pstore declaration; no exact-device runtime evidence. | Do not rely on DTS declaration as persistent diagnostics or write to any region. |

## 5. GIC and timer

Runtime Linux/live-DTB observations are recorded in §12; source declarations below remain separately identified.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Source DTS declares GICv3; the live DTB also reports GICD `0x17A00000`/64 KiB, GICR `0x17A60000`/1 MiB, PDC Atoll `0x0B220000`/1 KiB and maintenance PPI 9. Linux reports interrupt activity on CPUs 0–7. | `SOURCE-VERIFIED` for source declarations; `DEVICE-OBSERVED` for live DTB/Linux observations. | [`sc7180.dtsi`, interrupt-controller node](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3708-L3735), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | The pinned GICR node declares redistributor stride `0x20000`; this is a source-node property, not an independent runtime measurement. Custom-payload GIC security/access state and safe initialization/use remain **UNKNOWN**. ITS operational status is **UNKNOWN**. Do not confuse Linux virtual IRQ numbers with GIC interrupt IDs. Do not substitute alioth values. |
| Source DTS declares architected and memory-mapped timers; live DTB reports MM timer `0x17C20000`/4 KiB and `clock-frequency` 19.2 MHz. Linux reports active architectural timer counters on CPUs 0–7 and clocksource `arch_sys_counter`. | `SOURCE-VERIFIED` for source declarations; `DEVICE-OBSERVED` for live DTB/Linux observations. | [`sc7180.dtsi` timer nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3735-L3755), [`arm,armv8-timer`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L4875-L4888), same commit. | High for declarations. Direct `CNTFRQ_EL0`, custom-payload timer access and inherited state remain **UNKNOWN**. The DT property does not prove the register value. Do not assume alioth’s frequency. |

## 6. UART and debug

Runtime console observations are recorded in §12; physical pin access remains unresolved.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| Shared SoC DTS describes GENI UART controllers, including a `qcom,geni-debug-uart` node at `serial@a88000`. | `SOURCE-VERIFIED` DTS declaration. | [`sc7180.dtsi` UART nodes](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L925-L950) and [debug UART](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L1318-L1342), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | High for the common DTS. Joyeuse pinmux, clock, board enablement, voltage, connector/test-pad exposure, baud and console routing are **UNKNOWN**. A SoC UART node is not evidence of physical access. |
| A safe early debug channel and bootloader diagnostic access. | `UNKNOWN` | No target observation or firmware-specific diagnostic documentation supplied. | USB gadget output also requires a working device-mode implementation; it is not established as an early console. |

## 7. Display and framebuffer

Live-DTB panel selections and bootargs are recorded in §12; the exact physical panel remains unresolved.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| The mainline common DTS declares framebuffer geometry 1080×2400, stride 4320, format `a8r8g8b8`, with a corresponding splash reservation. | `SOURCE-VERIFIED` DTS declaration only. | `sm7125-xiaomi-common.dtsi` chosen and `reserved-memory` links in §4; commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | Runtime base (including `0x9c000000`), availability, format interpretation, scanout state, cache attributes and ownership are **UNKNOWN**. Do not hardcode or write this address. |
| Exact joyeuse panel vendor/model, DSI lane/mode/timings, init sequence, reset and regulators. | `UNKNOWN` | No matching panel node or firmware-matched device source established here. The common DTS disables `dispcc` and comments on retaining simplefb; this is not a panel identification. | Do not copy alioth panel data or infer a usable direct-DSI path. |

## 8. Touch and input

Live-DTB touch declarations are recorded in §12. They provide evidence of supported controller compatibles, but do not conclusively identify the physical controller fitted to this handset.

| Claim / value | Evidence | Source / revision | Confidence, limitations and open questions |
|---|---|---|---|
| The live DTB contains an enabled touchscreen node with FocalTech FTS and Novatek NVT SPI compatible entries, and maximum coordinates of 1079 × 2399. | `DEVICE-OBSERVED` for live-DTB declarations. | Owner-provided live-DTB observation, detailed in §12. | The compatible list does not conclusively identify the fitted controller. Exact controller, bus implementation, address, IRQ, GPIOs, regulator configuration and initialization sequence remain `UNKNOWN`. |
| Touch controller identity and operational status on the target handset. | `UNKNOWN` beyond the compatible declarations above. | No controller-specific runtime test or verified hardware identification. | Do not assume FocalTech, Novatek or alioth FT3658U is the actual fitted controller. |
| Bootloader-provided input interface. | `UNKNOWN` | No target observation or bootloader documentation. | Keep touch out of early bring-up until identified and safely initialized. |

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
| GICv3 and architected timer descriptions agree with the common SoC DTS; live DTB and Linux observations confirm GICv3, timer configuration and runtime activity. | `SOURCE-VERIFIED` for pinned DTS declarations; `DEVICE-OBSERVED` for live-DTB configuration and Linux runtime activity. | GIC and timer nodes in [`sc7180.dtsi`](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi#L3708-L3755), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`; owner-provided runtime observations in §12. | Linux interrupt and architectural timer activity have been observed; live timer DT property reports 19.2 MHz. Custom-payload GIC access/security state, routing and initialization remain `UNKNOWN`; direct `CNTFRQ_EL0` remains `UNKNOWN`. |
| USB DWC3 and related resource addresses are platform-source information. | `SOURCE-VERIFIED` as DTS declarations | [`sm7125-xiaomi-common.dtsi` USB configuration](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L429-L450) and [`sc7180.dtsi` controller description](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sc7180.dtsi), same commit. | Source-level only; runtime initialization, role, PHY state and address usability remain **UNKNOWN**. Do not treat source addresses as runtime-approved constants. |
| A 2× Cortex-A76 / 6× Cortex-A55 configuration and ARMv8.2-A architectural capabilities are reported in secondary material. | Secondary information for exact core marketing labels and architecture revision; Linux-exposed CPU features are `DEVICE-OBSERVED`. | Antigravity report/follow-up supplied in conversation; exact source URL and verified source revision/commit SHA: `UNKNOWN`. Owner-provided Linux observations are detailed in §12. | Linux reports eight logical CPUs and exposes ASIMD, FP16 and dot-product features, among others. These observations do not independently establish ARMv8.2-A, direct architectural feature-register values, custom-payload feature availability or safe SMP startup. Exact physical core mapping remains subject to §12 limitations. |
| LineageOS `sm6250-common` reports boot header v2, kernel base 0, page size 4096 and an included DTB. | Secondary/community configuration; not stock-image evidence | Antigravity report/follow-up supplied in conversation; source revision and verified commit SHA **UNKNOWN**. | Applies to that community configuration only. Installed stock boot image format and geometry remain **UNKNOWN**. |
| Touchscreen and panel variants are reported for the broader `miatoll` family. | Secondary family information; live-DTB touch declarations are `DEVICE-OBSERVED`. | Antigravity report/follow-up supplied in conversation; owner-provided live-DTB observations in §12. Exact secondary source revision and verified commit SHA: `UNKNOWN`. | Live DTB has an enabled touch node with FocalTech FTS and Novatek NVT SPI compatible entries and coordinate maxima 1079 × 2399; these alternatives do not identify the physical controller. Panel profiles and boot-argument discrepancy are in §12; exact physical panel remains `UNKNOWN`. |
| UFS 2.1 is a product indication, while the pinned mainline common DTS uses `jedec,ufs-2.0`. | Product information is secondary; DTS declaration is `SOURCE-VERIFIED` | DTS: [`sm7125-xiaomi-common.dtsi` UFS enablement](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L413-L427), commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. Product indication: Antigravity report/follow-up supplied in conversation; source revision and verified source SHA **UNKNOWN**. | Do not infer the physical device or negotiated runtime generation from either product wording or the DTS compatible string. Exact runtime configuration remains **UNKNOWN**. |
| The follow-up's conclusion that `0x9c000000` was not present in the common DTS is superseded by direct source verification. | `SOURCE-VERIFIED` for declaration; runtime `UNKNOWN` | [`sm7125-xiaomi-common.dtsi` framebuffer declaration](https://github.com/torvalds/linux/blob/a79543c10b2022bbe6bc557a4c2f945f3b959e9e/arch/arm64/boot/dts/qcom/sm7125-xiaomi-common.dtsi#L12-L38); joyeuse board DTS above includes the common DTS; commit `a79543c10b2022bbe6bc557a4c2f945f3b959e9e`. | Source declares `framebuffer@9c000000`, 1080×2400, stride 4320 and `a8r8g8b8`. Presence, validity and usability at runtime remain **UNKNOWN**. This is not free RAM and must not be hardcoded as usable memory. |

The Antigravity report/follow-up did not include ADB or fastboot commands, tests on the phone, repository modifications or commits. No Antigravity source SHA is asserted; source SHAs in that material were not verified here and are explicitly **UNKNOWN**. These materials are corroborative research, not device-observed evidence.

Mainline DTS sources are GPL-2.0 and are cited as research. Do not copy implementation code into Apache-2.0 files without provenance and license review.

## 11. Device acquisition method and safety

ADB device authorization succeeded. Magisk root-shell access was authorized and `uid=0(root)` was observed. Read-only `getprop`, `/proc` (including CPU, memory, I/O map, command line and interrupts), `dmesg`, and live device-tree inspections were performed. `/sys/firmware/fdt` was acquired through `adb exec-out` and decompiled offline. No exact timestamps or command transcript are asserted here.

No fastboot command, flash, erase, format, partition write, experimental payload boot or deliberate reboot was performed. No persistent device modification was made as part of this inventory.

## 12. Read-only device observations (Android 12 / MIUI EEA)

Evidence supplied by the owner from a normally booted device and its live DTB. Classification is `DEVICE-OBSERVED`; no custom payload was executed. The captured `/sys/firmware/fdt` file was 607215 bytes; SHA-256 `89f90ca9a7b834fc9e39323a73ffb92c624c43e26b4768ea448372091463aef4`. This identifies the captured file only; it does not prove correspondence to the pinned mainline DTS or a particular stock firmware. The raw DTB is not claimed to be committed to this repository. Device observations apply to the reported handset/build and do not replace pinned source evidence.

### Official firmware and DTBO cross-correlation

Owner-provided read-only analysis identifies the installed EEA package as `joyeuse_eea_global_images_V14.0.5.0.SJZEUXM_20230613.0000.00_12.0_eea_a94f3350b5.tgz`, matching the observed build `V14.0.5.0.SJZEUXM`. These are firmware-artifact observations (`FIRMWARE-INSPECTED` for offline artifact contents); the listed hashes are recorded values and are not independently verified against Xiaomi-published checksums. The package filename and build label match the observed Android build fingerprint. This is a version-level correlation, not cryptographic proof that the extracted artifacts are identical to the currently installed partitions.

| Artifact | SHA-256 |
|---|---|
| `boot.img` | `90482f50af16306efae3a9da8411b7ffe4eeec4da45174a3ae552ad4bfb2d694` |
| `recovery.img` | `41f72ff1920b1388a46b84b91b5ed0e0acea99a78cf8a04afb7edc5290771e6f` |
| `dtbo.img` | `16b073c4c108e6b41e9a0e7f5575ffb20bf0cfe3b4577306bad8084362d5f065` |
| `vbmeta.img` | `fd58efc220d61793cdc45357cbe639474dcb2b1596a2258e91f1958fdf30e7fe` |
| `abl.elf` | `5dcd28a91ea83b921dd74084e71473e3f0d69115975ec414e42b70b92bbbba55` |
| `xbl.elf` | `92f7bed9ae488a1cf5212753b504f417669f9b56c21b1ddd13f9c4c64a379e35` |
| `hyp.mbn` | `fb45db30a9b6a723b26f128c4856bcd98949e9588f489b961462b7b4b7ba17ae` |

`file` identified boot/recovery as Android boot images with page size 4096, kernel offset `0x8000`, ramdisk offset `0x1000000`; `dtbo.img` is a decoded Android DTBO table; `abl.elf` is 32-bit ARM ELF, `xbl.elf` and `hyp.mbn` are AArch64 ELF. These are format observations only: image offsets do not establish physical load addresses or custom-payload entry conditions.

The inspected DTBO header reports magic `0xd7b7ab1e`, total size 5622020, header size 32, entry size 32, 30 entries, entries offset 32, page size 4096, version 0. JOYEUSE overlay entries 1 (`qcom,atoll-ab-idp`, MSM ID `<0x1bb 0x00>`, board ID `<0x50022 0x01>`) and 15 (`qcom,atoll-idp`, MSM ID `<0x197 0x00>`, same board ID) were identified. The captured live DTB root reports model `wcd937x Audio Codec AB IDP JOYEUSE`, compatibles `qcom,atoll-ab-idp`, `qcom,atoll-ab`, `qcom,idp`, MSM ID `<0x1bb 0x00>` and board ID `<0x50022 0x01>`, matching overlay entry 1. This is strong `DEVICE-OBSERVED` cross-correlation with `FIRMWARE-INSPECTED` DTBO metadata. Do not infer that `androidboot.dtbo_idx=1` has been mapped to table entry 1; bootloader index semantics remain UNKNOWN.

The firmware contains panel profiles `dsi_ft8756_huaxing_vid_display`, `dsi_nt36672c_video_display`, `dsi_nt36675_tianma_vid_display`, `dsi_rm69299_visionox_amoled_vid_display`, `dsi_rm69299_visionox_amoled_cmd_display`, and simulation profiles. Runtime bootargs select `dsi_ft8756_huaxing_vid_display`, while `androidboot.lcmtype` names `dsi_nt36672c_huaxing_fhd_video_display`; the live list also includes NT36675 Tianma. FT8756 is a strong runtime configuration indicator, not conclusive identification of the physically fitted panel. Exact panel/controller and touchscreen hardware remain partially unresolved.

### Evidence summary

| Area | Observed evidence | Classification / limitation |
|---|---|---|
| Identity | `joyeuse`, Redmi Note 9 Pro, platform `atoll`, hardware `qcom`; Android 12, MIUI EEA `V14.0.5.0.SJZEUXM`; fingerprint `Redmi/joyeuse_eea/joyeuse:12/SKQ1.211019.001/V14.0.5.0.SJZEUXM:user/release-keys`. | `DEVICE-OBSERVED`; not alioth/SM8250. |
| CPU | 8 logical CPUs; Linux-reported CPU identification fields correspond to implementer `0x51`, part `0x805` on CPU0–5 and part `0x804` on CPU6–7. This is a Linux-exposed observation, not a direct `MIDR_EL1` capture from a custom payload; reported hardware `Qualcomm Technologies, Inc SM7125`. Features include ASIMD, FP16, dot-product and listed crypto/system features. | `DEVICE-OBSERVED`; Linux exposure does not prove custom payload access. Six-plus-two grouping is supported by MIDR/capacity data, not a clock/topology guarantee. |
| Live CPU DT | Eight nodes, MPIDRs `0x000` through `0x700` in `0x100` steps; capacities `0x400` for first six, `0x6cc` for last two; `arm,armv8`, PSCI enable-method. PSCI 1.0 via SMC declared. | `DEVICE-OBSERVED`; arbitrary-payload PSCI usability and initial CPU state `UNKNOWN`. |
| RAM | DT ranges: `[0x80000000,0xBCC00000)` (0x3CC00000 bytes), `[0x100000000,0x200000000)` (0x100000000 bytes), `[0xC0000000,0x100000000)` (0x40000000 bytes); total 6 GiB. The latter two combine to `[0xC0000000,0x200000000)`. | `DEVICE-OBSERVED`; not all safe or available to payload. `MemTotal=5714584 kB` is OS accounting, not physical map. |
| GIC/PDC | Live DT GICv3: GICD `0x17A00000`/64 KiB, GICR `0x17A60000`/1 MiB, stride `0x20000`; maintenance PPI 9. PDC `qcom,pdc-atoll` at `0x0B220000`/1 KiB. Linux interrupt domains/counters active on CPUs 0–7. | `DEVICE-OBSERVED`; Linux virtual IRQs are not GIC IDs. ITS not established active. |
| Timers | Architected timer active on all CPUs; clocksource `arch_sys_counter`. DT MM timer at `0x17C20000`/4 KiB, frequency property 19.2 MHz, seven frames (six later frames disabled). | `DEVICE-OBSERVED`; `CNTFRQ_EL0` remains `UNKNOWN`, and DT frequency is not direct register evidence. |
| UART | Live alias `/soc/qcom,qup_uart@a88000`; cmdline console/earlycon use `0xa88000`, 115200n8. | `DEVICE-OBSERVED`; physical pin access and safe payload setup `UNKNOWN`. |
| Display/touch | Live DT lists two display definitions; bootarg selects FT8756 Huaxing, while `androidboot.lcmtype` names NT36672C Huaxing. Touch node is `ok`, compatible list FocalTech FTS and Novatek NVT SPI, max coordinates 1079×2399. | `DEVICE-OBSERVED`; selector discrepancy and compatible alternatives do not establish exact fitted panel/controller. |
| Boot state | Cmdline reports verifiedbootstate `orange`, vbmeta device state `unlocked`, and `androidboot.secureboot=1`. | `DEVICE-OBSERVED`; do not infer arbitrary-image boot permission. |

### Runtime reserved memory and CMA

The live reserved-memory evidence supplied includes: `hyp_region` 0x80000000/6 MiB; `xbl_aop_mem` 0x80700000/1.25 MiB; `sec_apps_region` 0x808ff000/4 KiB; `smem` 0x80900000/2 MiB; `removed_region` 0x80b00000/57 MiB; modem 0x86000000/132 MiB; camera 0x8e400000/5 MiB; NPU 0x8e900000/5 MiB; video 0x8ee00000/5 MiB; CDSP 0x8f300000/30 MiB; ADSP 0x91100000/40 MiB; WLAN 0x93900000/2 MiB; GPU 0x93b15000/8 KiB; splash 0x9c000000/23 MiB; DFPS 0x9d700000/1 MiB; ramoops 0x9d800000/4 MiB; QSEECom 0x9e000000/20 MiB; secure CDSP 0x9f400000/30 MiB. Classification: `DEVICE-OBSERVED`; no region is approved for payload use.

Dmesg reports five CMA pools: `mem_dump_region` 0xFD800000/36 MiB, `qseecom_ta_region` 0xFC800000/16 MiB, `adsp_region` 0xFC000000/8 MiB, `linux,cma` 0xFA000000/32 MiB, `secure_display_region` 0xF1400000/140 MiB. Sum = 232 MiB = 237568 KiB, matching reported `CmaTotal`. `qseecom_region` 20 MiB is a separate DMA pool and is not included in that sum. Dynamic/reusable pools include the named ADSP, CMA, memory-dump, QSEECom-TA and secure-display regions.

#### Memory ownership and reclaimability limitations

The addresses and sizes above describe live-DTB reserved-memory declarations and kernel-reported memory pools. They do not establish that any region is free, reclaimable or safe for a standalone payload. Reusable, `shared-dma-pool` and CMA properties describe Linux/kernel memory-management arrangements; they are not permission for an independent payload to overwrite or reclaim those ranges. The separate QSEECom DMA pool and all `no-map` reservations must be treated conservatively. Exact firmware, secure-world, hypervisor and active-DMA ownership at hypothetical payload entry remains `UNKNOWN`. No physical range is approved for payload use.

#### Reserved-memory overlap anomaly

The kernel reports `OF: reserved mem: OVERLAP DETECTED!`: `disp_rdump_region@9c000000` and `cont_splash_region@9c000000` both describe `[0x9C000000, 0x9D700000)`, one 23 MiB physical interval. This is an unresolved anomaly; do not assume it is harmless or count it twice. The surrounding live reserved map does not establish payload-safe RAM.

### Boot-entry and memory-safety unknowns

The observed runtime does not resolve these custom-payload prerequisites: entry mechanism/address; entry exception level; initial MMU, cache/coherency and PSTATE.DAIF state; DTB delivery/register; PSCI usability from entry context; secondary-CPU release protocol; actual `CNTFRQ_EL0`; safe RAM after firmware/hypervisor/secure-world/DMA reservations and occupancy; physical UART accessibility; or whether the unlocked bootloader permits the intended non-destructive loading path. All remain `UNKNOWN`. Do not infer safety from Android free memory, `MemTotal`, `iomem`, or the existence of a live DTB.

## 13. M1 status and remaining blockers

**M1: COMPLETE WITH LIMITATIONS.** The inventory and evidence consolidation are complete for this investigation milestone. §12 records device-observed runtime and firmware-inspected artifact evidence; those observations do not demonstrate custom-payload operation.

M3 device bring-up remains blocked because these prerequisites are `UNKNOWN`: payload entry mechanism/address; entry exception and security level; initial MMU, cache, coherency and processor state; DTB handoff convention; PSCI usability and secondary CPU startup from the intended entry context; direct `CNTFRQ_EL0`; safe payload-usable RAM and firmware/secure-world/hypervisor/DMA ownership; physical UART accessibility; and a safe non-persistent loading and recovery path.

**M1 completion does not authorize M3 device bring-up, payload execution, rebooting, fastboot operations or any persistent device modification.**

### M1 exit criteria

The following criteria describe residual limitations; they do not claim payload functionality:

1. Hardware claims distinguish pinned source, firmware-inspected artifact and device-observed evidence, with limitations recorded.
2. Joyeuse-specific data is separated from common SM7125 data and from alioth/SM8250 evidence.
3. Runtime/device observations are distinctly labelled and sensitive identifiers are redacted.
4. Memory and boot handoff claims do not rely on DTS declarations alone; unresolved values remain `UNKNOWN`.
5. RAM-only boot support and recovery are either established from reliable joyeuse-specific evidence or explicitly remain `UNKNOWN` and block M3 device planning.
6. The owner-provided Antigravity report is reconciled as independent evidence without attributing it to a Git commit unless one exists.
7. Owner review of the final inventory classification is pending. M1 completion does **not** authorize M3 or device testing.
