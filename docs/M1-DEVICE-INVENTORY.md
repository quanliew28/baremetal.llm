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
- `DEVICE-OBSERVED-AS-DT`: property decoded from the live `/sys/firmware/fdt` blob; this does not prove register accessibility, hardware operation or bootloader selection history.
- `DEVICE-OBSERVED-AS-BOOT-ARGUMENT`: value present in the kernel command line; this does not prove bootloader selection, DTB/DTBO composition or effective firmware behavior.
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

### D1 — Device identity and environment evidence

This D1 record consolidates owner-provided direct read-only observations from a normally booted Joyeuse Android 12 / MIUI EEA environment. It is a new evidence addition to the canonical M1 inventory, not a new canonical inventory.

The exact command transcript and original artifact hashes were not supplied with the earlier D1 record. A later transcript artifact named `D1-transcript.txt` was supplied from a private host directory. Its accompanying `SHA256SUMS` records the digest `f7c1d95902b0a64b727aa140d4e70b33ba799f39fdde97d73324299ec5615762`. The previously documented host hash was `b120d3975d9f3e82951685fbac9445e5677d441e2295d926a89c2abc3dc46b03`. Subsequent read-only inspection found that the currently available transcript has SHA-256 `fb71103340670b806ac1ffcf08951cc3d0489f8d6123912967c8f32dfa6eb7b1` and contains material recorded after the D1 capture, including later D2 activity.

The accompanying checksum file preserves the originally reported digest, but no independent copy of the original D1 transcript was found. The original transcript's byte-for-byte identity therefore cannot now be independently verified. This is a provenance limitation, not evidence that the D1 acquisition did not occur. D1 device identity and environment observations remain recorded; no claim is made that the currently available transcript matches the original digest.

The transcript records acquisition timestamp `2026-12-31T18:05:25+01:00`, host Debian x86_64, ADB `get-state` reporting `device`, and Android commands executed through `sudo adb shell su -c`. Every command block in the transcript reports `EXIT_STATUS=0`. The transcript records Magisk root context `u:r:magisk:s0`.

No serial number, IMEI, MAC address, credential or full `/proc/cmdline` is reproduced.

#### Identity and system

- `DEVICE-OBSERVED`: manufacturer `Xiaomi`; brand `Redmi`; model `Redmi Note 9 Pro`; device codename `joyeuse`; product name `joyeuse_eea`; board platform `atoll`; hardware `qcom`.
- `DEVICE-OBSERVED` from the earlier owner-provided D1 observation: Android 12; SDK 31.
- `DEVICE-OBSERVED`: security patch 2023-06-01; build `V14.0.5.0.SJZEUXM`; build type `user`; build tags `release-keys`.
- `DEVICE-OBSERVED` from the earlier owner-provided D1 observation: fingerprint `Redmi/joyeuse_eea/joyeuse:12/SKQ1.211019.001/V14.0.5.0.SJZEUXM:user/release-keys`.
- The real transcript does not contain a successful `ro.build.version.release` or `ro.build.version.sdk` output and does not contain a fingerprint command. Android 12, SDK 31 and the fingerprint remain earlier owner-provided observations, not transcript-confirmed.
- `DEVICE-OBSERVED`: kernel `Linux 4.14.190-perf-ge5736035ab68`; architecture `aarch64`; build date `Tue Jun 13 10:16:06 CST 2023`; compiler `clang 10.0.7`.
- `DEVICE-OBSERVED`: `/proc/config.gz` is available. This proves availability of the configuration artifact, not that its contents have been reviewed.

#### Live Device Tree identity

- `DEVICE-OBSERVED` from the live Device Tree: model `wcd937x Audio Codec AB IDP JOYEUSE`.
- `DEVICE-OBSERVED` from the live Device Tree: compatible entries `qcom,atoll-ab-idp`, `qcom,atoll-ab`, `qcom,idp`.
- This is live-DT observation, not a direct register measurement and not proof that the live DTB corresponds to the pinned mainline Joyeuse DTS.

#### CPU environment

- `DEVICE-OBSERVED` from the earlier owner-provided D1 observation: CPU online/present/possible `0-7`.
- The real transcript command blocks for online/present/possible exited 0 but their outputs were empty. They do not transcript-confirm `0-7`.
- `DEVICE-OBSERVED`: architecture `AArch64`.
- `DEVICE-OBSERVED`: CPU implementer `0x51`.
- `DEVICE-OBSERVED`: CPUs 0–5 report part `0x805`, variant `0xd`, revision 14.
- `DEVICE-OBSERVED`: CPUs 6–7 report part `0x804`, variant `0xf`, revision 15.
- `DEVICE-OBSERVED`: hardware string `Qualcomm Technologies, Inc SM7125`.
- The numeric implementer/part/variant/revision values remain numeric. No core marketing name or physical cluster mapping is inferred from them without an authoritative architectural/source mapping.
- CPU online/present/possible observations do not prove custom-payload SMP startup or safe secondary-CPU release.

#### Root and security environment

- `DEVICE-OBSERVED` from the earlier owner-provided D1 observation: shell identity `uid=2000(shell)`.
- `DEVICE-OBSERVED`: Magisk root identity `uid=0(root)`.
- `DEVICE-OBSERVED`: Magisk version code `30700`.
- `DEVICE-OBSERVED`: SELinux `Enforcing`.
- Root Magisk access does not prove privileged access to ARM architectural system registers, GIC registers, timer registers or any other hardware interface.
- SELinux Enforcing is an environment observation, not proof of a specific policy allowance or denial for a future payload.

#### Boot properties

- `DEVICE-OBSERVED`: verified boot state `orange`.
- `DEVICE-OBSERVED` from the earlier owner-provided D1 observation: `flash.locked=0`.
- `DEVICE-OBSERVED`: vbmeta device state `unlocked`.
- `DEVICE-OBSERVED`: `veritymode=enforcing`.
- `DEVICE-OBSERVED`: slot suffix empty/not reported.
- `DEVICE-OBSERVED`: boot device `1d84000.ufshc`.
- `DEVICE-OBSERVED`: boot hardware `qcom`.
- `DEVICE-OBSERVED`: boot reason property `shutdown,userrequested`.

These properties are separate observations:

- `verifiedbootstate=orange` is not an AVB chain verdict.
- The real transcript's `ro.boot.flash.locked` command exited 0 but produced an empty output. `flash.locked=0` remains an earlier owner-provided observation, not transcript-confirmed.
- `flash.locked=0` and vbmeta `unlocked` do not prove that arbitrary-image boot or a RAM-only payload path is permitted.
- `veritymode=enforcing` does not prove that every partition was verified successfully.
- `1d84000.ufshc` identifies the reported boot-device alias; it does not prove safe payload access to UFS or a recoverable storage path.
- `shutdown,userrequested` is the reported boot reason property; it does not identify a bootloader selection or payload entry path.
- `slot suffix empty/not reported` is a property observation; it does not establish A/B slot semantics for a future payload.

#### Kernel command-line technical observations

The following values are `DEVICE-OBSERVED-AS-BOOT-ARGUMENT` because they were present in the kernel command line. They are not proof of the bootloader's effective DTB/DTBO composition or selection behavior.

- `androidboot.dtb_idx=2`
- `androidboot.dtbo_idx=1`
- `androidboot.hwname=joyeuse`
- `androidboot.hwversion=4.94.0`
- `androidboot.hwlevel=MP`
- `androidboot.console=ttyMSM0`
- `console=ttyMSM0,115200n8`
- `androidboot.secureboot=1`

The real transcript does not contain a `/proc/cmdline` acquisition. The values above remain earlier owner-provided D1 observations, not transcript-confirmed.

Limits:

- `dtb_idx=2` and `dtbo_idx=1` do not prove which DTB or DTBO table entry was actually selected, composed and passed to the kernel.
- `androidboot.secureboot=1` does not prove the effective AVB chain, secure-world state or arbitrary-image acceptance.
- `androidboot.console=ttyMSM0` and `console=ttyMSM0,115200n8` describe a console argument/alias; they do not prove physical UART pin access or payload-safe UART setup.
- `androidboot.hwname`, `androidboot.hwversion` and `androidboot.hwlevel` are boot arguments, not direct hardware measurements.
- `androidboot.secureboot=1` is a boot argument, not a direct security-register observation.

#### D1 unknowns and privacy

The real transcript is accessible, but its hash is mismatched and its artifact identity remains unverified. The exact command transcript was not supplied with the earlier D1 record; the real transcript now supplies a command record, but its identity is not hash-verified. Acquisition timestamp and host details are recorded from the transcript.

No ADB serial number, `androidboot.serialno`, IMEI, MAC address, credential or full `/proc/cmdline` is reproduced here. Only the technical boot arguments relevant to this evidence record are retained.

The real transcript does not contain saved binary DTB/DTBO artifacts and does not save `/proc/config.gz`. It reads live DT model/compatible properties and runs `cat /proc/config.gz | wc -c`, reporting 35986 bytes. The 35986-byte count is a size observation, not a saved configuration artifact.

The real transcript does not contain a `/proc/cmdline` acquisition. The boot arguments above remain earlier owner-provided observations.

The real transcript does not contain Android 12/SDK 31/fingerprint commands with successful output. Those values remain earlier owner-provided observations.

The following remain UNKNOWN for a custom payload: exact bootloader-selected DTB/DTBO composition; AVB chain state; entry exception/security level; MMU/cache/DAIF state; system-register access; GIC/timer access; safe RAM ownership; physical UART access; and a recoverable non-persistent boot path.

### D2 — Live Device Tree evidence

This subsection records the live DTB evidence acquired from `/sys/firmware/fdt` during D2. It is a new evidence addition to the canonical M1 inventory, not a new canonical inventory.

The operator reports `joyeuse-live.dtb` as 607215 bytes with SHA-256 `89f90ca9a7b834fc9e39323a73ffb92c624c43e26b4768ea448372091463aef4`. The hash equals the live DTB hash previously recorded in this M1 inventory. This task did not independently access or rehash the artifact. The operator-reported byte identity is therefore a match to the previously recorded M1 hash, not an independent host re-verification performed by this task.

The live tree is the Device Tree exposed to the running kernel. It does not independently prove the bootloader's complete DTB/DTBO selection, overlay application history or final firmware composition.

For D2, `DEVICE-OBSERVED-AS-DT` means a property decoded from the live `/sys/firmware/fdt` blob. `DEVICE-OBSERVED` means a direct kernel/runtime observation. `SOURCE-DOCUMENTED` maps to the existing M1 `SOURCE-VERIFIED` category. `INFERRED` means a conclusion derived from evidence but not directly demonstrated.

#### CPU

- `DEVICE-OBSERVED-AS-DT`: eight CPU nodes `cpu@0` through `cpu@700`.
- `DEVICE-OBSERVED-AS-DT`: compatible `arm,armv8`.
- `DEVICE-OBSERVED-AS-DT`: enable-method `psci`.
- `DEVICE-OBSERVED-AS-DT`: capacity-dmips-mhz `0x400` for CPU0–CPU5.
- `DEVICE-OBSERVED-AS-DT`: capacity-dmips-mhz `0x6cc` for CPU6–CPU7.
- These declarations do not prove physical cluster/cache topology, MPIDR mapping at payload entry or safe secondary-CPU startup.

#### GIC and PDC

- `DEVICE-OBSERVED-AS-DT`: compatible `arm,gic-v3`.
- `DEVICE-OBSERVED-AS-DT`: GICD base `0x17a00000`, size `0x10000`.
- `DEVICE-OBSERVED-AS-DT`: GICR base `0x17a60000`, size `0x100000`.
- `DEVICE-OBSERVED-AS-DT`: redistributor-stride `0x20000`.
- `DEVICE-OBSERVED-AS-DT`: maintenance interrupt DT specifier `<1 9 4>`.
- `DEVICE-OBSERVED-AS-DT`: PDC compatible `qcom,pdc-atoll`, base `0x0b220000`, size `0x400`.
- `<1 9 4>` is a DT interrupt specifier. It is not proof that a payload can receive the maintenance interrupt.
- The PDC is distinct from the GIC. Its live DT declaration does not prove GIC routing or interrupt activation.

#### Generic Timer

- `DEVICE-OBSERVED-AS-DT`: compatible `arm,armv8-timer`.
- `DEVICE-OBSERVED-AS-DT`: interrupt specifiers `<1 1 0xf08>`, `<1 2 0xf08>`, `<1 3 0xf08>`, `<1 0 0xf08>`.
- `DEVICE-OBSERVED-AS-DT`: clock-frequency `0x124f800` = 19,200,000 Hz.
- The DT clock-frequency property is not direct evidence of CNTFRQ_EL0.
- The four PPI specifiers are live-DT declarations. They do not prove exact timer-to-PPI mapping, routing or payload interrupt delivery.

#### Memory-mapped timer

- `DEVICE-OBSERVED-AS-DT`: compatible `arm,armv7-timer-mem`.
- `DEVICE-OBSERVED-AS-DT`: base `0x17c20000`, size `0x1000`.
- `DEVICE-OBSERVED-AS-DT`: seven frames declared.
- `DEVICE-OBSERVED-AS-DT`: frame 0 is not marked disabled.
- `DEVICE-OBSERVED-AS-DT`: frames 1–6 have status `disabled`.
- These declarations do not prove memory-mapped timer accessibility or payload use.

#### Memory and reserved-memory implications

- `DEVICE-OBSERVED-AS-DT`: the live memory node contains three address/size pairs. The existing M1 Evidence summary range table lists the sorted ranges and exact sizes.
- D2 confirms the sorted order:
  - `0x80000000–0xbcc00000`;
  - `0xc0000000–0x100000000`;
  - `0x100000000–0x200000000`.
- The first-to-second gap is 52 MiB. The ranges do not overlap.
- These ranges are DT declarations, not payload-usable RAM. Their sum is not an allocator map.
- `DEVICE-OBSERVED-AS-DT`: reserved-memory and mem-offline declarations exist separately. They must be considered before any RAM ownership or payload accessibility conclusion.
- The existing M1 Runtime reserved memory and CMA section remains the canonical detailed inventory. D2 adds no full reserved-memory duplication.
- Firmware, secure-world, hypervisor, DMA/CMA, display, QSEE and other subsystem ownership remain UNKNOWN for a custom payload.

#### Kernel log observations

- `DEVICE-OBSERVED`: previously captured kernel logs report GICv3 redistributor initialization for CPU1 through CPU7.
- `DEVICE-OBSERVED`: redistributor addresses in that sequence are spaced by `0x20000`.
- The sequence does not prove CPU0's redistributor address.
- `DEVICE-OBSERVED`: kernel log reports `arch_timer: CPU6: Trapping CNTVCT access` and `arch_timer: CPU7: Trapping CNTVCT access`.
- These messages are runtime observations, not proof of exact EL/security configuration or timer-register accessibility for a future payload.

#### D2 acquisition limitations

- DTC decompilation emitted `graph_port` and `graph_child_address` warnings for several funnel, TPDA, TMC and replicator graph nodes.
- Earlier sysfs property collection had Permission denied errors for some compatible properties.
- Some shell loops failed due to Android shell syntax errors.
- The raw live FDT was nevertheless acquired successfully; the operator reports binary size and SHA-256 verification.
- These warnings do not prove corruption and do not prove harmlessness. They require separate interpretation if those graph nodes become relevant.
- The live DTB hash match to M1 is operator-reported; this task did not independently rehash the artifact.

#### D2 remaining unknowns

- exact bootloader DTB/DTBO selection and overlay application history;
- exact firmware-matched merged DTB correspondence;
- GIC runtime accessibility, security state, routing and initialization;
- maintenance interrupt delivery to a payload;
- exact timer PPI mapping/routing;
- CNTFRQ_EL0 direct value;
- payload timer-register access;
- EL/security/trap configuration;
- payload RAM ownership and safe usable ranges;
- reserved-memory/mem-offline ownership;
- exact live DTB graph-node interpretation.

### D3 — CPU, memory and interrupt topology evidence

This subsection records D3 live sysfs/procfs/kernel observations. It is an evidence addition to the canonical M1 inventory, not a new canonical inventory.

For D3, `DEVICE-OBSERVED` means live sysfs/procfs/kernel output. `DEVICE-OBSERVED-AS-DT` means a property decoded from the captured live DTB. `SOURCE-DOCUMENTED` maps to the existing M1 `SOURCE-VERIFIED` category. `INFERRED` means a conclusion derived from observations but not directly demonstrated.

#### CPU topology

- `DEVICE-OBSERVED`: CPU0–CPU5 report physical_package_id `0`.
- `DEVICE-OBSERVED`: CPU0–CPU5 report core_id `0–5` respectively.
- `DEVICE-OBSERVED`: CPU0–CPU5 report individual thread_siblings_list entries.
- `DEVICE-OBSERVED`: CPU0–CPU5 report core_siblings_list `0-5`.
- `DEVICE-OBSERVED`: CPU6–CPU7 report physical_package_id `1`.
- `DEVICE-OBSERVED`: CPU6–CPU7 report core_id `0–1` respectively.
- `DEVICE-OBSERVED`: CPU6–CPU7 report individual thread_siblings_list entries.
- `DEVICE-OBSERVED`: CPU6–CPU7 report core_siblings_list `6-7`.
- `physical_package_id` is the kernel-reported topology classification. It is not independent proof of physical die boundaries, silicon packaging or a two-die implementation.
- These topology observations do not prove physical cluster/cache topology, MPIDR mapping at payload entry or safe secondary-CPU startup.

#### cpufreq runtime snapshots

- `DEVICE-OBSERVED`: CPU0–CPU5 use driver `osm-cpufreq`; governor `schedutil`; scaling range `576000–1804800 kHz`; cpuinfo range `300000–1804800 kHz`.
- `DEVICE-OBSERVED`: CPU6–CPU7 use driver `osm-cpufreq`; governor `schedutil`; scaling range `652800–2323200 kHz`; cpuinfo range `652800–2323200 kHz`.
- These are runtime snapshots. They are not fixed hardware operating points, sustained-frequency guarantees or proof of a future payload's cpufreq state.

#### IRQ affinity and interrupt correlation

- `DEVICE-OBSERVED`: `/proc/irq/default_smp_affinity = ff`.
- `DEVICE-OBSERVED`: `/proc/irq/4/smp_affinity = ff`.
- `DEVICE-OBSERVED`: `/proc/irq/6/smp_affinity = 01`.
- `DEVICE-OBSERVED`: `/proc/irq/8/smp_affinity = ff`.
- The previously captured `/proc/interrupts` correlation is:
  - Linux IRQ 4: PDC-GIC 19, arch_timer.
  - Linux IRQ 6: PDC-GIC 38, arch_mem_timer.
  - Linux IRQ 8: PDC-GIC 21, arm-pmu.
- Linux IRQ numbers are kernel-visible interrupt-domain numbers. They are not GIC INTIDs and not Device Tree interrupt specifiers.
- PDC-GIC values are kernel/PDC domain labels in the captured correlation. They are not direct GIC INTIDs.
- The affinity masks and interrupt counters do not prove actual interrupt delivery, GIC routing or payload routing.

#### Memory resource observations

- `DEVICE-OBSERVED`: `/sys/devices/system/memory` is absent on this running kernel.
- `DEVICE-OBSERVED`: `/proc/iomem` exposes kernel resource ranges, including System RAM.
- `/proc/iomem` resource ranges are kernel resource accounting. They are not proof of payload-usable RAM, exclusive ownership or reclaimability.
- The existing M1 Device Tree memory ranges remain canonical. The existing M1 Runtime reserved memory and CMA section remains canonical for reservations.
- D3 does not duplicate the complete reserved-memory inventory.
- Reserved-memory and mem-offline declarations must still be considered separately before any RAM ownership or payload accessibility conclusion.

#### CPU isolation and kernel configuration

- `DEVICE-OBSERVED`: `/sys/devices/system/cpu/isolated` returned empty.
- `DEVICE-OBSERVED`: `/sys/devices/system/cpu/nohz_full` is absent.
- `DEVICE-OBSERVED`: kernel configuration `CONFIG_NO_HZ_FULL` is not set.
- `DEVICE-OBSERVED`: kernel configuration `CONFIG_RCU_NOCB_CPU=y`.
- `DEVICE-OBSERVED`: kernel configuration `CONFIG_HOTPLUG_CPU=y`.
- RCU callback offload support does not prove that every CPU is configured for callback offload.
- Empty isolated and absent nohz_full do not prove a future payload's CPU affinity or SMP behavior.
- HOTPLUG_CPU support does not prove safe secondary-CPU release or custom-payload CPU_ON behavior.

#### D3 limitations

- `/sys/devices/system/memory` absence limits kernel memory-block enumeration.
- `/proc/iomem` resource ranges do not establish payload RAM ownership.
- MPIDR and direct architectural CPU identity remain separate from the kernel topology classification.
- Interrupt affinity masks and counters do not prove payload routing.
- cpufreq current values are runtime snapshots.
- D3 does not establish GIC register permission, timer-register access or a verified boot/handoff contract.

### D4 — Clock and timer baseline evidence

This subsection records the current D4 runtime baseline. It is a concise evidence addition to the canonical M1 inventory; the detailed architectural and implementation research remains in `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`.

For D4, `DEVICE-OBSERVED` means live Linux sysfs/procfs/kernel output. `DEVICE-OBSERVED-AS-DT` means a property decoded from the live DTB. `SOURCE-DOCUMENTED` maps to the existing M1 `SOURCE-VERIFIED` category. `INFERRED` means a conclusion derived from evidence but not directly demonstrated.

#### Architectural system counter and clocksource

- `DEVICE-OBSERVED`: current_clocksource is `arch_sys_counter`.
- `DEVICE-OBSERVED`: available_clocksource lists only `arch_sys_counter`.
- The running Linux kernel selects and exposes the ARM architectural system counter as its clocksource.
- This does not constitute a direct read of CNTFRQ_EL0, CNTPCT_EL0 or CNTVCT_EL0.
- It does not prove payload access to those registers.

#### Generic Timer clockevents

- `DEVICE-OBSERVED`: clockevent0 through clockevent7 are `arch_sys_timer`.
- `DEVICE-OBSERVED`: broadcast current_device is `arch_mem_timer`.
- These are Linux clockevent devices, not proof of payload timer access or interrupt delivery.

#### `/proc/timer_list`

- `DEVICE-OBSERVED`: per-CPU clock event device `arch_sys_timer`.
- `DEVICE-OBSERVED`: per-CPU set_next_event `arch_timer_set_next_event_virt`.
- `DEVICE-OBSERVED`: per-CPU shutdown `arch_timer_shutdown_virt`.
- `DEVICE-OBSERVED`: per-CPU event_handler `hrtimer_interrupt`.
- `DEVICE-OBSERVED`: broadcast clock event device `arch_mem_timer`.
- `DEVICE-OBSERVED`: broadcast set_next_event `arch_timer_set_next_event_virt_mem`.
- `DEVICE-OBSERVED`: broadcast shutdown `arch_timer_shutdown_virt_mem`.
- `DEVICE-OBSERVED`: broadcast event_handler `tick_handle_oneshot_broadcast`.
- `DEVICE-OBSERVED`: timer framework fields mult `82463372`, shift `32`, min_delta_ns `1000`, max_delta_ns `111848106728`.
- These are Linux timer-framework values. They are not direct CNTFRQ_EL0 measurements and do not prove hardware precision or accuracy.
- The apparent relationship between the live-DT 19.2 MHz frequency property and Linux mult/shift remains unresolved.
- The detailed D4.1 architecture/Linux source reconciliation is in `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`, dedicated D4.1 section.
- The detailed D4.2 timer register, interrupt-specifier and Linux-source reconciliation is in `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`, dedicated D4.2 section.

#### Interrupt accounting

- `DEVICE-OBSERVED`: Linux IRQ 4: PDC-GIC 19, Level, arch_timer; non-zero counts on CPU0–CPU7.
- `DEVICE-OBSERVED`: Linux IRQ 6: PDC-GIC 38, Level, arch_mem_timer; non-zero counts on CPU0–CPU7.
- `DEVICE-OBSERVED`: Linux IRQ 8: PDC-GIC 21, Level, arm-pmu.
- Linux IRQ numbers, PDC-GIC labels, GIC INTIDs and DT interrupt specifiers are distinct namespaces.
- Linux IRQ 4 is not GIC INTID 4; Linux IRQ 6 is not GIC INTID 6; PDC-GIC 19/38 are not DT timer specifiers.
- The captured interrupt accounting does not prove actual interrupt delivery or payload routing.

#### Live-DT timer declarations

- `DEVICE-OBSERVED-AS-DT`: Generic Timer clock-frequency `0x124f800` = 19,200,000 Hz.
- `DEVICE-OBSERVED-AS-DT`: Generic Timer interrupt specifiers `<1 1 0xf08>`, `<1 2 0xf08>`, `<1 3 0xf08>`, `<1 0 0xf08>`.
- `DEVICE-OBSERVED-AS-DT`: memory-mapped timer `0x17c20000`, size `0x1000`, compatible `arm,armv7-timer-mem`, frequency property 19.2 MHz.
- `DEVICE-OBSERVED-AS-DT`: seven frames; frame 0 not disabled; frames 1–6 status disabled.
- The DT frequency property is not direct evidence of CNTFRQ_EL0.
- Raw DT tuples are retained; the second cell is not equated with an INTID without binding semantics.
- A declared memory-mapped frame is not proven active or accessible.

#### CNTVCT trapping

- `DEVICE-OBSERVED`: kernel dmesg repeatedly reports `arch_timer: CPU6: Trapping CNTVCT access`.
- `DEVICE-OBSERVED`: kernel dmesg repeatedly reports `arch_timer: CPU7: Trapping CNTVCT access`.
- This does not generalize to CPU0–CPU5.
- Exact trap owner, exception level and register controls remain UNKNOWN.

#### Unavailable kernel interface

- `DEVICE-OBSERVED`: `/proc/timer_stats` is not exposed.
- This is an unavailable kernel interface, not proof of hardware malfunction.

#### D4 unresolved questions

- actual CNTFRQ_EL0 value;
- direct CNTPCT_EL0/CNTVCT_EL0 access;
- intended-payload EL and timer access permissions;
- CNTKCTL_EL1/CNTHCTL_EL2/CNTVOFF_EL2/SCR_EL3/HCR_EL2 state;
- secure/non-secure timer ownership and firmware traps;
- exact Joyeuse DT timer specifier to runtime IRQ/domain mapping;
- exact GIC INTIDs and payload interrupt routing;
- memory-mapped timer frame ownership and broadcast relationship;
- system counter frequency source, continuity and suspend/resume behavior;
- explanation of DT 19.2 MHz versus Linux timer conversion parameters.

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
| Boot state | Direct properties: verifiedbootstate `orange`, vbmeta device state `unlocked`, `veritymode=enforcing`; earlier owner-provided `flash.locked=0`; boot argument `androidboot.secureboot=1`. | `DEVICE-OBSERVED` for direct properties; `DEVICE-OBSERVED-AS-BOOT-ARGUMENT` for secureboot. The real transcript confirms orange/unlocked/enforcing but `flash.locked` output was empty and `/proc/cmdline` was not acquired. Do not infer arbitrary-image boot permission or AVB-chain state. |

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
