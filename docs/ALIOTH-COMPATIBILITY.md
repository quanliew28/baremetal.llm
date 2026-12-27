# `alioth` to `joyeuse` compatibility assessment

> This comparison records M2 assumptions. See [Joyeuse M3 progress](PORTING.md) before planning new work.

**Status:** M1 research assessment; source-level, not a port design approval
**Project snapshot:** `baremetal.llm` commit `658faf7057f20fbd82d7a8eeaf0be502d547dc3e`
**Joyeuse source basis:** mainline Linux joyeuse DTS at commit [`a79543c10b2022bbe6bc557a4c2f945f3b959e9e`](https://github.com/torvalds/linux/commit/a79543c10b2022bbe6bc557a4c2f945f3b959e9e). See [`HARDWARE-JOYEUSE.md`](HARDWARE-JOYEUSE.md) for node-level links and limitations.

## Summary

`alioth` is POCO F3 / SM8250 (`qcom,kona`); `joyeuse` is Redmi Note 9 Pro / SM7125 (`qcom,sm7125`). Both use arm64 and Qualcomm firmware, but the SoC DTS lineage, device-tree contents, platform IDs, clocks, peripheral blocks and firmware handoff are not interchangeable. The shared inference engine and platform-neutral Rust crates are the strongest reuse candidates. `platform/alioth` and `drivers/sm8250` are board/SoC implementations, not a joyeuse base. Current evidence does not justify copying any joyeuse-specific address, interrupt, boot format, panel, touch or UART setting into a port.

Keep the identities and evidence scopes separate: `joyeuse` is the board identity, SM7125 is the SoC family (also called `atoll` in some platform contexts), while `alioth` is a different board using SM8250 / `qcom,kona`. A shared SoC-family declaration is not proof of a joyeuse-specific board component or runtime behavior. The canonical joyeuse M1 inventory is [`docs/M1-DEVICE-INVENTORY.md`](M1-DEVICE-INVENTORY.md); its source-level DTS claims must not be read as device observations.

Any joyeuse integration must preserve the existing upstream `platform/alioth` path and its behavior. Joyeuse support must not alter or degrade alioth; this document makes no claim that joyeuse currently works at runtime.

## Reuse / modify / rewrite

| Upstream component | Disposition | Reason and evidence |
|---|---|---|
| `crates/inference-core`, `model-format`, `tokenizer`, `compute`, `exec-graph`, `platform-api`, telemetry, benchmark, TUI | **Reuse** | These are `no_std`/platform abstractions per `docs/ARCHITECTURE.md`; no board MMIO should be added. Their interface and code-level compatibility still need normal build/target checks later. |
| `backends/scalar` | **Reuse** | Portable correctness/reference backend. |
| `backends/aarch64` | **Reuse after feature audit** | It is architecture-level optimized code with runtime feature detection, not a phone driver. Verify feature detection and numerical parity on joyeuse; do not assume optional dot-product/FP16 from product name. |
| Generic FDT parsing / platform traits / alloc and model abstractions | **Reuse after assumption audit** | Interfaces can be reused if joyeuse DT data and memory contract satisfy their assumptions. No physical values transfer from alioth. |
| `platform/qemu-virt` | **Reuse for host/emulation development only** | Its emulated hardware does not prove joyeuse compatibility. |
| `drivers/framebuffer` and shared framebuffer interface | **Reuse at abstraction level; board binding must change** | Joyeuse mainline common DTS declares simplefb metadata (1080×2400, 4320-byte stride, `a8r8g8b8`) and the value `0x9c000000`; these are source declarations only. The runtime framebuffer address, handoff availability, format interpretation and lifetime remain UNKNOWN. Do not hardcode the address. Alioth evidence is separate. |
| `drivers/input` common event/ring/transform abstractions | **Reuse at abstraction level; controller implementation must change or wait** | Joyeuse touch controller and bus/IRQ/reset details are UNKNOWN. Alioth-specific FT3658U SPI implementation cannot be assumed. |
| `platform/alioth/src/boot.rs`, `board.rs`, `mmu.rs`, `stage1.rs`, `screen.rs`, `uart.rs`, `platform.rs`, `facts.rs` | **Rewrite as joyeuse platform glue, selectively reuse reviewed algorithms** | Contains alioth identity checks, assumptions, constants, framebuffer/reservation policy, SoC paths and boot behavior. Keep the alioth implementation unchanged. Generic routines may be extracted only after checking their inputs/contracts. |
| `platform/alioth/src/{cpufreq,memclk,watchdog,failsafe,ramoops}.rs` | **Rewrite or leave unsupported** | Register windows, firmware services, restart behavior, thermal policy and clock/power domains are SM8250/alioth-specific. Joyeuse evidence is incomplete. |
| `drivers/sm8250` (EPSS, GCC, GENI SPI, RPMh, TLMM, TSENS, UFS) | **Must not reuse unchanged; rewrite/adapt only after source match** | Crate is explicitly SM8250/Kona. Joyeuse mainline DTS uses SM7125 -> SC7180-compatible descriptions; even same bus/protocol does not imply register map or programming sequence compatibility. |
| Alioth UFS driver / probe / DSU loader | **Rewrite or defer** | Different platform description, host controller integration, SMMU and boot firmware state. Keep read-only scope; do not transplant controller base or handoff state. |
| `platform/alioth/src/usb/dwc3.rs` | **Audit and likely rewrite platform binding** | Generic DWC3 protocol pieces might carry over. Joyeuse DT says peripheral/high-speed mode and different SoC nodes/PHY. Clocks, resets, PHY init, role and MMIO mapping need joyeuse-specific evidence. |
| Alioth GPU / Adreno bring-up | **Defer; not reusable as-is** | Adreno 618 is mentioned only by secondary sources or commercial product descriptions for joyeuse; it is not an identification observed on this handset, proof that a GPU is available to bare-metal software, or evidence of compatibility with alioth's SM8250/Adreno 650 graphics path. GPU is unnecessary for initial CPU-only inference. Exact firmware/security path is unknown. |
| Kernel boot image packaging / `tools/alioth-bootimg*` | **Rewrite only after exact joyeuse boot evidence** | Boot image version, page size, load placement and RAM-only boot support for joyeuse are UNKNOWN. Alioth `fastboot boot` evidence does not transfer. |
| Alioth-specific smoke/QEMU tests | **Keep as regression coverage; add joyeuse tests later** | QEMU is not a joyeuse device. Preserve upstream alioth support and regression baseline. |

## Hardware incompatibilities and known differences

| Area | `alioth` upstream basis | `joyeuse` evidence / consequence |
|---|---|---|
| SoC/platform | SM8250 / `qcom,kona`; alioth docs cite SM8250-specific GIC, clocks and peripherals. | Board DTS declares `qcom,sm7125`; SM7125 DTS includes SC7180 common source. This is a different SoC description and invalidates direct use of SM8250 constants absent proof. |
| CPU topology | Alioth implementation/documentation uses its observed 8-core clustered MPIDRs, specific mappings and optional PSCI worker path. | Joyeuse source lists 8 PSCI CPUs under one `cpu-map` cluster. Physical cluster topology/MIDRs/frequencies remain UNKNOWN; don't reuse alioth CPU-ID mapping. |
| RAM and reserved memory | Alioth has device-observed banks and detailed reservations in its evidence docs. | Joyeuse mainline memory node is size-zero placeholder; distinct common DTS reserved ranges exist. No usable allocator map can be borrowed. |
| GIC/timer | Alioth uses source/device-observed GICv3 and 19.2 MHz timer assumptions. | Joyeuse common DTS declares GICv3 and architected/system timers, but runtime frequency, redistributor map, IRQs and EL/timer trapping are UNKNOWN. Never carry the alioth timer constant or IRQ assumptions. |
| Boot/handoff | Alioth has external-device-verified RAM-only boot/image geometry and framebuffer observations. | Joyeuse boot image and non-persistent boot path UNKNOWN. No joyeuse custom payload test or bootloader evidence. |
| Display | Alioth docs identify one device's POCO F3 panel and continuous-splash details. | Joyeuse DTS exposes a simple framebuffer shape but no panel node; display clock is disabled in this mainline file. Active panel and scanout handoff unknown. |
| Touch | Alioth's optional FT3658U SPI touch path uses SM8250 GENI/GCC/TLMM setup. | Joyeuse controller/bus/sequence UNKNOWN. Cannot use FT3658U path based on family relation. |
| Storage | Alioth UFS code binds a specific SM8250 UFSHCI and ABL-left-running state. | Joyeuse common DTS has a SC7180-compatible UFS 2.0 node and SMMU declaration, but actual firmware state, physical device, and DMA constraints unknown. |
| USB | Alioth DWC3 code binds its own wrapper/PHY and device behavior. | Joyeuse board DTS enables high-speed DWC3 peripheral mode with SC7180 HS/QMP PHY nodes. Protocol reuse is possible only behind a new validated SoC/PHY binding. |
| UART | Alioth project treats UART as inaccessible and relies on screen/other channels. | Joyeuse SoC DTS includes GENI UART nodes; board pin exposure and debug route unknown. This is not an established console. |
| Inference acceleration | Alioth contains Adreno/SM8250 bring-up and optional GPU work. | Joyeuse accelerator generation/firmware route differs and remains unverified. CPU-only is the next reasonable target; NEON feature bits still require target evidence. |

## Technical blockers / missing information

1. **No exact phone inventory:** no read-only build fingerprint, board platform property, RAM size, kernel build, CPU feature registers or live DT dump.
2. **No firmware-matched source baseline:** the pinned mainline DTS is useful but not shown to match installed Android firmware. Exact kernel repository revision and relevant DTB/DTBO selection remain unknown.
3. **No memory/handoff contract:** DRAM banks, final reservations, image load range, entry EL, x0/DTB semantics, MMU/cache state and bootloader-owned buffers are unknown.
4. **No confirmed no-write boot path:** RAM-only boot support and return-to-Android recovery for this exact device are unknown. This blocks M3/M4 planning.
5. **No validated low-level hardware contract:** GIC/timer runtime behavior, clocks/resets/regulators, interrupt routing, UART, touch and panel initialization are unknown.
6. **No target feature/thermal evidence:** runtime NEON/FP16/dot-product feature exposure, sustained CPU behavior and thermal limits are not measured.
7. **Source licensing:** the cited Linux DTS files are GPL-2.0 and are suitable as research references under the project rules; do not copy source into Apache-2.0 code without provenance and license review.

## Next implementation milestone recommendation

The **M2 design and host-only skeleton are complete**; the crate is not connected to the kernel and no hardware services are implemented. The next step is to finish the remaining M1 evidence collection: obtain a read-only handset inventory and exact firmware-matched joyeuse DTB/kernel revision. Reconcile its memory, reserved-memory, CPU, GIC/timer, `chosen`, panel/touch, UFS and USB nodes against the pinned mainline source. Establish bootloader metadata and a documented non-persistent method before M3 image work. No phone was accessed or modified during this work.
