# D5 — Peripheral & I/O Inventory (Joyeuse Live Device Evidence)

**Target:** Xiaomi Redmi Note 9 Pro (`joyeuse`), Qualcomm SM7125 / Snapdragon 720G (`atoll`)
**Status:** `PARTIAL — UNPRIVILEGED & PRIVILEGED READ-ONLY EVIDENCE INTEGRATED; D5-SPECIFIC DISCREPANCIES AND LIMITATIONS REMAIN`
**Android:** 12 (`V14.0.5.0.SJZEUXM`)
**Kernel:** `4.14.190-perf-ge5736035ab68` (`aarch64`)
**Build fingerprint prefix:** `Redmi/joyeuse_eea/joyeuse`
**SELinux:** `Enforcing` (unchanged in both acquisitions)

> **Privacy note:** USB/ADB serial numbers and other unique device identifiers are intentionally redacted and omitted from this document.

> **Acquisition separation:** This document strictly separates two read-only acquisition sets:
> 1. **Unprivileged ADB shell** (`uid=2000(shell)`, `context=u:r:shell:s0`, host local time `2027-01-01T16:19:01+01:00`).
> 2. **Privileged read-only shell** (`uid=0(root)`, `context=u:r:magisk:s0`, host UTC `2027-01-01T15:31:09Z`), supplied by the user from the existing Magisk root shell. Neither acquisition disabled SELinux or altered device configuration.

> **Scope and completion gate:** This update does **not** mark D5 complete. D1 acquisition and identity/environment observations are documented, subject to the recorded limitation that the original transcript digest cannot be independently verified against the original bytes. This provenance limitation does not automatically block D5. D5 remains PARTIAL because of its own unresolved peripheral and I/O evidence discrepancies and limitations.

---

## A. STATIC SOURCE EVIDENCE

Canonical static source and firmware inventory remain in:
- [`docs/M1-DEVICE-INVENTORY.md`](M1-DEVICE-INVENTORY.md) (frozen M1 inventory: SoC, UART/debug, display/framebuffer, touch, GIC, timers, storage, memory, reserved-memory).
- [`docs/M4.1-GIC-RESEARCH.md`](M4.1-GIC-RESEARCH.md) (host-side GICv3 architecture/interface model).
- [`docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md`](M4.2-ARM-GENERIC-TIMER-RESEARCH.md) (Generic Timer, memory-mapped timer, GCC/RPMh, and D4.5–D4.6 analysis).

This document integrates live runtime observations without duplicating M1 tables or source declarations.

---

## B. DEVICE-OBSERVED RUNTIME EVIDENCE — PART 1: UNPRIVILEGED ADB SHELL

**Context:** `uid=2000(shell)`, `gid=2000(shell)`, `context=u:r:shell:s0`, SELinux `Enforcing`, timestamp `2027-01-01T16:19:01+01:00`.
**Safety boundary:** no `su`/Magisk escalation, no SELinux change, no sysfs/procfs writes, no `/dev/mem` or MMIO access, no module load/unload, no reboot, no `fastboot`, no storage write test, and no DT/DTBO modification.

### B.1 Connection and identification

| Command | Exit | Result |
|---|---:|---|
| `adb devices -l` | 0 | Device connected and authorized (`product:joyeuse_eea`, `model:Redmi_Note_9_Pro`, `device:joyeuse`; serial redacted) |
| `adb shell getprop ro.product.device` | 0 | `joyeuse` |
| `adb shell getprop ro.product.model` | 0 | `Redmi Note 9 Pro` |
| `adb shell getprop ro.board.platform` | 0 | `atoll` |
| `adb shell getprop ro.build.fingerprint` | 0 | `Redmi/joyeuse_eea/joyeuse:12/SKQ1.211019.001/V14.0.5.0.SJZEUXM:user/release-keys` |
| `adb shell uname -a` | 0 | `Linux localhost 4.14.190-perf-ge5736035ab68 #1 SMP PREEMPT Tue Jun 13 10:16:06 CST 2023 aarch64` |
| `adb shell id` | 0 | `uid=2000(shell) gid=2000(shell) ... context=u:r:shell:s0` |
| `adb shell getenforce` | 0 | `Enforcing` |

### B.2 Sysfs, DT, procfs, and driver observations (unprivileged)

- **Platform and USB sysfs:** `/sys/bus/usb/devices/` was empty (no USB host devices enumerated); `/sys/devices/platform/` and `/sys/bus/platform/devices/` were listable (`uevent` unreadable). Note: some platform/USB entries are not exposed in this unprivileged context.
- **`/sys/class/drm/`:** exposed `card0`, `card0-DSI-1`, `card0-Virtual-1`, `renderD128`, `sde-crtc-0`, and `sde-crtc-1` (all linked under `ae00000.qcom,mdss_mdp/drm/`; `version` unreadable).
- **`/sys/class/graphics/`:** empty.
- **`/sys/class/tty/`:** virtual TTY entries (`console`, `ptmx`, `tty`, `tty0`–`tty39+`).
- **`/sys/class/block/`:** virtual `dm-0..dm-25`, `loop0..loop18+` (listing truncated at 40 entries).
- **`/sys/class/gpio/`:** exposed `gpiochip0` (`3400000.pinctrl`), `gpiochip1247` (`lpi_pinctrl@627C0000`), `gpiochip1262` (`pm6150l@4:pinctrl@c000`), and `gpiochip1274` (`pm6150@0:pinctrl@c000`); `export`/`unexport` unreadable.
- **`/sys/class/regulator/`:** RPMh LDO/SMPA/BOB/MXLVL, `88e7000.refgen-regulator`, `qcom,gdsc`, and `gpio-regulator` entries.
- **`/sys/class/power_supply/`:** `batt_verify`, `battery`, `bms`, `charge_pump_master`, `dc`, `main`, `pc_port`, `usb`.
- **`/sys/class/leds/`:** listing denied (`Permission denied`).
- **`/sys/class/pinctrl/` and `/sys/kernel/debug/`:** `MISSING` (not exposed/mounted in this context).
- **Device Tree (`/proc/device-tree/`, `/sys/firmware/devicetree/base/`):** directory and node names were listable (514 entries under `soc/`), but property reads and `stat` returned `Permission denied` (`-?????????`).
- **`/proc/interrupts`:** readable (shows `PDC-GIC` and `pmic_arb` kernel interrupt-domain identifiers, **not** architectural GIC INTIDs or raw DT specifiers).
- **`/proc/devices`, `/proc/iomem`, `/proc/cmdline`, `dmesg`:** denied (`Permission denied` / `klogctl: Permission denied`).
- **Platform driver symlinks observed:** `atoll-gcc`, `atoll-pinctrl`, `i2c_geni`, `spi_geni`, `msm_geni_serial` (`88c000.qcom,qup_uart`), `msm-dwc3` (`a600000.ssusb`), `ufshcd-qcom`, `sdhci_msm`, `msm_drm`, `drm_dsi_ctrl`, `dsi_phy`, `msm-dsi-display`, `spmi_pmic_arb`, `dev_avtimer`, and `ramoops`. No `driver` symlink was observed on `a88000.qcom,qup_uart`, `7c4000.sdhci`, or `17c20000.timer`.
- **`/sys/bus/platform/drivers/`** (298 entries), **`/sys/module/`** (192 entries), and **`/proc/modules`** were readable (kernel module addresses zeroed).

Inaccessible paths do **not** prove that the corresponding kernel facility is disabled or absent.

---

## C. DEVICE-OBSERVED RUNTIME EVIDENCE — PART 2: PRIVILEGED READ-ONLY SHELL

**Context:** `uid=0(root)`, `context=u:r:magisk:s0`, SELinux `Enforcing`, host UTC `2027-01-01T15:31:09Z`.
**Provenance:** operator-supplied read-only observations from `/sys/firmware/devicetree/base` and `/sys/bus/platform/devices`. No SELinux change, no device configuration change, and no MMIO register reads were performed.

### C.1 Device Tree bus and root defaults

- **Root:** `#address-cells = 2`, `#size-cells = 2`, `interrupt-parent = 1`
- **`/soc`:** `#address-cells = 1`, `#size-cells = 1`

### C.2 Peripheral Device Tree nodes

#### GENI UART at `0xA88000` — `/soc/qcom,qup_uart@a88000`
- `compatible`: `qcom,msm-geni-console`
- `status`: `ok`
- `reg`: address `0x00A88000`, size `0x4000` (`reg-names`: `se_phys`)
- `interrupts` (raw cells): `0, 0x163, 4`
- `clock-names`: `se-clk`, `m-ahb`, `s-ahb`
- `clocks`: GCC phandle `0x1d`, IDs `0x50`, `0x5a`, `0x5b`
- `pinctrl-names`: `default`, `sleep`

#### GENI UART at `0x88C000` — `/soc/qcom,qup_uart@88c000`
- `compatible`: `qcom,msm-geni-serial-hs`
- `status`: `ok`
- `reg`: address `0x0088C000`, size `0x4000` (`reg-names`: `se_phys`)
- `interrupts-extended`:
  - GIC phandle `0x19`: cells `0, 0x25c, 4`
  - pinctrl phandle `0xe5`: cells `0x29, 4`
- `clock-names`: `se-clk`, `m-ahb`, `s-ahb`
- `clocks`: GCC phandle `0x1d`, IDs `0x44`, `0x58`, `0x59`
- `pinctrl-names`: `default`, `active`, `sleep`

#### USB controller — `/soc/ssusb@a600000`
- `compatible`: `qcom,dwc-usb3-msm`
- `status`: absent
- `reg`: `0x0A600000`, size `0x100000` (`reg-names`: `core_base`)
  *(Transcription note: the privileged report printed `0x00A600000`, which is numerically equivalent to `0x0A600000` with an extra leading zero; normalized here to `0x0A600000`.)*
- `interrupts`: four raw triples — `0, 0x1e9, 0`; `0, 0x82, 0`; `0, 0x1e6, 0`; `0, 0x1e8, 0`
- `interrupt-names`: `dp_hs_phy_irq`, `pwr_event_irq`, `ss_phy_irq`, `dm_hs_phy_irq`
- `clock-names`: `core_clk`, `iface_clk`, `bus_aggr_clk`, `utmi_clk`, `sleep_clk`, `xo`
- `clocks`: GCC phandle `0x1d`, IDs `0x75`, `0x14`, `0x0b`, `0x77`, `0x7a`, `0x7b`
- `reset-names`: `core_reset`
- `resets`: GCC phandle `0x1d`, ID `3`

#### UFS controller — `/soc/ufshc@1d84000`
- `compatible`: `qcom,ufshc`
- `status`: `ok`
- `reg`: `0x01D84000` size `0x3000`, `0x01D90000` size `0x8000` (`reg-names`: `ufs_mem`, `ufs_ice`)
- `interrupts` (raw cells): `0, 0x109, 0`
- `clock-names`: `core_clk`, `bus_aggr_clk`, `iface_clk`, `core_clk_unipro`, `core_clk_ice`, `ref_clk`, `tx_lane0_sync_clk`, `rx_lane0_sync_clk`
- `clocks`: GCC `0x1d` (`0x67`, `0x09`, `0x66`, `0x72`, `0x6a`), RPMh `0x20` (`0`), GCC `0x1d` (`0x71`, `0x70`)
- `reset-names`: `core_reset`
- `resets`: GCC phandle `0x1d`, ID `2`
- `pinctrl-names`: `dev-reset-assert`, `dev-reset-deassert`

#### SDHCI at `0x8804000` — `/soc/sdhci@8804000`
- `compatible`: `qcom,sdhci-msm-v5`
- `status`: `ok`
- `reg`: `0x08804000`, size `0x1000` (`reg-names`: `hc_mem`)
- `interrupts`: `0, 0xcc, 0` and `0, 0xde, 0` (`interrupt-names`: `hc_irq`, `pwr_irq`)
- `clock-names`: `iface_clk`, `core_clk`
- `clocks`: GCC `0x1d`, IDs `0x61`, `0x62`
- `pinctrl-names`: `active`, `sleep`

#### SDHCI at `0x7C4000` — `/soc/sdhci@7c4000`
- `compatible`: `qcom,sdhci-msm-v5`
- `status`: `ok`
- `reg`: `0x007C4000` size `0x1000`, `0x007C5000` size `0x1000`, `0x007C8000` size `0x8000` (`reg-names`: `hc_mem`, `cmdq_mem`, `cmdq_ice`)
- `interrupts`: `0, 0x281, 0` and `0, 0x284, 0` (`interrupt-names`: `hc_irq`, `pwr_irq`)
- `clock-names`: `iface_clk`, `core_clk`, `ice_core_clk`
- `clocks`: GCC `0x1d`, IDs `0x5c`, `0x5d`, `0x5f`
- `pinctrl-names`: `active`, `sleep`

#### ARM memory timer — `/soc/timer@17c20000`
- `compatible`: `arm,armv7-timer-mem`
- `reg`: `0x17C20000`, size `0x1000`
- No `status`, `interrupt`, or `clock` property was observed in the collected output.

#### Qualcomm AV timer — `/soc/qcom,avtimer@62DF0000`
- `compatible`: `qcom,avtimer`
- `reg`: `0x62DF000C` size `4`, `0x62DF0010` size `4` (`reg-names`: `avtimer_lsb_addr`, `avtimer_msb_addr`)

#### GCC — `/soc/qcom,gcc@100000`
- `compatible`: `qcom,atoll-gcc`, `syscon`
- `reg`: `0x00100000`, size `0x1f0000` (`reg-names`: `cc_base`)

#### Pinctrl — `/soc/pinctrl@3400000`
- `compatible`: `qcom,atoll-pinctrl`
- `reg`: `0x03400000` size `0x989000`, `0x17C000F0` size `0x60` (`reg-names`: `pinctrl`, `spi_cfg`)
- `interrupts` (raw): `0, 0xd0, 0`

#### Display MDP — `/soc/qcom,mdss_mdp@ae00000`
- `compatible`: `qcom,sde-kms`
- `reg`: `0x0AE00000` size `0x84208`, `0x0AEB0000` size `0x2008`, `0x0AEAC000` size `0x214`, `0x0AE8F000` size `0x2c` (`reg-names`: `mdp_phys`, `vbif_phys`, `regdma_phys`, `sid_phys`)
- `interrupts` (raw): `0, 0x53, 4`
- `clock-names`: `gcc_iface`, `gcc_bus`, `iface_clk`, `core_clk`, `vsync_clk`, `lut_clk`, `rot_clk`
- `clocks`: GCC phandle `0x1d` (`0x1b`, `0x1e`), DISPCC phandle `0x5c` (`1`, `0x13`, `0x1d`, `0x15`, `0x19`)

#### DSI controller — `/soc/qcom,mdss_dsi_ctrl0@ae94000`
- `compatible`: `qcom,dsi-ctrl-hw-v2.4`
- `reg`: `0x0AE94000` size `0x400`, `0x0AF08000` size `4` (`reg-names`: `dsi_ctrl`, `disp_cc_base`)
- `interrupts` (raw cells): `4, 0`
- `clock-names`: `byte_clk`, `byte_clk_rcg`, `byte_intf_clk`, `pixel_clk`, `pixel_clk_rcg`, `esc_clk`
- `clocks`: DISPCC phandle `0x5c`, IDs `3`, `4`, `6`, `0x17`, `0x18`, `0x11`

#### SPMI — `/soc/qcom,spmi@c440000`
- `compatible`: `qcom,spmi-pmic-arb`
- `reg`: `0x0C440000` size `0x1100`, `0x0C600000` size `0x02000000`, `0x0E600000` size `0x1000`, `0x0E700000` size `0x0A00`, `0x0C40A000` size `0x02600000` (`reg-names`: `core`, `chnls`, `obsrvr`, `intr`, `cnfg`)
- `interrupts` (raw): `0, 0x1e1, 0`

### C.3 Interrupt and clock provider nodes

- **PDC** `/soc/interrupt-controller@b220000`: compatible `qcom,pdc-atoll`, phandle `1`, `#interrupt-cells = 3`, `interrupt-parent = 0x19`, `reg = 0x0B220000`, size `0x400`.
- **GIC** `/soc/interrupt-controller@17a00000`: compatible `arm,gic-v3`, phandle `0x19`, `#interrupt-cells = 3`, `reg = 0x17A00000` size `0x10000`; second region reported verbatim as `0x17A60000`, size `0x1000`.
  *(**UNRESOLVED DISCREPANCY:** D5 live DT observation reports `0x1000`, whereas previous M1/D2/M4.1 documentation records `0x100000` [1 MiB]. Neither value is selected here pending verification against the original DTB evidence, and neither value authorizes MMIO.)*
- **Interrupt specifier interpretation rule:** A provider's `#interrupt-cells` describes interrupt specifiers **supplied by** that provider to its consumers; it does **not** automatically describe the provider node's own `interrupts` property. Interrupt-parent inheritance must be resolved explicitly for **pinctrl** (`0, 0xd0, 0`), **MDP** (`0, 0x53, 4`), and **SPMI** (`0, 0x1e1, 0`) before decoding their own interrupt properties.
- **DSI interrupt discrepancy (`UNRESOLVED`):**
  - DSI interrupt parent: MDP phandle `0x2bb`
  - MDP `#interrupt-cells = 1`
  - DSI raw `interrupts` property: two cells `4, 0`
  - This cell-count mismatch is preserved verbatim and **not** normalized or decoded pending raw-DT verification.
- **Pinctrl** provider: compatible `qcom,atoll-pinctrl`, phandle `0xe5`, `#interrupt-cells = 2`, `#gpio-cells = 2`, `interrupt-controller` present.
- **GCC** provider: compatible `qcom,atoll-gcc`, phandle `0x1d`, `#clock-cells = 1`, `#reset-cells = 1`.
- **RPMh** provider: compatible `qcom,rpmh-clk-atoll`, phandle `0x20`, `#clock-cells = 1`.
- **DISPCC** provider: compatible `qcom,atoll-dispcc`, phandle `0x5c`, `#clock-cells = 1`, `#reset-cells = 1`.
- **Additional providers observed in DT** (not claimed runtime active merely by DT presence):
  - `CAMCC`: phandle `0x5a`, compatible `qcom,atoll-camcc`
  - `GPUCC`: phandle `0x59`, compatible `qcom,atoll-gpucc`
  - `VIDEOCC`: phandle `0x5b`, compatible `qcom,atoll-videocc`
  - `CPUCC`: phandle `0xb3`, compatible `qcom,clk-cpu-osm-atoll`

### C.4 Runtime platform driver correlation (`/sys/bus/platform/devices`)

Platform devices showed OF node symlinks pointing to their expected DT nodes and modalias strings consistent with their compatibles.

**Driver associated:**
- `a600000.dwc3` → `dwc3` (privileged read-only run; OF node `.../ssusb@a600000/dwc3@a600000`)
- `a600000.ssusb` → `msm-dwc3` (earlier unprivileged ADB shell run)
  *(USB hierarchy note: `a600000.ssusb` and `a600000.dwc3` may represent parent and child devices in the USB platform hierarchy rather than the same platform device. Both observations and their distinct acquisition contexts are preserved; do not claim both driver links refer to the same platform device.)*
- `1d84000.ufshc` → `ufshcd-qcom`
- `8804000.sdhci` → `sdhci_msm`
- `62df000c.qcom,avtimer` → `dev_avtimer`
- `3400000.pinctrl` → `atoll-pinctrl`
- `88c000.qcom,qup_uart` → `msm_geni_serial`
- `ae00000.qcom,mdss_mdp` → `msm_drm`
- `ae94000.qcom,mdss_dsi_ctrl0` → `drm_dsi_ctrl`
- `aea8800.qcom,mdss_rotator` → `sde_rotator`
- SDE secure SMMU child → `msmdrm_smmu`
- Rotator secure and unsecure SMMU children → `sde_smmu`

**Device present, no `driver` symlink observed:**
- `7c4000.sdhci`
- `17c20000.timer`
- `a88000.qcom,qup_uart`

Absence of a `driver` symlink at acquisition time is **not** proof of hardware absence, permanent disablement, or bare-metal availability.

---

## D. OBSERVATIONS AND CAUTIOUS CORRELATIONS

- **USB sysfs (unprivileged):** `/sys/bus/usb/devices/` was observed empty at capture time, while USB controller platform nodes (`a600000.ssusb`, `a600000.dwc3`) were present separately under platform sysfs. This is an observation of the host-bus view at capture time, not a causal conclusion about USB controller state.
- **Display class (unprivileged):** `/sys/class/graphics/` was observed empty while `/sys/class/drm/` exposed `card0`, `card0-DSI-1`, `renderD128`, `sde-crtc-0`, and `sde-crtc-1` linked to `ae00000.qcom,mdss_mdp` (`msm_drm`). This correlates with DRM-based display exposure in the observed Android runtime; it does not prove legacy fbdev support is absent from the kernel build.
- **Timer driver symlink:** `17c20000.timer` had no `driver` symlink in either capture. This correlates with D4 architecture-specific timer evidence (`arch_mem_timer`), but is a correlation only—not proof of the exact vendor-kernel implementation path.

---

## E. UNKNOWN / CRITICAL INTERPRETATION SAFEGUARDS

This document explicitly distinguishes:
1. **Device Tree declaration**
2. **Linux platform device enumeration**
3. **Linux driver association**
4. **Runtime usage**
5. **Bare-metal availability**

These are **not** equivalent:
- `status = "ok"` does not prove a peripheral is initialized, powered, clocked, or accessible to a bare-metal payload.
- A `driver` symlink proves Linux driver association at acquisition time, not that hardware is safe to reinitialize or take over.
- No MMIO registers were read; no hardware was initialized or modified.
- **No register address in this document may be treated as permission to map, read, write, or initialize hardware MMIO.**
- Remaining unknowns include: raw-DT resolution of the `GICR` size discrepancy (`0x1000` vs `0x100000`), the DSI interrupt cell-count discrepancy (`#interrupt-cells = 1` vs raw `4, 0`), interrupt-parent inheritance for pinctrl/MDP/SPMI, physical UART exposure, exact display panel/framebuffer ownership, safe read-only storage access, regulator/GPIO/PMIC ownership, security-world state, and payload exception level (`EL`).

---

## F. D5 ACCEPTANCE CRITERIA AND COMPLETION DECISION

### Acceptance criteria
1. D1 acquisition and identity/environment evidence documented; original transcript provenance limitation recorded. Independent verification against the original transcript bytes is unavailable and is not an automatic D5 blocker.
2. Unprivileged and privileged read-only runtime evidence recorded separately with context and privacy redaction.
3. Peripheral DT properties, provider nodes, and platform driver correlations documented without over-interpretation.
4. Material discrepancies (`GICR` size, DSI interrupt cell count, interrupt-parent inheritance) explicitly tracked as resolved or unresolved.
5. Read-only safety boundaries respected (no MMIO, no writes, no SELinux/device changes).

### Completion decision
D5 STATUS: PARTIAL.

D5 remains partial because of its own unresolved technical discrepancies and evidence limitations, including:
- GICR size discrepancy;
- DSI interrupt-cell discrepancy;
- unresolved interrupt-parent inheritance;
- unresolved USB sysfs hierarchy;
- any additional D5-specific limitations already documented in this file.

D1 transcript provenance is documented separately and is not an automatic D5 blocker.

D6 STATUS: PARTIAL.

D6 remains partial because evidence provenance, original artifact availability, reproducibility and cross-validation are not fully resolved.
