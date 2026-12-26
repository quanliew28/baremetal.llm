# Power on the POCO F3 without Android (brief 35.1 to 35.7, 35.10, 35.11)

Audit of 2026-12-25. Nothing was run. Classes describe **bare metal**: what works only under Android is not counted.

## Capabilities

| Capability | Class | Evidence and limit |
|---|---|---|
| CPU frequency (EPSS, 3 clusters and L3) | writable verified | `PERF_STATE`, opt-in `bmllm.cpufreq=` (`platform/alioth/src/cpufreq.rs:1`); logs 2026-12-16, phase25 |
| Cluster clock monitoring | read-only verified | `DOMAIN_STATE` (`cpufreq.rs:130`) |
| GPU frequency | level requests writable verified; reading the real clock: not implemented | `platform/alioth/src/gpu/compute.rs:38`; phase26/27 phone runs |
| DSP power | unsupported | no bare-metal DSP code (`docs/phase28/DSP-READINESS.md`) |
| Memory (DDR/LLCC) requests | writable verified | `bmllm.memclk=1804\|2092` once at boot (`platform/alioth/src/memclk.rs`); phase21 2026-12-19. No read-back, no run-time brake |
| Thermal sensors (TSENS) | read-only verified | `drivers/sm8250/src/tsens.rs`; SoC die only |
| Battery telemetry | read-only verified, cable in | since this audit: [BATTERY.md](BATTERY.md) |
| Charging status | read-only verified, "done" only; charging without Android not looked at | [BATTERY.md](BATTERY.md) |
| Display brightness | documented untested | device tree says DSI command control; no DSI driver in this repo |
| Backlight | not applicable (OLED) | the PM8150L WLED node is `status = "disabled"` in the DT |
| Idle loops | secondaries: verified `wfe`; main core: busy, or rests with `bmllm.idle=on` ([IDLE-SCREEN-PROFILES.md](IDLE-SCREEN-PROFILES.md)) | `platform/qemu-virt/src/worker.rs:160`; touch UI ends each turn with `spin_loop` (`kernel/src/tui_mode.rs:3193`) |
| Watchdog | writable verified (arm, pet) | `bmllm.wdt=on` (`failsafe.rs:143`), logs show "armed". No recorded test of a bite |
| Power button | unsupported | it sits behind PMIC power-on on SPMI; no SPMI driver. A long hold resets in hardware (`docs/hardware/boot-path.md:253`) |
| Boot deadline | writable verified | `bmllm.deadline=` (`failsafe.rs`); used by unattended runs. A record of it firing was not looked for |
| Reboot | writable verified | PSCI `SYSTEM_RESET`, `reboot` and `reboot bootloader` (`platform/alioth/src/platform.rs:206`) |
| Shutdown | documented untested | `power_off` calls PSCI `SYSTEM_OFF` (`platform.rs:238`); no alioth path calls it |

## Battery and charging

From the running-kernel device tree (`target/alioth/alioth.dtb`, decompiled read-only):

- Fuel gauge: `qpnp,fg`, `qcom,fg-gen4`, inside the PM8150B PMIC, reached over **SPMI** (arbiter `0xc440000`, PMIC
  slave ids 2 and 3). Sub-blocks: `fg-batt-soc@4000`, `fg-batt-info@4100`, `fg-rradc@4200`, `fg-memif@4300`.
- Charger: `qcom,qpnp-smb5` (PM8150B); BQ25970 charge pump on I2C `0x66`; SMB1390 second charger
  (`docs/hardware/alioth-capability-matrix.md:90`).
- Battery authentication chip `maxim,ds28e16` (not needed for telemetry).
- **Owner**: in this device tree the gauge is a child of the application processor's SPMI node; no `pmic_glink` or
  remote-processor gauge node was found. So the Android kernel drives it from the CPU. What the gauge and charger do on
  their own after RAM boot, and which SPMI channels this execution environment may write, are **unknown**.
- Read under Android on 2026-12-15 (`docs/hardware/device-inventory.md:130`): 4520 mAh design, 3446 mAh full, voltage,
  current, 32.2 C. None of this is readable bare metal today.
- Register offsets inside those blocks are not in this repository and must come from the pinned vendor or mainline
  sources. None are guessed here.

Consequence: bare metal cannot see battery level, battery temperature or whether power is connected. A long run on a
low or unplugged battery ends without warning.

First step (needs research): an SPMI arbiter driver that only reads, proven on a PMIC revision register, then the gauge.

## Display and backlight

- Panel `mdss_dsi_k11a_38_08_0a_dsc_cmd`, AMOLED, command mode (the boot arguments in the DT name it).
- DT: `bl-pmic-control-type = "bl_ctrl_dcs"`, levels `0x1` to `0xfff`, initial `0x218`, with
  `mi,mdss-dsi-bl-dcs-big-endian-type`. So brightness is a command to the panel, not a PMIC rail.
- Missing: any DSI host driver. The boot loader's splash buffer is all the kernel uses. Sending a command through a live
  command-mode link without taking over the display is research, with a risk of a dark screen until reboot.
- **Available now**: on OLED, black pixels draw little power. Dimming the drawn colours, or blanking after an idle time
  and waking on touch, needs only the framebuffer. The saving is unmeasured (no battery reading; use a USB meter).

## Profiles (35.7), PROPOSED

Built only from controls that exist. `RECOVERY` is the current default (no clock writes).

| Profile | CPU row | Guards | Memory | Screen |
|---|---|---|---|---|
| BATTERY_SAVER | low fixed row | brake, governor | firmware | dim, blank when idle |
| BALANCED | max + governor | brake, governor | firmware | normal |
| PERFORMANCE | max + ramp + brake | brake | firmware unless chosen | normal |
| BENCHMARK | fixed row, recorded | unchanged | recorded | normal |
| RECOVERY | untouched | guard | firmware | normal |

`cpufreq` and `memclk` are read at boot today. Changing profile from the UI needs a run-time setter that can only lower
a ceiling chosen at boot, or a reboot.

## Levels (35.10) and shutdown (35.11)

| Level | Meaning | State |
|---|---|---|
| Active compute | workers running | exists |
| Waiting for input | core 0 loops | busy today; WFI/WFE with the 100 Hz tick as wake is PROPOSED |
| Screen idle | blank or dim | PROPOSED |
| Workers idle | `wfe` | exists |
| Cores off (PSCI `CPU_OFF`), suspend | | not implemented; needs research |
| Power off | `SYSTEM_OFF` | untested |

Shutdown order, PROPOSED: stop generation, save chat and settings, stop USB transfers and eject, flush UFS, record the
reason in ramoops, then `SYSTEM_OFF`; if it returns, say so on screen and hold. With a charger connected the phone may
start again: unknown, to be seen on the phone.
