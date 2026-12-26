# Sensors of the POCO F3

2026-12-25. Study only; nothing new run on the phone. **Already working: CPU temperatures (TSENS) and PMIC battery
reads.** Keys and board thermistors are PROPOSED. Motion, light and proximity are NOT IMPLEMENTED (behind the SLPI).

**Correction, later on 2026-12-25:** they are not blocked. HakiOS (`xiongnemo/hakios-alioth`, commit `86cf98b`, status page of 2026-12)
reports ambient light, accelerometer, gyroscope, magnetometer and orientation working on this phone, by starting the
SLPI with the phone's own signed firmware and FastRPC. Our audio DSP now starts the same way (`AUDIO-DSP.md`), so the
SLPI (PAS id 12, region `0x88c00000`) is PROPOSED as the next step. Buttons are IMPLEMENTED BUT UNVERIFIED.

Sources: **DT** the phone's device tree; **M** Linux v6.12; the repository. "Inferred" marks our reading.

## What the CPU's own buses hold

Every compatible under an I2C or SPI node in DT: NFC, two CS35L41, haptic (AW8697), FSA4480, FM radio (`rtc6226`),
chargers and wireless charging parts, PM8008, the FocalTech touch chip and an infrared LED (transmit only).
**No accelerometer, gyroscope, magnetometer, ambient light or proximity part is there**, and none is named anywhere
in DT. No hall switch: `gpio-keys` holds volume up only.

## Behind the SLPI

DT has `qcom,msm-ssc-sensors` and `ssc@5c00000` with firmware `slpi` (PAS id 12), and Android shows a GLink
channel to it busy (`docs/hardware/raw/proc-interrupts.txt`). Inferred: accelerometer, gyroscope, compass, light
and proximity hang on the SLPI's own buses, which DT does not describe. Their part names are not known to us (they
would be in Android's vendor sensor files). Android also shows an "ultrasonic proximity" device
(`device-inventory.md`); inferred to work through the audio path.

To reach them: SLPI firmware, signed for this phone, loaded and checked by the secure world (SCM/PAS); SMEM,
GLink, QMI; the sensor service protocol, which is not public in M. `crates/qcom-ipc` has host-tested codecs and no
hardware behind them (`docs/phase33/HARDWARE-BLOCKERS.md`). Driving SLPI's I2C from the CPU instead would need
its pins and engines, which are inferred to be protected. Do not try.

## Readable by the CPU

| Source | Where | State |
|---|---|---|
| CPU, GPU, DDR temperatures (TSENS) | `0x0c263000`, `0x0c265000` | working (`drivers/sm8250/src/tsens.rs`) |
| Battery percent, voltage, current | PM8150B over SPMI | working (`docs/phase35/BATTERY.md`) |
| Power and volume-down keys | PM8150 (slave 0) PON, `0x0810` bits 0, 1 (M `pm8941-pwrkey.c`, DT `pon@800`) | IMPLEMENTED BUT UNVERIFIED |
| Volume up | PM8150 GPIO 6, status `0xc510` bit 0 (M `pinctrl-spmi-gpio.c`, DT `gpio-keys`) | IMPLEMENTED BUT UNVERIFIED |
| Thermistors `xo`, `skin`, `pa1` (PM8150); `conn`, `wireless` (PM8150B); `camera_flash`, `skin_msm`, `pa2`, `wifi` (PM8150L) | ADC5 at `0x3100` of each PMIC (DT) | needs a PMIC **write** to start a conversion |
| Touch chip | SPI `0x990000` | touch working; whether it reports proximity or palm is unknown |
| Fingerprint sensor | FPC, own driver node | not studied; inferred handled by secure software |

Sizes in M: SPMI arbiter 1,895 lines; `qcom-spmi-adc5.c` 940 plus `qcom-vadc-common.c` 772 (GPL-2.0). No
Qualcomm firmware is needed for anything in this table.

## Best first candidate: the power and volume-down keys

One register over the SPMI observer path that has run on this phone (arbiter version `0x50010000`,
`docs/phase35/evidence/battery-probe.txt`). Change in `platform/alioth/src/spmi.rs`: add peripheral `(0, 0x08)`
and allow address `0x0810` for slave 0.

- Expect `0x00` with no key held; bit 0 set while power is held, bit 1 while volume down is held (inferred from
  M `pm8941-pwrkey.c` `PON_RT_STS`, `PON_KPDPWR_N_SET`, `PON_RESIN_N_SET`).
- Harm: the only store is the observer's command word; no PMIC state changes. A refusal reads as "denied".
  Holding power long still resets the phone, as always (DT `s1-timer`, `s2-timer`).
- Use: buttons that work when touch does not.

Volume up is the same kind of read (`0xc510`, expect 1 released and 0 pressed, inferred from the active-low flag
in DT; the pin's pull-up is assumed left set by the bootloader).

## Thermistors, later

Useful for the thermal governor (skin temperature). Needs the SPMI read/write channel, which the project does not
map and a CI check guards; that is the owner's decision. Whether the PMIC's threshold monitor (`adc_tm@3500`)
keeps readable results without a request was not established.

**What would change the verdict for motion and light sensors:** the owner supplying `slpi` firmware, the secure
world accepting it from our kernel, and a documented sensor protocol. None is near.

## The buttons (2026-12-25)

`bmllm.buttons=on` (`platform/alioth/src/spmi/buttons.rs`): read every 40 ms over the observer channels, nothing written. Any button
lights the screen; volume down also stops a reply or speech that is being made. A button held at boot counts only after it was let
go. Volume up is left out unless its pin is an enabled input. The first failed read ends it for that boot. Tested on the host
with a simulated chip; nobody has pressed a button on the phone yet. HakiOS reads the same registers on the Mi 10 and this phone.
