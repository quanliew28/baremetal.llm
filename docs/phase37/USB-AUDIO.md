# USB host and USB sound on the POCO F3

2026-12-25. Study only; nothing run on the phone. **Verdict: NOT IMPLEMENTED. USB host is PROPOSED.** Device mode
(console, page) works on this phone; host mode has never been tried by us. **Correction, later on
2026-12-25:** HakiOS (`xiongnemo/hakios-alioth`, commit `86cf98b`, status page of 2026-12) reports host mode on this phone with
keyboards, mice, hubs and read-only disks, so the controller, PHY and 5 V supply can do it; it does not report USB
sound or cameras. This file holds the host layer that
`USB-CAMERA.md` shares.

Sources: **DT** the phone's device tree; **M** Linux v6.12 (GPL); **V** LineageOS `android_kernel_xiaomi_sm8250`,
`lineage-22.1` at `fcedce48` (GPL-2.0); `docs/hardware/usb-dwc3.md`; `docs/phase35/BATTERY.md`. Read as
documentation, nothing copied. "Inferred" marks our reading.

## Chips and bus

- Controller: Synopsys DWC3 at `0xa600000` in wrapper `ssusb@a600000` (`qcom,dwc-usb3-msm`), `dr_mode = "drd"`,
  `maximum-speed = "high-speed"`, PHY `hsphy@88e3000` (DT). So USB 2.0, 480 Mb/s.
- VBUS source: the PM8150B charger's boost (`qcom,qpnp-smb5`, regulator `smb5-vbus`), on SPMI slave 2 (DT).
- Also on the path: `fsa4480` switch on I2C `0x884000`, which shares the connector with analogue audio (DT).

## Layers, power to samples

| Layer | Have | Needed | Size and licence elsewhere |
|---|---|---|---|
| Clocks, PHY, rails | left on by the bootloader (assumption that holds in device mode) | same | |
| VBUS 5 V | SPMI **reads** only | SPMI write channel, OTG enable, faults | M `qcom_usb_vbus-regulator.c` 110, GPL-2.0 |
| Core in host mode | DWC3 device driver | set `GCTL.PRTCAPDIR` to host | M `dwc3/host.c` 226 |
| xHCI | nothing | rings, contexts, commands, root port, isochronous | M `xhci*.c`, `xhci.h` 16,944, GPL-2.0 |
| USB core | nothing on the host side | enumeration, hubs, descriptors | M `core/hub.c`, `message.c` 8,935 |
| UAC1, UAC2 | `crates/pcm`: rates, buffers, speech detection | descriptors, clock, format, iso stream, feedback | M `sound/usb` (7 files) 10,017, GPL-2.0-or-later |

No Qualcomm firmware and no DSP is needed for plain host transfers. Android may move USB audio to the ADSP
(`qcom,usb-audio-qmi-dev` in DT, V `usb_audio_qmi_svc.c`); that is an option of theirs, not a requirement.
Inferred size of our own: a polled xHCI for one port, control and isochronous only, one hub level, is several
thousand lines. Not measured.

## VBUS: which register, which protection

PM8150B, DC-DC peripheral `0x1100` (V `smb5-reg.h`, M the regulator driver):

- `0x1140` bit 0 `OTG_EN`: the phone drives 5 V.
- `0x1152` bits 2:0 current limit: 0 = 500 mA up to 5 = 3 A.
- `0x1153` bit 1 `OTG_EN_SRC_CFG`: hardware may enable VBUS by itself. Linux clears it.
- `0x1156` fault configuration. DT interrupts `otg-fail`, `otg-oc-hiccup`, `otg-oc-disable-sw` show the boost has
  over-current handling; its exact behaviour was not studied.
- Type-C role: `0x1544` (source-only, sink-only bits) (V).

Writing needs the SPMI arbiter's read/write channel. The project never maps it, and `tools/ci/device-write-guard.py`
checks that. Allowing it is the owner's decision: a PMIC write can change the charger and the rails.

## A powered hub or a Y cable instead

Inferred, untested. On USB 2.0 the data role is `PRTCAPDIR`, a controller setting, and D+/D- do not depend on who
supplies VBUS. So with VBUS from outside, host mode may work without `OTG_EN`:

- **Y cable** (data to the device, 5 V from a charger into the device side only): simplest. The phone must not get
  5 V on its own VBUS while it also sources it.
- **Powered USB-C dock with power delivery**: it normally expects the phone to swap data role by a PD message; there
  is no PD stack. Its hub may still answer plain USB 2.0 signalling. Unknown.
- Read `0x1153` first: with bit 1 set, attaching an adapter could switch the phone's own 5 V on against the
  outside supply.

## How to test and recover

The cable to the computer is the console, so both cannot be plugged in.

1. Start the test kernel from memory with the watchdog and a deadline (`bmllm.wdt=on bmllm.deadline=…
   bmllm.failsafe=reset`), so it always falls back to Android.
2. It waits for the computer to disconnect, then switches to host, logs to the screen and to the console's kept
   output, and after a fixed time switches back to device. The console replays what was kept after a reconnect
   (`usb-dwc3.md` section 11; verified for forced disconnects, not for a pulled cable).
3. Every exit path, panic included, clears `OTG_EN` if it was ever set. Whether the bit survives a warm reset is
   unknown; holding power is the last resort.

## UAC on top

Isochronous transfers: one per 125 µs microframe at high speed, 1 ms frames at full speed (USB 2.0, 5.6). UAC1
devices are usually full speed; UAC2 adds clock entities. 48 kHz 16-bit mono is 96 kB/s. Asynchronous sinks need
the feedback endpoint. Spec: USB Audio Class 1.0 and 2.0 (usb.org). No heap growth from descriptors.

## First thing to show, at low risk (no write to any PMIC register)

Add `(2, 0x11)` to the peripherals and `0x1140`, `0x1152`, `0x1153` to `ALLOWED` in `platform/alioth/src/spmi.rs`,
then read them with the computer's cable in. Expected: `0x1140` bit 0 = 0 (inferred: the phone is sinking);
`0x1152` and `0x1153` unknown, record them; the channel's `owner_ee` 0 as for its neighbours (inferred; the
arbiter version read `0x50010000` on 2026-12-25). Harm: the only store is an observer command word; a refused read
returns "denied". Risk is that of the battery probe, which ran.

Second: DWC3 host registers need no VBUS. Set `PRTCAPDIR` to host with no cable and read the first xHCI word
(`0x0a600000`; its upper half is `HCIVERSION`, expect 0x0100 or 0x0110, xHCI spec). Harm: loses the console until reset.

**What would change the verdict:** a host-mode enumeration of one full-speed device through a Y cable.
