# Read-only battery telemetry without Android (brief 35.2, 35.3)

Researched 2026-12-25. The one-time read (`bmllm.battery=probe`) ran on the phone without Android the same day: [evidence/battery-probe.txt](evidence/battery-probe.txt). The repeated reading (`bmllm.battery=on`) ran for about 95 s in three images, cable in and battery full: [evidence/battery-on.txt](evidence/battery-on.txt). Capacity and cycles were not set, and the time left was missing. Facts and offsets only; no code was copied.

## Answer first

With register reads alone (no request to the gauge, no PMIC write) the public sources show:

| Reading | Plain registers? |
|---|---|
| Battery percent (the gauge's monotonic state of charge) | yes |
| Battery voltage | yes |
| Battery current, signed | yes |
| Learned full capacity, cycle count | yes (PMIC scratch memory) |
| Charger state, USB and wireless input present, battery missing | yes |
| Remaining charge and time left | derived from the above, not read |
| Battery temperature | **no confirmed way** (gauge memory, needs writes) |
| Resistance, nominal capacity, charge counter, predicted voltage | no (gauge memory) |

"Plain read" is about the PMIC. The SoC side still needs one MMIO store per read: the command word of an SPMI
**observer** channel. There is no way to read SPMI with loads only.

## Sources

- **V**: Xiaomi's published kernel for this device, `MiCode/Xiaomi_Kernel_OpenSource`, branch `alioth-r-oss`,
  commit `2fdca387269615872d4ff798e8da7d33345c1338`.
- **M**: Linux `v6.12` (`adc218676eef25575469234709c2d87185ca223a`).
- **DT**: the running kernel's device tree (`target/alioth/alioth.dts`, local, not published).

Both kernels are GPL-2.0. `arb` = `drivers/spmi/spmi-pmic-arb.c`; `qcom/` = `drivers/power/supply/qcom/`.

## SPMI arbiter (version 5)

| Region (DT, `qcom,spmi@c440000`) | Address | Size |
|---|---|---|
| core | `0x0C440000` | `0x1100` |
| chnls (read/write channels, **never used here**) | `0x0C600000` | `0x2000000` |
| obsrvr (observer channels) | `0x0E600000` | `0x100000` |
| cnfg | `0x0C40A000` | `0x26000` |

`qcom,ee = 0` and `qcom,channel = 0` in the DT. An EE (execution environment) is the arbiter's name for one bus user.

- Version: word at core+0. v5 is `>= 0x50000000` (V arb:23-26). `>= 0x70000000` is a different layout (M arb:27).
- Channel map (V arb:896-962, 1116-1119): for APID `n` = 0..511, word at core+`0x900 + 4n`. Zero = unused. Bits 19:8
  are the PPID = slave id (4 bits) then peripheral (address bits 15:8). Bit 24 marks the interrupt owner.
- Ownership (V arb:53-54, 921-924): word at cnfg+`0x700 + 4n`, bits 2:0 = the EE allowed to **write** that channel.
- Several APIDs may carry one PPID. The driver takes the one owned by its EE, else the first (V arb:930-945).
- Observer channel (V arb:993-1010): obsrvr+`0x10000 * ee + 0x80 * apid`. The driver checks ownership only on the
  read/write window, not on the observer (V arb:1008-1018).
- Registers in a channel (V arb:30-36): command `+0x00`, status `+0x08`, read data `+0x18` (bytes 0-3) and `+0x1C` (4-7).
- Command word for a read with a 16-bit address (V arb:338-373, 1028-1031):
  `(1 << 27) | ((addr & 0xFF) << 4) | (len - 1)`, 1 = extended read long, `len` 1..8. Slave id and peripheral are
  implied by the channel.
- Status (V arb:57-62, 244-295): bit 0 done, bit 1 failure, bit 2 denied, bit 3 dropped. Done with any of the others
  is an error.
- Time limit: poll up to 1000 times, 1 µs apart, then give up (V arb:96, 250, 263-292; M arb:104 the same).

Not certain:

- That our kernel runs as EE 0. It runs where Linux would, so it should; nothing has shown it.
- That the firmware lets this EE use the observer for these peripherals. The answer is the status word (denied).
- That the arbiter is clocked and reachable after RAM boot. Android uses it from the same boot chain; untested here.
- Sharing: the channels are per EE. Only one core may drive one read at a time.

## Where things are

PM8150B is slave id **2** for the gauge and charger (DT `qcom,pm8150b@2`). Gauge peripherals (DT `qpnp,fg`,
`qcom,fg-gen4`): BATT_SOC `0x4000`, BATT_INFO `0x4100`, RR ADC `0x4200`, MEM_IF `0x4300`. The scratch memory the
gauge driver uses is `sdam@b100` of **PM8150, slave id 0** (DT `nvmem` of the gauge node).

### Revision (the first thing to read)

Slave 2: `0x0104` type, `0x0105` subtype, `0x0101`-`0x0103` revision (M `drivers/mfd/qcom-spmi-pmic.c:19-23`).
Type is `0x51` for Qualcomm PMICs (line 26); PM8150B subtype is `0x20` (M `include/soc/qcom/qcom-spmi-pmic.h:39`).

### Plain registers

| Value | Address | Format | Scale | Source (V) |
|---|---|---|---|---|
| State of charge | `0x4009`, copy `0x400A` | u8 | 0..255 of full | `qcom/fg-reg.h:47-48`, `fg-util.c:870-897` |
| Voltage | `0x41A0-1`, copy `0x41A6-7` | u16 LE | 122.070 µV/LSB | `fg-reg.h:239,252`, `fg-util.c:1059-1099` |
| Current | `0x41A2-3`, copy `0x41A8-9` | i16 LE | 488.281 µA/LSB | `fg-reg.h:243,254`, `fg-util.c:1015-1056` |
| Battery missing | `0x4210` bit 0 | bit | | `fg-reg.h:14-15`, `qpnp-fg-gen4.c:3788-3796` |
| Charger state | `0x1006` bits 2:0 | 0 inhibit, 1 trickle, 2 precharge, 3 full-on, 4 taper, 5 done, 6 pause, 7 disabled | | `qcom/smb5-reg.h:31-41` |
| USB input present | `0x1310` bit 4 | bit | | `smb5-reg.h:234`, `smb5-lib.c:5331-5345` |
| Wireless/DC input present | `0x1410` bit 4 | bit | | `smb5-reg.h:325` |
| Scratch memory valid | slave 0 `0xB180` = `0xA5` | u8 | | `qpnp-fg-gen4.c:36,39` |
| Cycle counts, 8 buckets | slave 0 `0xB181` + 2i | u16 LE | cycles | `qpnp-fg-gen4.c:37,1520-1527`, `fg-core.h:82` |
| Learned full capacity | slave 0 `0xB191-2` | u16 LE | mAh | `qpnp-fg-gen4.c:38,749-765` |

The scratch offsets are from the peripheral base (V `drivers/nvmem/qcom-spmi-sdam.c:72`).
The vendor's cycle count is the integer average of the 8 buckets (`qcom/fg-alg.c:217-238`). This device's build can
report the battery's authentication chip instead (`qpnp-fg-gen4.c:5272-5277`), so Android's figure may differ.

**Copies.** The gauge keeps two copies. The vendor driver reads both and accepts them only when equal, up to 5 tries
(`fg-util.c:22`). Do the same.

**Sign of current.** Positive = discharging, negative = charging. From the vendor's use of it
(`qpnp-fg-gen4.c:3569-3578`); check it on the phone with the cable in and out.

**Check against Android's own figures** (`docs/hardware/raw/sysfs-battery-thermal.txt`): `voltage_now=4384998` is
exactly raw 35922 at this scale and `current_now=2929` exactly raw 6, both with integer truncation. So the two scales
fit Android's numbers. The addresses are not proven by this.

**Percent will differ from Android.** Android does not show `raw * 100 / 255`: this vendor driver remaps the upper and
lower ends, adds a few points in between for this battery, and below a voltage threshold replaces the value with its
own (`fg-util.c:900-962`, `qpnp-fg-gen4.c:1004-1062`). We report the gauge's value, rounded, with 1..99 for any raw
value short of empty and full, and do not imitate the remapping. Expect a difference of several points.

### Needs the gauge's memory interface (writes)

The gauge's SRAM is read only after a request: the driver writes `MEM_IF` registers (`0x4340`, `0x4350` and further)
to ask the gauge for access, waits, then releases (`fg-memif.c:845-867`, `fg-util.c:629-660`). That changes the state
of a unit that manages the battery, so it is **out of scope**. It holds: battery temperature, resistance, nominal
capacity, charge counters, predicted voltage.

### Temperature

Android's figure comes from gauge SRAM (word 328, 0.25 °C steps; `qpnp-fg-gen4.c:146, 834-858`). Two plain registers
might carry a temperature, and **neither is confirmed for this chip**:

- `0x4288-9`: named a battery temperature in `fg-reg.h:39-41` with a gen4 mask, but the gen4 driver never reads it.
- `0x4150-1`: named a battery temperature in `fg-reg.h:108-112`, used by the older gen3 driver.

The crate reports temperature as unavailable. Stage 4 below looks at these two without trusting them. The PMIC's
other ADC (`vadc@3100`) needs a written conversion request.

Until a temperature exists, the SoC's TSENS readings must not stand in for the battery's.

## Staleness

- A reading carries the time it was taken. How old the register's content then is, the sources do not say. **Unknown**;
  stage 3 measures how often voltage and current change.
- Whether the gauge keeps updating all of these with no operating system is **unknown**. It is hardware and it managed
  the battery before our kernel started, but Android's driver also restarts, calibrates and corrects it.
- Learned capacity and cycle count are what Android last wrote. They do not change under our kernel.

## Staged plan for the phone (all reads)

`bmllm.battery=probe` (`platform/alioth/src/spmi.rs`) does stages 1 to 3 once; that ran with the cable in, and its values
agreed with Android's. Not done: cable out and stage 4. Each stage stops on a denied, failed, dropped or
timed-out status. Before each, note Android's figures.

1. **Arbiter.** Print the version word, then the APID, owner EE and map word found for slave 2 peripheral `0x01`.
   Then read `0x0104` and `0x0105`: expect `0x51`, `0x20`. Under Android first read the same two registers (root), and
   keep the revision bytes to compare. Anything else: stop.
2. **One gauge value.** State of charge (`0x4009` and copy) against `capacity`. Expect equal copies and a value within
   a few points.
3. **Voltage and current.** Against `voltage_now` and `current_now`, cable in, then cable out. Confirms scale, sign and
   update rate. Then charger state and input-present bits against `status`.
4. **Capacity, cycles, temperature candidates.** Cookie, `0xB191`, buckets against `charge_full` and `cycle_count`
   (3446 mAh and 11 on 2026-12-15; see above on cycles). Print `0x4288-9` and `0x4150-1` raw at two battery temperatures a few degrees
   apart; adopt one only if it follows Android's `temp` with a stable scale.

## Code

`crates/battery-telemetry`: decoding only. The hardware is behind a trait with one method, a read, so a PMIC write
cannot be expressed through it. It is host-tested. The implementation for the arbiter is `platform/alioth/src/spmi.rs`.
