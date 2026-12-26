# Internal cameras of the POCO F3

**State, 2026-12-25: the main and front cameras are VERIFIED ON BARE-METAL DEVICE** (steps 1 to 4 and the chat screen's
camera with a question; results in [`HARDWARE-VALIDATION.md`](HARDWARE-VALIDATION.md)). The ultra-wide and macro cameras and
step 5 are IMPLEMENTED BUT UNVERIFIED. The first run of step 1 hung; the cause was found and fixed.

About that run: console lines were only queued for USB, so lines queued behind a transfer under way could be lost if the
main core then stopped serving USB; the last line seen need not be where it stopped. Camera lines are now flushed one by
one (at most 0.1 s each). A copy in ramoops (`bmllm.ramoops=1`) or the `core0_elr` of a `STALL` line also tells.

An earlier version of this page said the cameras were out of reach without public sensor code. That was wrong: HakiOS for
this phone reports pictures from all four sensors through CSIPHY, CSID-lite and IFE-lite into memory, with no image
processor firmware. We have not run it.

## The sensors

Buses, pins and voltages are the phone's device tree's (`cam-sensor@0..3`). The names are what the phone's Android
properties and module files say.

| `cam_sensor=` | Part | I2C | SDA/SCL | Reset | MCLK pin | CSIPHY | Turn |
|---|---|---|---|---|---|---|---|
| `wide` (default) | IMX582 | 0x10 | 101/102 | 93 | 94 | 1 | 90 |
| `front` | S5K3T2 | 0x10 | 107/108 | 109 | 97 | 4 | 270 |
| `ultra` | IMX355 | 0x1a | 105/106 | 78 | 96 | 2 | 90 |
| `macro` | S5K5E9 | 0x2d | 103/104 | 92 | 95 | 0 | 90 |

Supplies: PM8008 LDOs (I2C on GPIO 48/49, reset GPIO 77) and PM8150A LDOs voted through RPMh (`ldoc5` 1.8 V I/O; `ldoc3`
for the ultra-wide; `ldoc2` for the macro, which the display shares, so it is never voted off).

The control bus is bit-banged on the sensor's two pins; the CCI controller is not used.

## Register tables

The sensors' register values are the vendor's and are not in this repository. On the owner's machine:

```sh
python3 -I tools/phase37/camtable.py --sensor wide com.qti.sensormodule.alioth_sunny_imx582_wide.bin imx582.tab
```

The files go to `/camera/` on the model disk, named `imx582.tab`, `s5k3t2.tab`, `imx355.tab`, `s5k5e9.tab`; the phone
reads them with `bmllm.models=dsu`. The format is in `drivers/camera/src/table.rs`. The phone's parser checks every
length, takes 8- and 16-bit writes only, and refuses a table that starts the stream anywhere but in its "on" list. A
start through some other, unknown register cannot be ruled out.

This phone's modules: `sunny_imx582_wide`, `ofilm_imx355_ultra`, `ofilm_s5k3t2_front`, `sunny_s5k5e9yx04_macro`.

## Steps

Nothing happens without
`bmllm.cam`. Each step prints what it will touch before it does, stops at the first surprise, and puts back what it
changed. Run them in order, one boot each.

| Boot words | What happens | Good sign |
|---|---|---|
| `bmllm.cam=1` | Reads clocks, pins and, if it is out of reset, the PM8008. | Camera clocks off, sensor in reset. |
| `bmllm.cam=2` | Powers one sensor, reads its ID, powers down. | The expected chip ID, then `put back`. |
| `bmllm.cam=3` | CSID test pattern through IFE-lite into memory; no sensor. | A frame, guards intact. |
| `bmllm.cam=4` | One frame of the sensor, shown for 5 s. | A picture. |
| `bmllm.cam=5` | Ten pictures on demand. | Sizes, times and dropped frames. |

Also `bmllm.cam_sensor=`, `bmllm.cam_mode=N` (default: the mode with the fewest pixels) and `bmllm.cam_smmu=open`.
Steps 2, 4 and 5 need the sensor's table; steps 1 and 3 do not.

Step 3 and later refuse to run if the SMMU lets streams it has no entry for pass through, since the camera's buffer
would then not be the only thing it could reach. If step 3 says so, `bmllm.cam_smmu=open` goes on anyway: our streams
are still translated, any other camera stream would not be.

A red square in the top right corner is up whenever a sensor is powered.

## The chat screen's camera

Boot word `bmllm.camera=on` (off by default). With a model that takes pictures (LFM3) loaded, the chat screen has a
**Camera** button. A press loads the model's encoders if needed, powers the main camera and shows a live view over the
conversation, with the red square up. **Take** (once something is seen) keeps the next frame at up to 512x512, closes the
camera and puts the picture in the next question; the button then reads **Drop pic**. **Close** closes it with nothing
taken.

It also closes after 60 s, on leaving the chat, on a model load, when a question is sent or a reply runs, on Volume Down
or `cancel`, on any error, and after 3 s without a frame. Nothing but the button or a serial word opens it.

Serial console words, for tests: `camera open`, `camera take`, `camera close`.

A waiting picture is dropped by **Drop pic**, a new chat, another chat or a model load. It lives in memory only; the chat
record holds the question's text.

`bmllm.cam_mode=N` and `bmllm.cam_smmu=open` apply here too. The table comes from the image (`alioth-cam-tables`) or the
model disk.

**Time.** A turn of the main loop looks once for a finished frame and waits for none: it copies the frame, develops it and,
now and then, writes the exposure (four short transfers). On the host, developing 1920x1080 took 5 ms; the phone's time,
and so whether a turn stays under 100 ms, is not measured. Opening holds the loop: the encoders' load the first time, then
the camera. Computed, not measured: about 0.4 ms a register write, at most 8,224 writes (3.7 s), table delays at most 2 s
(a longer table is refused), console flushes under 1 s; under 7 s in all for the camera, and about 1 s for a table of a
thousand writes.

**Exposure** (all four; tried on the main and front ones): the sensor's SMIA registers, coarse integration `0x0202` (4 lines to the frame length less
40), analog gain `0x0204` as the code `1024 - 1024/gain` (1x to 16x, code 0 to 960), between `0x0104` 1 and 0. The mean of a
sample of every third delivered frame steers it, at most a doubling or halving each time, lines before gain. That these
registers act so on this IMX582 is taken from HakiOS and Linux's `imx355.c`, not seen. There is no digital gain.

## What is not put back

- The MMCX and MX level votes at NOM. They cannot be read back. If something else on the applications processor had voted
  higher on the same RSC, this lowers it; we know of no such vote.
- The camera clocks' PLL setting and root clock sources are left configured, with their branches off.
- `ldoc2` stays on (display).
- The frames' buffer (about 32 MiB) is never freed, in case a device was not stopped.

## Where it differs from the device tree

The tree gives the camera SMMU the streams 0x800, 0x801, 0x840, 0x841, 0xc00, 0xc01, 0xc40, 0xc41 with mask 0x400. We route
0x800 and 0x840 with that mask, as HakiOS does, which covers 0xc00 and 0xc40. A write from the odd streams would be an
unmatched one. Step 3 shows whether that matters.

## Picture

RAW10 to RGB at half size: black level 64, one RGB pixel per Bayer cell, grey-world white balance, gamma 2.2, turned
upright, then `image-prep`. The boot steps keep the table's exposure. No lens shading or colour matrix, so pictures may
be flat. The focus motor is never powered. On the host, 1920x1080 RAW10 to 540x960 RGB took 5.2 ms (not the phone).

## Harm and recovery

A wrong voltage can destroy a sensor: the voltages are constants from the device tree, and a table can only switch a
supply on or off. A register behind a stopped clock can hang the bus and reset the phone; the driver reads camcc and
camera blocks only after their clocks report running. The frames are confined by the SMMU and watched by guard bytes. With
a RAM boot a reset returns to Android.

## Privacy

A camera sees the room. It is off without a boot word, marked on the screen while powered, and no log or error holds pixel
values of a sensor's picture. Step 3 prints ten bytes of the made-up test pattern.

## Not done

Nothing but step 1 is run on the phone. No focus (the lens rests where it is unpowered), flash, EEPROM calibration,
front camera on the chat screen, and only the RAW10 modes. The web page cannot open the camera.
