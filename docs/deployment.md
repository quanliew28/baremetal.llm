# Alioth boot artifact and RAM-only deployment procedure

> [Hardware checklist](PORTING.md) · [Recovery](RECOVERY.md). Verify the selected device and unlock state directly in fastboot. Android properties can disagree with the bootloader. Stop if fastboot cannot confirm an unlocked Alioth. This procedure does not apply to Joyeuse.

Status: the builder is **host-only** (it never runs `fastboot`, flash, erase,
boot, or modifies a phone). The alioth path has since been executed in
owner-approved windows: stage 1, opt-in stage 2 inference, SMP, opt-in EPSS
clocks, USB CDC-ACM, bare-metal chat and physical benchmark runs have
committed logs/records (see `docs/hardware/alioth-first-boot.md` and
`benchmarks/results/alioth-baremetal/`, summarised in `docs/STATUS.md`).
Opt-in touch was also verified (2026-12-16).
`bmllm.ufs=probe` and any storage access remain unvalidated;
Phase 17 adds no physical storage write path. The only safe deployment is
RAM-only `fastboot boot` — never `fastboot flash` or `erase`.

## 1. Building the artifact

The alioth DTB must come from the user's own phone. Do not invent one:

```sh
adb exec-out su -c 'cat /sys/firmware/fdt' > alioth.dtb
tools/alioth-bootimg.sh --dtb alioth.dtb
```

This produces `target/alioth/bmllm-alioth-boot.img`:

* Android boot image magic `ANDROID!`, **header v1**, `page_size=2048`,
  `base=0x10000000`, `kernel_offset=0x8000` (`kernel_addr=0x10008000`),
  `ramdisk_offset=0x16000000`, `tags_offset=0x100`, board `alioth`;
* kernel payload = `gzip -n Image` with the supplied DTB appended after the
  gzip stream (no ramdisk); the default Image is built by
  `kernel/mkimage.sh --features alioth` (the alioth kernel variant, stage-1
  paint boot; stage 2 is opt-in and off by default). The builder prints the
  final boot image **SHA-256**;
* AOSP `mkbootimg.py` pinned at commit
  `34bc8bfb493401f7aadbd3b434f9fbfa521e9301` (Apache-2.0), fetched into the
  git-ignored cache `target/alioth/cache/mkbootimg.py` and verified with
  SHA-256 `2a8d05d34110f66c463668f43fc812ce2e46e66459c347eaadb080271df69aa8`.

The builder is strictly host-side: it never executes `fastboot`, `flash`,
`erase`, `dd`, or any device/storage command. Any device/storage-related
argument is refused, and the script prints the manual RAM-only `fastboot boot`
command for the user to run only after review (H-H5; `tools/verify.sh` also
greps `tools/` to keep flash/erase/slot-switch/`dd of=/dev` invocations out of
tooling).

`--dtb` is required and the script refuses to run without it. If `fdtget` is
available, the script verifies root `qcom,msm-id = <356 0x20001>` (356 /
131073) and `qcom,board-id = <44 0>` (44 / 0), which ABL uses to match this
board; a DTB missing or mismatching those IDs is rejected. Without `fdtget`
the check is skipped with a warning. `--image <Image>` may override the kernel
Image; by default `kernel/mkimage.sh` builds it. The script only reads and
writes host files.

**Boot image size limit:** the observed ABL placement leaves about **250 MB**
for the decompressed Image and its runtime footprint. Incompressible 240 MB
blobs booted; 300 MB and 520 MB did not, and the 240 MB case took about 85 s
to bring up serial — set `ALIOTH_RUN_PORT_WAIT_S` (e.g. 240) for
`tools/alioth-run.sh` on slow boots. See
`docs/hardware/alioth-boot-image-size.md`. A RAM-boot plus host-staged model
option has been proposed (internal record).

### 1.1 USB CDC-ACM serial console (opt-in; exercised on hardware)

Stage 2 brings up the alioth DWC3 controller (`a600000.dwc3`) in USB device
mode as a CDC-ACM serial port, opt-in per boot with the bootarg
`bmllm.usb=acm` (default OFF; stage 1 and the QEMU path are unchanged). It
works on the phone with `bmllm.smmu=usb-bypass`: the Mac gets
`/dev/tty.usbmodem*` and receives the stage-2 console
(`docs/hardware/alioth-first-boot.md`, `benchmarks/results/alioth-baremetal/2026-12-16-usb-acm/`).

```sh
tools/alioth-bootimg.sh --dtb <your-alioth.dtb> \
  --cmdline 'bmllm.stage=2 bmllm.mode=infer bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=300'
```

The existing `--cmdline` support in the builder writes those `bmllm.*` tokens
into the Android boot image cmdline, where they appear in the DT
`/chosen/bootargs` the kernel sees. Use the same RAM-only `fastboot boot` as
below; never flash or erase.

What the code does when `bmllm.usb=acm` is present (implementation in
`platform/alioth/src/usb/`, `platform/alioth/src/boot.rs`; the serial console
path was exercised on the phone on 2026-12-16):

1. Stage 2 reserves a 32 KiB Normal-NC DMA pool (heap-excluded, 64 KiB
   aligned), maps the DWC3 core window `0xa600000..+0x100000` Device-nGnRE and
   the DMA pool Normal-NC, and brings the screen console up as before.
2. It **reuses ABL's clock/GDSC/HS-PHY/regulator state**: it never programs
   GCC clocks, GDSCs, RPMh, PMIC regulators, the HS PHY at `0x88e3000`, the
   SMMU or Qualcomm wrapper scratch registers. It only resets and initialises
   the DWC3 core itself (`DCTL.CSFTRST`, device mode, event ring, EP0 +
   notification interrupt IN + bulk OUT/IN, high-speed 512-byte bulk).
3. Before any controller write it prints the **handoff register dump** to the
   screen console (lines starting `BMLLM: usb-acm DWC3 handoff GSNPSID=...
   GCTL=... DCFG=... DCTL=... DSTS=...` plus `GUSB2PHYCFG`, `GHWPARAMS*`,
   `GTXFIFOSIZ0`, `GRXFIFOSIZ0`, `GEVNTCOUNT`, `DALEPENA`). This makes the
   first hardware boot diagnostic even if enumeration fails.
4. The device appears to the host as a CDC-ACM port with **test-only** VID/PID
   `0x1209:0x0001` (pid.codes test VID; not a production assignment), strings
   `baremetal.llm` / `BMLLM alioth CDC-ACM` / `alioth-acm-0001`, two
   interfaces (communication + data) with IAD, notification interrupt IN
   `0x81`, bulk OUT `0x02` and bulk IN `0x82` (512-byte HS packets). Line
   coding requests (`SET_LINE_CODING`/`GET_LINE_CODING`, default 115200 8N1)
   and `SET_CONTROL_LINE_STATE` are handled.
5. Every `uart::print` issued after the driver is active is mirrored
   non-blockingly into a 4 KiB **drop-oldest** TX ring. The controller is
   polled from console writes and from the 100 Hz timer tick (try-lock; no new
   IRQ wiring, no USB interrupt enabled). RX bytes from the host are queued in
   a 2 KiB ring and exposed by `platform_alioth::usb::read_byte() -> Option<u8>`
   (also re-exported as `platform_alioth::read_byte`); the TUI does not consume
   them yet.
6. Stage 2 waits **at most 10 s** for enumeration (`CONNECTDONE` plus
   `SET_CONFIGURATION(1)`). The wait ends early on success or a runtime fault;
   on timeout it prints a warning and continues into the inference mode with
   the driver still active and polled, so inference is not stalled
   indefinitely and a late-connected host can still enumerate. Hard init
   failures print a clear reason (`BMLLM: usb-acm: INIT FAILED: ...`) and
   continue without USB.

On the host, connect a USB-C **data** cable from the phone to the computer
(not a charge-only cable), then after the boot has started:

```sh
# macOS: list the modem-style serial node and open it at 115200
ls /dev/tty.usbmodem*
screen /dev/tty.usbmodemXXXX 115200

# Linux: the kernel cdc_acm driver creates /dev/ttyACM0 (or ttyACM1...)
ls /dev/ttyACM*
screen /dev/ttyACM0 115200
```

(`screen` exits with `Ctrl-A` then `k` or `Ctrl-A` then `\`.) On the host
`dmesg` (Linux) should show a new USB device with VID `1209`, PID `0001` and
the `cdc_acm` driver binding; macOS should list a new `usbmodem` device. The
serial stream starts with the stage-2 lines printed after the register dump
(`BMLLM: usb-acm: INIT OK ...`, the stage-2 boot summary, heap/GIC/timer/PSCI
lines), followed by whichever console output the selected mode
(`bmllm.mode=infer` or `tui`) prints. If the driver was not active in time
for a log line, or the terminal is opened only after boot, the 4 KiB
drop-oldest ring holds the most recent bytes; the register dump lines are
only on the screen because they are printed before mirroring starts.

If nothing appears on the host, check the screen first for the handoff register dump and the
`INIT FAILED`/fault reason:

* `GSNPSID=0xffffffff`/`0x00000000` (or `INIT FAILED: ... unsupported ID`) means
  ABL gated the controller clocks/PHY after all; bring-up requires
  GCC/GDSC/PHY work that is deliberately out of scope here — record it and
  stop instead of guessing.
* A valid `GSNPSID` but no host device after 10 s points at the DWC3 core
  init/events (check `DSTS`, `DALEPENA`, `GEVTNCOUNT` and whether the
  Qualcomm SMMU is translating DWC3 DMA); [`usb-dwc3.md`](hardware/usb-dwc3.md) §9 lists the
  diagnostic checklist.
* A host device with no serial output points at the bulk IN path (bulk
  `0x82`, 512-byte high-speed max packet, DTR/line coding, timer-tick
  polling).

The console path is committed as physical evidence (see the `usb-acm` results
directory above). Driver edge cases such as disconnect/overflow recovery are
HOST TESTED only; controller-specific behaviour still needs a physical window.

## 2. Pre-flight checklist

* Battery charge **> 50%**; do not run on a nearly empty battery.
* Android baseline already exported: the sanitized Phase 0 evidence in
  `docs/hardware/raw/` and the device inventory are committed. **No backups
  are needed for this procedure because nothing is written** to any
  partition, slot flag, or vbmeta; Android remains untouched.
* Confirm the phone is the alioth unit and note its bootloader state:
  * `adb devices` shows the device;
  * unlock/bootloader state is known (this unit is unlocked; do not lock or
    unlock the bootloader here);
  * active slot is `_a` and do **not** switch slots (`fastboot --set-active`
    is banned for this procedure);
  * no `flash`, `erase`, `format`, `update`, or `--set-active` command is in
    your shell history for this session.
* Verify the host sees the device while still in Android if desired:
  `adb shell getprop ro.product.device` (expected `alioth`).
* Build the image and record its SHA-256 for the log.

## 3. Exact RAM-only procedure

```sh
# Host: confirm device, extract its own DTB, build the image.
adb devices
adb exec-out su -c 'cat /sys/firmware/fdt' > alioth.dtb
tools/alioth-bootimg.sh --dtb alioth.dtb
shasum -a 256 target/alioth/bmllm-alioth-boot.img

# Reboot into the bootloader, identify it, and load into RAM only.
adb reboot bootloader
fastboot devices
fastboot getvar product        # expect: alioth
fastboot getvar current-slot   # read-only check; expect _a
fastboot boot target/alioth/bmllm-alioth-boot.img
```

`fastboot boot` transfers the image into RAM and jumps to it; it does not
write storage. Never substitute `fastboot flash boot ...`, `fastboot erase`,
`fastboot --set-active`, or any flashing script. If host `fastboot` prints
that it is "creating boot image", the supplied file was not recognized as an
Android boot image — stop instead of continuing.

Evidence that the bootloader actually jumped (rather than printing `OKAY`
and staying in fastboot, which one external alioth project observed) is a
**USB disconnect** shortly after `fastboot boot`. If USB does not disconnect
within ~10–20 s, treat it as a load failure and recover as below.

## 4. What success looks like on screen

The alioth kernel's **stage 1** runs first with the MMU off (Device-nGnRnE
accesses, so writes reach DRAM without cache maintenance) and paints the ABL
continuous-splash framebuffer at `0x9c00_0000` (1080x2400, stride 4320,
default format `Xrgb8888`; byte order **unverified**, alternate build feature
`fb-xbgr8888`). It never writes outside
`[0x9c000000, 0x9c000000+0x2300000)` and `[0xB0000000, +4 MiB)`, and touches
no GIC, timer interrupt, PSCI, secondary core, watchdog or other MMIO.

Success is the panel showing the BMLLM stage-1 diagnostic screen instead of
the Android/ABL splash:

* top line **`BMLLM ALIOTH STAGE 1`** (green), followed by
  `RAM-ONLY fastboot boot diagnostic screen (not a device capture)`;
* eight full-width horizontal colour bars labelled with their intended colour:
  **RED `#FF0000`, GREEN `#00FF00`, BLUE `#0000FF`, WHITE `#FFFFFF`,
  YELLOW `#FFFF00`, CYAN `#00FFFF`, MAGENTA `#FF00FF`, ORANGE `#FF8000`**.
  Each bar states its intended colour name, so channel order is visible
  either way: if the bar labelled RED looks blue (and BLUE looks red), the
  panel byte order is XBGR, not XRGB — record that in the photo;
* a facts text block: `CurrentEL`, `x0` (DTB pointer), `MIDR_EL1` with
  `impl`/`part` fields, `CNTFRQ_EL0`, DTB magic, parsed/board-match flags,
  DTB model and compatible strings, geometry source (verified alioth/kona
  DTB or built-in constants), panel geometry, the ramoops address, and
  "Holding in WFE loop; hold Power 10-15 s to reset."

The screen then holds in a `wfe` loop forever (no further actions). A
QEMU emulation of this exact stage-1 screen is committed at
`docs/screenshots/alioth-stage1-emulated.png` and is clearly captioned
**"QEMU emulation of alioth stage 1 — not a device capture"**; it verifies the
code path under emulation only, not the phone.

### Evidence to collect (first RAM-only boot)

1. Before boot, note the boot image SHA-256 printed by `tools/alioth-bootimg.sh`
   and the exact `fastboot boot` command used.
2. Confirm USB disconnects shortly after `fastboot boot` (evidence ABL jumped;
   `OKAY` without disconnect is a load failure).
3. **Take a clear photo of the phone screen** showing the header, all eight
   labelled colour bars (recording actual vs labelled colours for XRGB/XBGR),
   and the facts block including CurrentEL, x0, MIDR, CNTFRQ, DTB model/
   compatible and whether board match was true. This photo is the primary
   evidence; the phone's screen state has not been observed yet by anyone.
4. Hold **Power 10–15 s** to reset the phone (nothing was flashed), let
   Android boot normally, then collect the secondary evidence from Android's
   pstore/ramoops console:
   `adb shell su -c 'cat /sys/fs/pstore/*'`.
   Expected: lines starting `BMLLM alioth stage1:`, `BMLLM alioth stage1
   facts:` (CurrentEL/x0/MIDR/CNTFRQ), `BMLLM alioth stage1 dtb:`, `BMLLM
   alioth stage1 screen:` and `BMLLM alioth stage1 idle:`. This channel is
   speculative (see §6): an empty `/sys/fs/pstore` does **not** refute the
   screen evidence.
5. Do not rely on UART: alioth exposes no accessible UART without soldering.

**Verified on hardware (2026-12-16):** stage 1 entered at EL1 with the DTB in
x0, showed XRGB8888 output on the panel, and held without a watchdog reset;
stage 2 ran MMU/heap/GICv3/timer/inference, then SMP, opt-in EPSS clocks, USB
CDC-ACM and serial chat (`docs/hardware/alioth-first-boot.md`,
`benchmarks/results/alioth-baremetal/`). Opt-in touch
also worked that day (`docs/phase16/touch-support-matrix.md`). Ramoops recovery
across a reset is still unverified. Stage 2 remains opt-in (`bmllm.stage=2`)
and is not enabled in the default image.

## 5. Recovery

Nothing was written, so recovery is always a reboot back into the untouched
Android slot `_a`:

* The stage-1 screen intentionally stays in a WFE loop; it never exits on its
  own. To leave it, **hold Power 10–15 s** until the phone turns off/resets,
  then let it boot normally into Android. (If it is still in fastboot:
  `fastboot reboot`, or unplug and hold Power 10–15 s.)
* If a custom kernel hangs, the screen is black/unrecognisable, or USB does
  not come back: **hold Power 10–15 s** to force a reset, then power on
  normally. Do not wait for a watchdog or an automatic exit — stage 1 never
  writes the watchdog.
* Do not hold Volume-Down during recovery unless you intend to enter
  fastboot again. Never run `fastboot --set-active`, `erase`, or `flash` as a
  recovery step.
* If `fastboot boot` fails silently twice (no USB disconnect), stop and
  investigate; do not escalate to flashing.

## 6. Reading ramoops/pstore after reboot

`platform/alioth/src/ramoops.rs` opens the console log in the Linux
`persistent_ram` console format at `0xB000_0000` (console zone 2 MiB, header
`sig = 0x43474244` `"DBGC"`, `start = 0`, `size = len`, data at `+0x0c`),
matching Android's `ramoops` parameters (`mem_address=0xB0000000`,
`mem_size=4 MiB`, `console_size=2 MiB`, `pmsg_size=2 MiB`, `ecc=0`).
**It does not clear or reset Android's ramoops record**: `RamoopsLog::open`
reads the existing header and, when a valid `start=0` record is present,
preserves every old byte and appends the BMLLM lines after the existing size
(updating only the header/size). A wrapped (`start != 0`) old record is left
completely untouched (read-only, no append); a fresh zero-length header is
written only when no valid `DBGC` signature exists. This is the deliberate H-H7
choice: append-only inside the existing console record preserves Android's
old pstore data instead of zeroing the zone; it assumes the bootloader did not
already invalidate the record. After a reboot back into Android, ask the
pstore driver for the old console log:

```sh
adb shell su -c 'cat /sys/fs/pstore/*'
# or, to list first:
adb shell su -c 'ls -l /sys/fs/pstore/'
```

Expected content from the default stage-1 image includes the stage-1 lines
(`BMLLM alioth stage1:`, `BMLLM alioth stage1 facts:` with CurrentEL/x0/MIDR/
CNTFRQ, `BMLLM alioth stage1 dtb:`, `BMLLM alioth stage1 screen:`,
`BMLLM alioth stage1 idle:`). The older board-init lines (`BMLLM alioth board
init`, `BMLLM alioth WDT`, `BMLLM alioth thermal/freq`, `BMLLM alioth:
ramoops`, one recording `pet_written=false`) come from
`platform/alioth::board::init`, which is compiled but is not called by stage 1
or by the current opt-in stage-2 bring-up, so do not expect them. If `/sys/fs/pstore` is empty, the region
was likely cleared or not preserved by the reset path; the Phase 0 audit
notes that SteamOS observed empty pstore after three reset types on alioth
(XBL DDR training can wipe `0xB0000000` on non-Android reset paths), so
ramoops persistence is **unverified and speculative**. It is a secondary
debug channel, not the primary evidence.

## 7. APSS watchdog handling

`platform/alioth/src/watchdog.rs` describes the APSS watchdog at
`0x17c1_0000` (`RST 0x04`, `EN 0x08`, `STS 0x0c`, `BARK 0x10`, `BITE 0x14`
from the hardware audit). The legacy `board::init` path only reads
`EN/STS/BARK/BITE`; the production stage-2 failsafe is opted in per boot with
`bmllm.wdt=on` (`platform/alioth/src/failsafe.rs`), which programs the
watchdog and pets it at 100 Hz while IRQs run. `bmllm.failsafe=reset` and
`bmllm.deadline=<s>` are separate opt-ins. The reset/loop/hang drills below
were verified on the phone; default boots still write no watchdog register.
The Qualcomm hypervisor "Haven" virtual watchdog is not armed by this kernel.

Phase 16 audit F16-04 notes that `bmllm.failsafe=reset`, `bmllm.deadline=` and
`bmllm.wdt=on` all default to off, and that a returned PSCI SYSTEM_RESET parks
in `wfe`. Those defaults are deliberately unchanged: enabling WDT writes by
default is an unverified hardware write, and default reset-on-fatal would turn
diagnostic panics into reboot loops. Unattended runs must still pass the three
bootargs explicitly (see the table below). Phase 16 also replaced the safety
print calls on the timer-IRQ reset paths with non-blocking try-lock output so
they cannot deadlock on a console lock held by the interrupted frame
(F16-03).

## 8. Verified and still-unverified assumptions

Verified on the phone (committed in `docs/hardware/alioth-first-boot.md` and
`benchmarks/results/alioth-baremetal/`): EL1 entry, `x0` DTB at
`0xafdff000` with board match true, XRGB8888 panel output, stage-2
MMU/heap/GICv3/timer/inference, SMP secondaries (`bmllm.smp=on`), opt-in
EPSS frequency requests, USB CDC-ACM with `bmllm.smmu=usb-bypass`, and
bare-metal serial chat. The failsafe reset/loop/hang drills below returned to
Android unaided.

Still **unverified or blocked** on physical alioth:

* ramoops/pstore persistence across reset: the manual Power-hold reset is a
  cold boot and `/sys/fs/pstore` was empty; whether Android's pstore exposes
  the `DBGC` console record remains unverified;
* hardware UFS: `bmllm.ufs=probe` performs four read-only UFSHCI loads from
  `0x01d84000` (owner-approved window required). No UFS driver, DMA route or
  partition policy exists; alioth has no storage write path
  (`docs/phase17/storage-ufs.md`);
* per-core CPU feature validation (features are decoded on the boot core),
  same-core IRQ console logging during failsafe, and the real time from a
  TSENS fault to cancellation (`docs/phase16/thermal-safety.md`).

## Unattended alioth test runs (no button presses)

Build the image with the USB console and the failsafe bootargs, then let
`tools/alioth-run.sh` drive the phone. The builder refuses a stage-2 image
without all three failsafe bootargs unless `--no-failsafe` is given:

```sh
tools/alioth-bootimg.sh --dtb target/alioth/alioth.dtb --out target/alioth/run.img \
  --cmdline 'bmllm.stage=2 bmllm.mode=infer bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=300'
tools/alioth-run.sh target/alioth/run.img            # boot, log serial, return to Android
tools/alioth-run.sh target/alioth/run.img --hold     # leave the kernel holding the screen
```

| Bootarg | Effect |
|--|--|
| `bmllm.usb=acm bmllm.smmu=usb-bypass` | USB CDC-ACM console (`/dev/tty.usbmodem*`); the SMMU identity path is required or the first USB DMA resets the SoC |
| `bmllm.failsafe=reset` | panic / unexpected exception: report, 3 s, PSCI SYSTEM_RESET |
| `bmllm.deadline=<s>` | reset if the run has not reached its final hold in time (infinite loops) |
| `bmllm.wdt=on` | APSS watchdog, bite 13 s, petted at 100 Hz (IRQ-masked hangs) |
| `bmllm.kv=f32\|f16\|q8_0` | K/V cache in 32, 16 (default) or 8 bits; see `docs/phase30/KERNELS.md` |
| `bmllm.gpu_auto=off` | with `bmllm.gpu=infer`: give the model to the GPU even where the CPU is expected to be faster; see `docs/phase32/AUTO-PLACE.md` |
| `bmllm.idle=off` | the main core no longer rests after 500 ms without work (it does by default); see `docs/phase35/IDLE-SCREEN-PROFILES.md` |
| `bmllm.api=on` | the OpenAI-compatible API is on from the start; see `docs/API.md` |
| `bmllm.api_key=<sha256>`, `bmllm.api_wifi_key=<sha256>` | the API's key over the cable (and the API is on), and over Wi-Fi; see `docs/API.md` |
| `bmllm.battery=on` | reads the battery every 5 s, never writes to it; see `docs/phase35/BATTERY.md` |
| `bmllm.prompt=fox\|long\|longer` | the prompt of `bmllm.mode=infer`: 10, 250 or 1,750 tokens |

After a run the kernel holds and accepts `reboot` over serial (PSCI
SYSTEM_RESET → Android); `reboot bootloader` also lands in Android on this
unit (ABL ignores the IMEM reason), so the tool uses `adb reboot bootloader`.
Drills verified on the phone 2026-12-16 (`bmllm.mode=test-panic|test-loop|test-hang`):
all three came back to Android unaided (t+36 s / t+53 s / t+67 s). Only a
failure before stage-2 failsafe setup (stage 1, MMU, DT parse) still needs a
Power hold.

For fixed CPU `infer` and `soak` workloads, [Phase 58](PERFORMANCE.md#phase-58-on-alioth) adds `bmllm.fit=on` to size the session from the encoded prompt and generation limit. This setting leaves CPU clocks, worker placement and thermal policy unchanged.

Performance bootargs: `bmllm.smp=on` (all 8 cores) and `bmllm.cpufreq=max`
(EPSS top LUT row per cluster, opt-in and fail-closed: a plausible TSENS
reading below 75 C is required; it steps down at 85 C, back up below 75 C,
and resets at 100 C). `bmllm.cpufreq=probe` only reports the LUTs,
requested/running clocks and CPU temperature. `bmllm.mode=soak
bmllm.soak=<s>` repeats inference for sustained-load/thermal checks and
requires a validated sensor (set `bmllm.deadline` above the soak time and
`ALIOTH_RUN_CAPTURE_S` for `tools/alioth-run.sh` when soaking longer than
~150 s). Every infer/chat/bench/soak/TUI run uses the shared fail-closed
`ThermalGuard` (`kernel/src/thermal.rs`); QEMU scripts pass
`bmllm.thermal=allow-nosensor` explicitly.

`bmllm.memclk=1804|2092` (opt-in, default off) asks for the DDR rate in
MHz plus the top LLCC rate. Without it the memory stays at the boot loader's
request, which limits decode of larger models. It needs
`bmllm.cpufreq=max|<index>`, because it is refused unless that thermal guard
is running with a cool sensor. Faster memory adds heat: on a POCO F3,
`cpufreq=max` with a 64-token Qwen3.5 run hit the thermal guard, while
`bmllm.cpufreq=10 bmllm.memclk=2092` ran cooler and faster than
`cpufreq=max` alone. Neither setting is proven for long runs: soak tests,
with or without `memclk`, stopped within seconds on the guard's rapid-rise
rule. `bmllm.ramp=on` (opt-in, with `bmllm.cpufreq=max|<index>`) avoids that:
each run starts at the lowest clock and speeds up only while the temperature
rises slowly, at the cost of slower first seconds. It never raises a limit.
`bmllm.brake=on` (opt-in) slows to the lowest clock before a rapid-rise stop,
and `bmllm.governor=on` also caps the clock by workload; see
`docs/phase25/THERMAL.md`.
`bmllm.mode=memprobe` measures memory bandwidth and
latency with the same code as `bmllm membench` on Android or the host.

### Chat with the phone (bare metal)

```sh
BMLLM_MODEL_PATH=models/smollm2-135m-instruct-q4_0.gguf tools/alioth-bootimg.sh \
  --dtb target/alioth/alioth.dtb --out target/alioth/chat.img --cmdline \
  'bmllm.stage=2 bmllm.mode=chat bmllm.smp=on bmllm.cpufreq=max bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=150'
tools/alioth-run.sh target/alioth/chat.img --hold   # boots, stops at "CHAT ready"
tools/alioth-chat.py                                # type; Ctrl-] quits
```

The model must carry a chat template (`smollm2-135m-instruct`, from
`tools/models/fetch.sh`). Options: `bmllm.temp=<f>` (default 0.2, 0 =
greedy), `bmllm.ctx=<tokens>` (default 2048), `bmllm.reply=<tokens>` (default
256). In the chat, `/reset` clears the conversation and `reboot` returns the
phone to Android. `tools/alioth-chat.py --say MSG [--say MSG ...] --log F`
runs a scripted conversation. The same mode works in QEMU over the PL011
(`-nographic`, `-append bmllm.mode=chat`).

Core placement (alioth, with `bmllm.smp=on`): the main program moves from
the boot core 0 (Cortex-A55) to the Prime core 7 (Cortex-A77) and parallel
work uses cores 4-7 only; this nearly doubles decode speed. Override with
`bmllm.main=<core>` (`0` = stay on the boot core) and `bmllm.pool=<hex core
mask>` (`ff` = all cores). `bmllm.mode=perfprobe` prints per-core busy/wait
time, dispatch cost, memory bandwidth and attention cost.
