# The USB device

Driver: `platform/alioth/src/usb/`. Protocol: `crates/usb-acm`. **Nothing about the disk has run on a phone.**

## Layouts

Chosen at boot with `bmllm.usb=acm`, plus `bmllm.net=usb` and `bmllm.msc=off|ram|readonly` (the last one wins).
All descriptors come from `Descriptors::config`. With the disk off, the bytes are those of main (tested).

| Layout | bcdDevice | Interfaces | Disk interface | Configuration length |
|---|---|---|---|---|
| serial | 0x0100 | 0, 1 | none | 75 |
| serial + network | 0x0200 | 0 to 3 | none | 154 |
| serial + disk | 0x0300 | 0 to 2 | 2 | 98 |
| serial + network + disk | 0x0400 | 0 to 4 | 4 | 177 |

The disk is one interface (class 8, subclass 6 SCSI, protocol 0x50 bulk-only) after the others, one LUN.

## Endpoints

| Address | Physical | TX FIFO | Type | Use |
|---|---|---|---|---|
| 0x00 / 0x80 | 0 / 1 | 0 | control | EP0 |
| 0x81 | 3 | 1 | interrupt | serial notices (never sent) |
| 0x02 / 0x82 | 4 / 5 | 2 | bulk | serial data |
| 0x03 / 0x83 | 6 / 7 | 3 | bulk | network data |
| 0x84 | 9 | 4 | interrupt | network notices |
| 0x05 / 0x85 | 10 / 11 | 5 | bulk | disk |

## DMA memory

Reserved out of the heap before it is built, mapped Normal-NC. 32 KiB without the disk, 160 KiB with
`bmllm.msc=ram|readonly` (`usb::dma_pool_size`). The compiler checks that no two regions overlap
(`REGIONS` in `dwc3.rs`).

| Offset | Length | Use |
|---|---|---|
| 0x00000 | 4 KiB | event ring |
| 0x01000 | 12 x 64 B | one TRB for each physical endpoint |
| 0x02000 | 4 KiB | EP0 OUT and SETUP |
| 0x03000 | 2 KiB | EP0 IN |
| 0x03800 | 2 KiB | network notice |
| 0x04000 | 4 KiB | network OUT |
| 0x05000 | 4 KiB | network IN |
| 0x06000 | 4 KiB | serial OUT |
| 0x07000 | 4 KiB | serial IN |
| 0x08000 | 64 KiB | disk OUT |
| 0x18000 | 64 KiB | disk IN |

## The disk

`usb_acm::msc::Bot` decides; the driver moves one transfer at a time, one TRB of up to 64 KiB. OUT lengths are
rounded up to whole packets, and what came is the armed length less the TRB's residual. The driver adds no
zero-length packet: a short answer that fills whole packets has to be ended by the `Bot` (stall, or `Send { len: 0 }`).

The `Bot` moves on only when a transfer completes, so a failed start repeats the same action and loses nothing.
A failed transfer (bus error or TRB status) stalls that endpoint and resets the `Bot`, so the computer runs its
reset recovery instead of taking data twice.

The kernel gives and takes the medium with `usb::disk_attach`, `disk_detach` and `disk_events`; `usb::has_disk`
says whether the drive exists. No call allocates or frees under the driver's lock: a refused box is dropped in
`disk_attach` after unlocking, and a detached one belongs to the caller. `disk_detach(false)` gives `None` from the
command block until its status is sent; `disk_detach(true)` breaks the command off, for when the cable is out.

**The medium is called from `poll`, which also runs in the timer interrupt.** Its reads, writes and flush must not
allocate, free, lock, wait or print.

## What each event does

| Event | Disk transfers | Halts, toggles | `Bot` | Serial and network |
|---|---|---|---|---|
| Bus reset, disconnect | ended | cleared | `bus_reset` | as before |
| SET_CONFIGURATION | ended | cleared | `bus_reset` | as before |
| SET_INTERFACE (disk) | ended | cleared | `reset`, `halt_cleared` twice | untouched |
| Bulk-Only Reset | ended | **kept** | `reset` | untouched |
| CLEAR_FEATURE(HALT) | that one ended | that one cleared | `halt_cleared` | untouched |
| Detach (link command, or repair) | ended | cleared | `bus_reset` | as before |

A transfer that had completed when its halt is cleared is counted first. GET_MAX_LUN answers 0. GET_STATUS tells
a disk endpoint's halt. The medium stays in the drive through all of these.

`care` and `Repair`: a transfer that does not start three times in a row detaches the whole device, disk included.
The repair of stuck serial output restarts only the serial endpoints: restarting a disk transfer half way would send
data twice, and the computer has its own time-outs and resets for the disk.

## A disk that was not ejected

macOS keeps its mount when the phone takes the disk, and does not drop it for "medium may have changed"
(sense 6/28h). Seen on the phone on 2026-12-24: the phone emptied the disk and gave it back, and the Mac wrote its
old file table over the new one. So `Files` remembers a disk taken without an eject. Before the computer gets it
again, the phone answers the page, leaves the bus for a second (`usb::reconnect`), and puts the medium in the drive
while it is away. The Mac then mounts what is really there. An ejected disk is given without this.

## Work per `poll`

At most 64 events and one disk transfer finished and one started (at most 64 KiB copied each way, by the `Bot`
and the medium). Serial is served first, then network, then disk. A command needs about three polls (command,
data, status). If only the 100 Hz timer polls, that is about 2 MB/s at most: arithmetic, not a measurement.

## Resources and fallback

At start the driver reads `GHWPARAMS0/3` and `GTXFIFOSIZ0..5` and prints them. The disk interface is left out,
with the reason, if there are fewer than 12 endpoints, fewer than 6 IN endpoints, TX FIFO 5 holds less than one
512-byte packet, or the pool is too small. **No FIFO size is written**: the values are the bootloader's, and
nothing read so far shows that they are too small. If the log shows that, sizing FIFOs is the next step, not
before.

## No USB 3

High speed (480 Mbit/s) is all this driver can do. `bring_up` writes `DCFG` speed 0 (`DCFG_HIGHSPEED`); only the
high-speed PHY that the bootloader left on is used; the SuperSpeed PHY is never initialised (the single write to
`QSCRATCH_SS_PHY_CTRL` sets `SS_LANE0_PWR_PRESENT` and nothing else); and `handle_connect_done` rejects any
connect speed in `DSTS` other than high or full.

## What only the phone can show

Boot with `bmllm.usb=acm bmllm.msc=ram` (then with `bmllm.net=usb` too) and look for:

1. `BMLLM: alioth dma-pool base=0x... size=0x28000` (0x8000 without the disk).
2. `BMLLM: usb endpoints=N in=M fifo_word_bits=W GTXFIFOSIZ0..5=[...]`. Expect N >= 12 and M >= 6. The low 15 bits
   of the sixth value times W/8 must be at least 512.
3. No `BMLLM: usb-msc: no disk interface:` line. If there is one, it says why.
4. `BMLLM: usb configured by the host: high-speed, bulk packet 512`. It is printed when the console next reads
   input, so it can come late.
5. No `BMLLM: usb-acm link ... fault=Some(...)`. `CommandStatus { ep: 10 or 11, .. }` or `CommandTimeout` points at
   the disk's endpoint set-up.
6. On the computer: the drive appears with the right size; a large file copied there and back compares equal;
   eject, unplug and replug work; the serial console and the web page stay usable during the copy.

Also unproven:

- **Unplugging.** The driver tells the controller that VBUS is always present, so pulling the cable may give no
  disconnect event. A command cut off then stays open until the next bus reset or a forced detach.
- The serial number (`alioth-acm-0001`) is not the 12 hexadecimal digits that bulk-only transport asks for. It
  is unchanged to keep main's descriptors; a computer may or may not care.
- Stall and halt-clear behaviour of the controller on these endpoints.
