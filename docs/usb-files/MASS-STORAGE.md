# The USB disk's protocol

`usb_acm::msc` (`crates/usb-acm/src/msc/`) is Bulk-Only Transport 1.0 and the SCSI commands of one removable disk,
on any `block_device::BlockDevice`. It has no hardware, allocation or `unsafe`.

**Tested on the Mac only** (`cargo test -p usb-acm`), against a simulated computer. No real computer and no phone
has talked to it.

**A USB disk has no password.** Whoever holds the cable can read everything on it and, unless it is read-only,
change or erase it. The access code of the web page does not apply here.

## Supported

| Command | Notes |
|---|---|
| TEST UNIT READY, REQUEST SENSE | fixed-format sense only |
| INQUIRY | standard data (removable, SPC-2); VPD pages 00, 80, 83 |
| READ CAPACITY (10), (16) | (10) answers `FFFFFFFF` for a disk over 2^32 blocks, which sends the computer to (16) |
| READ FORMAT CAPACITIES | one descriptor |
| READ, WRITE (10), (12), (16) | 64-bit addresses; FUA flushes |
| VERIFY (10), (16) | range check only; BYTCHK is refused |
| MODE SENSE (6), (10) | write-protect bit; caching page (8) and all pages (3F) |
| START STOP UNIT | eject, load, stop |
| PREVENT ALLOW MEDIUM REMOVAL | a locked disk cannot be ejected |
| SYNCHRONIZE CACHE (10), (16) | calls `flush` for the whole disk |
| REPORT LUNS | LUN 0 |

The caching page says "write cache enabled" for a writable disk: `BlockDevice` only promises that a write lasts
after `flush`, so the computer should ask for one.

## Errors (key/code/qualifier)

| Sense | When |
|---|---|
| 02/3A/00 | no disk lent, ejected, no blocks, or a block size other than 512, 1024, 2048, 4096 |
| 03/11/00, 03/0C/00 | the device failed a read; a write or a flush |
| 05/20/00 | a command not in the table, MODE SELECT included |
| 05/24/00 | a wrong field or a command block that is too short |
| 05/21/00 | a range past the end |
| 05/39/00, 05/53/02 | saved mode pages; eject while removal is prevented |
| 06/28/00 | once, after `medium_changed` (not by INQUIRY or REPORT LUNS; REQUEST SENSE returns it) |
| 07/27/00 | write to a read-only disk (the device's flag or `Config::read_only`) |
| 0B/4B/00 | the computer sent less than the command needs |

## State machine

```text
        ┌────────────────────────── sent ◄───────────────────────────┐
        ▼                                                            │
     Command ──CBW──► DataIn ──all sent──┬───────────────────────► Status
        │       │                        └─► StallIn  ──halt cleared─┘
        │       ├───► DataOut ──all in───┬───────────────────────► Status
        │       │                        └─► StallOut ──halt cleared─┘
        │       └───► Status, StallIn or StallOut (no data to move)
        └──bad CBW──► Broken: both endpoints halted until reset
```

`reset` (Bulk-Only Mass Storage Reset) and `bus_reset` return to `Command` from anywhere.

The thirteen cases of section 6.7:

| Case | Computer / disk | What happens | CSW |
|---|---|---|---|
| 1 | no data / none | status | 0 |
| 2, 3 | no data / in, out | status | 2 |
| 4 | in / none | halt IN | 0 or 1 |
| 5 | in / less | data, halt IN if it ends on a 64-byte boundary | 0 |
| 6 | in / same | data | 0 |
| 7 | in / more | as much as the computer asked for | 2 |
| 8 | in / out | halt IN | 2 |
| 9 | out / none | halt OUT | 0 or 1 |
| 10 | out / in | halt OUT | 2 |
| 11 | out / less | write, halt OUT | 0 |
| 12 | out / same | write | 0 |
| 13 | out / more | halt OUT, nothing is written | 2 |

The residue is the computer's length less the bytes sent, or written. A data stage that ends in a short packet (a length that is not a multiple of 64) is not followed by a halt: the short packet has ended it.

## For the driver

- Loop on `next`; report `received` or `sent`. The same action comes back until then. The bytes of a `Send` are
  put into the buffer once, so nothing else may write to it before `sent`.
- `received` with fewer bytes than asked for means a short packet ended the transfer. Never report a part of a
  transfer that is still running.
- `Stall` comes back until `halt_cleared`: halt the endpoint once, not on every look.
- Call `halt_cleared` for CLEAR_FEATURE on either disk endpoint, `reset` for the class reset, `bus_reset` for a bus
  reset or a new configuration. A class reset does not clear a halt by itself.
- GET MAX LUN (0) is the control pipe's work, not this module's.
- Take the disk away only when `between_commands()` is true.
- Call `medium_changed` when a disk is given again after an eject, or is another one.

## How a computer sees an eject

"Eject" sends PREVENT ALLOW (allow) and START STOP UNIT with `LOEJ=1, START=0`. The disk is flushed, `events()`
reports `ejected` and `synchronised`, and from then on every command that needs the medium answers 02/3A/00: the
drive stays, empty. A load command from the computer does not bring the medium back, and neither does a bus reset;
only `medium_changed` does.

Unmounting without ejecting, or pulling the cable, sends none of this. `synchronised` then only says that the
computer asked for a flush at some time, not that it has finished writing.

## Limits

- One LUN, one command at a time. No UAS, no MODE SELECT, no UNMAP, no protection information.
- Block sizes 512 to 4096 bytes; the transfer buffer 512 bytes to 64 KiB (more is used if `max_transfer` allows).
  A buffer smaller than a block works through a block held in `Bot`, which is why `Bot` is about 4 KiB.
- A write that fails or is cut off leaves the blocks already written; there is no rollback. A block that arrived
  only in part is not written.
- A reset in the middle of a write keeps the blocks written so far.

## Tests

- `tests/msc.rs`: `case_01_hn_dn` to `case_13_ho_lt_do`, every command, reset in every phase, eject, medium change,
  device errors, short packets, buffer and block sizes, a 10 TiB disk that makes up its contents.
- `tests/msc_random.rs`: 220 000 random commands with wrong lengths and directions, short packets, resets and
  buffer sizes, against a plain array; and 200 000 random command wrappers, which must not panic.
