# Storage behind the browser page, WebDAV and the USB disk

`crates/file-share`. Tested on a Mac only; nothing here has run on a phone.
Nothing here can reach UFS: a volume is memory, or a FAT volume on a block
device that the caller hands over.

## Parts

| Part | What it is |
|---|---|
| `ram::RamVolume` | a tree of files in memory, with a byte budget |
| `ram::Pin` | a file's bytes in one piece, 64-byte aligned, unchanged while held |
| `disk::RamDisk` | a zeroed block device on the heap, 512-byte blocks, in 1 MiB pieces |
| `disk::format` | an empty FAT32 volume filling a device |
| `disk::DiskVolume` | `Volume` over `fs-mount`; the long-name calls are in `fs-fat32` (`long.rs`) |
| `check` | whether a returned FAT32 volume is whole; reads only |
| `Owner` | who has the USB disk; itself a `Volume` |
| `sha256` | fed as the bytes of an upload arrive |

## For the caller

- Call `expire(now_ms, idle_ms)` (on `RamVolume` and `Owner`) often: a write is
  timed from the first call that sees it, since `write_at` carries no clock.
- A second writer of one path is `Busy`. After a lost connection, find the write
  in `writes()` and go on at `written`, or `abort` it.
- A wrong SHA-256 at `commit` drops the write. Every other failed commit keeps it.
- ETag versions come from one counter, so they never repeat within a boot.
- USB hand-over: `prepare_export` (optional), `export(abort_writes)` gives the
  `Medium` for `usb::disk_attach`; `import(medium, clean)` takes back what
  `usb::disk_detach` returns. `clean` means the computer ejected the disk, or
  synchronised after its last write.
- Repair: `export_for_repair()` gives a read-only or recovery-required disk to
  the computer, only when a person asks. `import` judges it as always.

## Limits

| | RAM | Disk |
|---|---|---|
| Names | any that `check_path` takes; case matters; no Unicode normalising | what FAT allows; simple case folding; no Unicode normalising |
| Depth, name, path | 16, 255 bytes, 1024 bytes | the same |
| Entries | `Limits::max_entries` (4096) | the filesystem's |
| Open writes | `Limits::max_writes` (8) | 4 |
| Largest file | the budget | 4 GiB - 1 |
| Rename, move, replace, remove a tree | yes | yes on FAT32 |
| Disk size | - | FAT32: 34 MiB to 2 TiB with 512-byte blocks |
| exFAT | - | read only, ASCII names only, never made, never passes `check` |

### Names on the disk

- Long names are read and written as UTF-16, surrogate pairs included. A long
  name with a wrong checksum or order is dropped and the short name shown.
- Refused as `BadPath`: a trailing dot or space, control characters,
  `"*<>?|:\/` and U+FFFF. A file is also found by its short name.
- Case is ignored by one-character-to-one Unicode mapping (ASCII, Latin-1 and
  Extended, Greek, Cyrillic). **Not covered:** foldings into several characters
  (`ß` is not `SS`), the Turkish dotted and dotless `i`, and normalisation: a
  composed `é` and a decomposed one are two names.
- **A name over 255 UTF-8 bytes is listed but refused.** FAT allows 255 UTF-16
  units, which can be 765 bytes; `check_path` stops at 255, so such a file
  cannot be opened, renamed or removed by its long name from here.
- **macOS `._` companions are ordinary files here.** Renaming, moving or
  removing a file leaves its `._` companion where it was.
- The `FileStore` side of `fs-fat32` (chats, model store) is as before: it
  shows only ASCII letters, digits, `.` `_` `-`.

### Changes and power cuts

Every change is made between the dirty and the clean mark, and the mark stays
while a file is being written. A new or replacing file appears with one entry
write at `commit`, so a replaced file is whole until then. A cut leaves the old
state, the new one, or one of them plus lost clusters; `check` notices the dirty
mark and the next writable mount frees the clusters.

A rename whose two entries are in one sector is one write. Otherwise the new
entry is written first with a reserved bit set (bit 0 of the NT flags byte),
then the old one deleted and the bit cleared. A cut can leave both names on one
chain; the next writable mount drops the old one. Until then a computer's repair
tool would see a cross-link. **An empty file has no chain to match, so it may
keep both names.**

FAT16 is not made: `fs-fat32` cannot mount it. There is no partition table:
`fs-mount` reads a volume at block 0, and macOS takes such a disk. A computer
that repartitions it leaves a disk that can only be reformatted.

## Memory

`RamVolume` charges to its budget: every file's and write's allocated bytes
(not just their length), and `size_of` an entry plus its name for every entry and
open write. Not charged: the path string and hash state of an open write (at
most `max_writes` of them), spare room in directory lists, and the allocator's
own overhead. Leave the heap a margin above the budget.

A known size is one allocation at `create`, 63 bytes longer for alignment. An
unknown size grows in 1 MiB chunks, so growing never needs two copies. `pin`
joins chunks into one allocation: that once it needs the file's size again, both
of budget and of heap. Senders should give the size.

`DiskVolume` writes each piece straight to free clusters and holds one sector of
it, so an upload needs no heap of its size. Each mount also holds a 32 KiB FAT
cache, and `check` needs one bit per cluster plus 48 KiB.

Every allocation whose size comes from outside can fail, as `Full`. The small
ones (an `Arc` header, a returned `Entry`'s name, the disk's version map) cannot.

## Who has the disk

```text
           attach                prepare_export            export
Offline ──────────► LocalReadWrite ⇄ ExportPreparing ─────────────► HostOwned
   ▲      (check)      ▲    ▲         (cancel_export)                  │ import
   │ detach            │    └──────────── ImportValidating ◄───────────┘
   │ (not while        │ reformat          │ damage, or not ejected
   │  exported)        │                   ▼
   └──────────    LocalReadOnly ◄──── RecoveryRequired
                             accept
```

The medium is inside the mounted filesystem, in the owner's hand, or with the
USB driver, which got it by value: two writers cannot be written.

`RecoveryRequired` and `LocalReadOnly` mount read-only, so the filesystem's own
repair never runs on a suspect disk. A disk that will not mount stays in
`RecoveryRequired`; `accept` says `Corrupt`, and only `reformat` or
`export_for_repair` moves on.

`check` refuses: an unexpected boot sector or geometry, a differing backup boot
sector, either dirty mark, differing FATs, a chain that leaves the volume, loops
or shares a cluster, a file whose chain does not fit its size, a directory whose
`.` or `..` is wrong, and clusters no file has. It is stricter than a repair
tool. A disk that macOS wrote and ejected passes (below). **Not tested: Windows,
and a disk written over USB from the phone.**

## Checked on this Mac

`cargo test -p file-share -p fs-fat32 -p fs-mount`, on 2026-12-24:

- `disk::tests::power` cuts the power after every block of a finished write,
  mkdir, removal and rename, and again during the repair.
- `disk::tests::random` runs random operations against a model with names from
  several alphabets.
- `images_for_fsck` (with `FILE_SHARE_IMAGES=<dir>`): `fsck_msdos -n` accepted an
  empty, a used 40 MiB and a used 300 MiB image, noting only that `fs-fat32`
  leaves the FSInfo free count unset.
- `an_image_that_macos_wrote` (with `FILE_SHARE_MAC_IMAGE=<file>`): an image
  file mounted with `hdiutil`, given spaces, emoji, NFD names and `._` files and
  detached, passed `check` and listed them all. After changes made here
  `fsck_msdos -n` accepted it and macOS mounted it read-only.

The fuzz target `fat32_mount` builds and ran for a minute without a failure,
but from an empty corpus it did not get past the boot sector, so it says
nothing about recovery of damaged volumes.

## A persistent volume later (design only)

Keeping files on the phone would need, in this order:

1. A written decision to allow any UFS write at all; today it is read-only.
2. A partition made for this and nothing else, found by a unique GUID and a
   marker of our own, never by number. The block device given out must be a
   window that cannot address a block outside it.
3. A UFS write path with flush and cache barriers, proven on a sacrificial range.
4. A filesystem that survives power loss. `fs-fat32` publishes a file safely but
   repairs itself by rewriting the FAT. The `persist` crate's journalled store
   is the other candidate.
5. Encryption or an explicit choice against it, since the files outlive the boot.

`Owner`, `check` and `Volume` take any `BlockDevice`, so they would not change.
