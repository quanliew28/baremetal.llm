# exFAT: what reads, what writes, and how it was checked

Phase 31 (31.1, 31.3). Writing is new: VERIFIED ON HOST and in QEMU. No write
path has run on the phone, and nothing writes to the phone's own storage.

## Storage readiness (2026-12-25)

| Part | State | Evidence |
|---|---|---|
| `block-device` trait, `MemBlockDevice`, `PowerCut` | VERIFIED ON HOST | unit tests |
| exFAT read (`fs-exfat::ExFat`) on the phone's DSU image | hardware-tested, read-only | `STORAGE fs=exfat source=dsu` in the phase 27 boot logs, before this work's up-case change |
| exFAT read in QEMU (virtio-blk) | VERIFIED IN EMULATION | `tools/qemu-exfat-model.sh`, re-run with the new reader |
| exFAT write (`ExFatRw`) | VERIFIED ON HOST and IN EMULATION | tests below, macOS `fsck_exfat`, `tools/qemu-tui-persist.sh` |
| FAT32 read and write (`fs-fat32`), QEMU disk and the RAM USB disk | VERIFIED IN EMULATION and on device (RAM disk) | `tools/qemu-disk.sh`, `docs/usb-files/PHONE.md`; not re-run here |
| UFS driver (`drivers/sm8250`) | read-only; no write command exists | `docs/phase23.1/review-e.md` |
| Persisted records (`persist`) on an exFAT image | VERIFIED ON HOST | `crates/persist/tests/on_image.rs` |
| Persisted records on exFAT across a QEMU reboot and kill | VERIFIED IN EMULATION | `tools/qemu-tui-persist.sh` (PERSISTENCE.md) |
| Persistent storage on the phone (31.4 C) | NOT IMPLEMENTED | needs an approved region and a UFS write path |

## Use

- `ExFat::mount` is unchanged: read-only. No code reachable from it calls
  `write_blocks`; writing lives in a separate type.
- `ExFatRw::mount` (or `fs_mount::mount_writable`) asks for writing. It refuses
  a read-only device, VolumeDirty, MediaFailure, two FATs, a bad main boot
  region, a missing up-case table or bitmap, and whatever a walk of every
  directory and chain finds wrong: shared clusters, a used cluster marked free,
  bad or over-long chains, two sets for one file. Lost clusters are allowed.
- `ExFatRw::recover` is the explicit repair (RECOVERY.md).

Operations: `write_from` (replace a whole file), `create`, `write_at`,
`truncate`, `rename`, `remove`/`remove_file`, `create_dir`, `create_path`,
`remove_dir` (empty only), `read_path_at`, `check`, and `FileStore`.
Inherent methods take names of any script; `FileStore` methods keep the frozen
ASCII rule. `storage-api` is unchanged, so "already exists" and "not empty"
are reported as `BadPath`, and a dirty volume as `Corrupt`.

## Order of writes

VolumeDirty, flush. New data, then bitmap and FAT, flush; a chain that grows
gets its new entries flushed before the old tail points to them. The entry set,
flush. Only then are old clusters freed; flush; VolumeDirty cleared.

Entry sets made here lie in one sector (names up to 210 UTF-16 units), so
create, replace, truncate, remove and append change one sector.

## Bounds

4 MiB per directory, 32 levels of path, 2^20 entry sets per check, 8 MiB of
bitmap (held in memory: 64 M clusters), chains bounded by the cluster count.

## Limits

- One FAT only (no TexFAT). 512 to 4096 byte sectors; tested with 512.
- A foreign name longer than one sector of entries can be read and removed,
  not rewritten (`Unsupported`). ExFatRw makes no name over 210 units.
- Timestamps are 1980-01-01: there is no clock.
- Every mount walks the whole volume: cheap for a few hundred files. Keep the
  mount; do not mount for each operation on a large volume.
- File data is not checksummed by exFAT.

## Found in the reader

The up-case table that macOS writes is compressed (`FFFF n`). The reader used
it as if it were not, so a name with a character from about U+0587 to U+0B65
(Devanagari, Bengali and others) failed the name-hash check and made its whole
directory unreadable. Fixed; the macOS check below covers it.

## Checks

    cargo test -p fs-exfat -p block-device -p fs-mount            # debug
    cargo test --release -p fs-exfat -p block-device -p fs-mount  # adds > 4 GiB
    tools/exfat-macos-check.sh          # macOS formats, fills, checks, mounts
    tools/exfat-macos-check.sh --big    # adds a 4.3 GB file

The macOS script uses image files under `target/exfat` only and checks that a
device node belongs to its image before using it. It passed with 512-byte,
4 KiB and 32 KiB clusters. Not checked: Windows, Linux, 4096-byte sectors.
macOS lists exFAT names decomposed (NFD) whatever is on the disk; the script
compares names in NFC.
