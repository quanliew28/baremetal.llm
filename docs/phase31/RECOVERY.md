# Interrupted writes

VERIFIED ON HOST, with simulated power cuts. Not tried on any hardware.

## What a cut can leave

Assumed: one sector is written whole or not at all, and `flush` makes the
writes before it durable. A device that breaks either gives no guarantee.

`crates/fs-exfat/tests/power_cut.rs` cuts every change at every write, also
with each unflushed write lost and with long writes torn. In every state the
tree reads exactly as before or as after, except:

| Change | What exFAT cannot guarantee |
|---|---|
| overwrite inside a file (`write_at`) | old and new bytes can be mixed |
| rename or move | both names can exist, pointing at the same data |
| replace or grow a file whose entry set (made elsewhere) crosses a sector | two sets of one name can exist; readers take the first |
| remove a set that crosses a sector | stray entries, skipped while the volume is dirty |
| any | VolumeDirty stays set; clusters can be lost until repair |

exFAT has no journal and no atomic rename.

## After a cut

1. `ExFat::mount` reads the volume.
2. `ExFatRw::mount` refuses it: dirty.
3. `ExFatRw::recover`, only when called, checks everything first and writes
   nothing if it finds damage a cut cannot cause (shared clusters, used
   clusters marked free, broken chains). Otherwise it drops stray entries and
   the second of two sets for one file, ends over-long chains, frees lost
   clusters and clears the mark. It can itself be cut and run again.

Never call `recover` on a volume not identified as one this program may write.
macOS `fsck_exfat` or Windows `chkdsk` are the other way.

A media or I/O error during a change leaves the mount refusing further writes
until it is mounted again.

## Records

`persist::SlotStore` does not depend on any of the above: see PERSISTENCE.md.

## Not covered here

Interrupted model uploads and repacking over USB (31.5) belong to
`crates/file-share`; on an exFAT volume `write_from` shows a file only when all
of it is written. A volatile cache that reorders across `flush` is not covered.
