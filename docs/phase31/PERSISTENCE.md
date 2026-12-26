# Persisted records

Phase 31 (31.4 A and B, 31.5). A (host images) is VERIFIED ON HOST. B (QEMU
across a reboot) is VERIFIED IN EMULATION.

## Two generations per file

Wrap the store: `Store::open(&mut SlotStore::new(files), quotas)`.

`name` is kept as `name.g0` and `name.g1`, each `BMLS`, generation (u64),
length (u32), CRC-32, data. A save overwrites the copy that is not the newest
whole one. A load takes the newest copy whose checksum holds. So a torn or
damaged save gives the previous version on any medium. A first save that never
finished reads as missing; two damaged copies read as corrupt. Removal takes
the older copy first, so a cut does not bring an old version back.

A file saved before (no suffix) is read, and becomes a pair at its next save.
An older build does not see `.g0`/`.g1` files. Cost: twice the space, 20 bytes
a copy, and listing reads each file. Not protected: the loss of both copies,
and a damaged directory.

`crates/persist/tests/on_image.rs`: settings, chats and the model selection on
an exFAT image survive a reopen; every save and a removal, cut at every write,
show the old or the new state, and can be made again after `recover`.

Records are plaintext; nothing here encrypts them. No KV cache is stored.

## Model catalogue

`bmllm/catalogue.bin` lists the file models that have loaded (at most 32):
path, quant, content identity (SHA-256), size, what the `.sha256` sidecar said
(matched, mismatched, none) and how often it loaded. `Store::save_model`, which
the interface calls only after a model has loaded, writes it.

It is never a reason to trust a file. At boot the kernel prints each entry as
`Present`, `Missing` or `SizeChanged`, and the saved model is compared by
content after it is read: a different file under the same path is dropped, the
embedded model is used, the reason goes to the console and the log screen, and
the saved choice is kept. Every load path hashes what it reads; should one not,
only the size is compared and the console says the content was not verified.

Not kept: context length and backend per model (the settings are global),
architecture and parameter count (read from the header each time). The models
screen does not show the catalogue.

## Chat names and export

`Store::rename_conversation` keeps a name in `bmllm/names.bin`; loading and
listing a chat apply it, so the app's own title does not overwrite it.
`persist::export_text` gives a chat as plain text. Neither has a button yet:
`crates/tui` and the web page would have to call them.

## Backends (31.4)

| | A: image file / memory | B: QEMU virtio-blk |
|---|---|---|
| sector | 512 (tested) | 512 |
| flush | `BlockDevice::flush` | virtio flush, if the driver negotiates it (not checked here) |
| read-only control | `BlockInfo::read_only` and the mount chosen | same |

C (physical storage): NOT IMPLEMENTED, and nothing here enables it.

## Under QEMU

An exFAT disk is read-only unless the boot arguments ask:

| `bmllm.disk.write=` | clean volume | dirty volume |
|---|---|---|
| absent | read-only | read-only |
| `exfat` | written | read-only, with the reason on the console |
| `exfat-repair` | written | repaired (`ExFatRw::recover`), then written |

Model loading never takes the writable exFAT mount. FAT32 is writable as before. All records
now go through `SlotStore`, FAT32 too. Every operation still mounts anew, so a
writable exFAT mount walks the volume each time.

`disk_mode`, which holds all of this, is not in an alioth kernel;
`tools/ci/device-write-guard.py` rejects a caller of the writer anywhere else.

`tools/qemu-tui-persist.sh` saves a theme, a reply length and a chat on an
exFAT disk, kills QEMU inside the next save, and then: boots read-only with the
theme and chat there, repairs only when asked, saves again, and boots once
more. It passed with the kill 0, 1.5, 3.5 and 6 s after the dirty mark
(`BMLLM_KILL_AFTER`), writes slowed to one a second: the chat came back with
the old turns or with the new message, and one run had a lost cluster to free.
The same day a FAT32 image written by the kernel without these changes was
booted by the new one, which restored its model, chat and theme.

A killed QEMU is not a power cut: what the guest wrote stays in the host's
cache. Flush ordering is covered by the simulated cuts in RECOVERY.md only.
The script asserts the theme and the chat turns, not the reply length.
