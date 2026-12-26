# Phase 31: the acceptance gate, line by line

2026-12-25, branch `quanliew28/p29-storage`, on top of `11c71ba6`. "Run today"
means on this branch on a Mac; nothing below was run on the phone today. Phone
lines rest on the dated records named.

**Later the same day:** the persist run, which failed for the reason under Open, was corrected (`66fe689e`: the list
now scrolls, the script walks it by keyboard) and passes; it is a stage of `tools/verify-public.sh`. The `host_baseline`
snapshot was brought up to date. Where a line below says that persist fails, that no longer holds.

## The commands

| Name | Command | Result today |
|---|---|---|
| tests | `cargo test --no-fail-fast [--release] -p storage-api -p persist -p block-device -p fs-exfat -p fs-fat32 -p fs-mount -p file-share -p web-chat -p model-store -p tui -p mkdisk` | debug 693 passed, 1 failed, 6 ignored; release 696 passed, 1 failed, 4 ignored. The failure in both is `fs-fat32` `host_baseline`, see Open |
| disk | `tools/qemu-disk.sh` | PASS |
| exfat-model | `tools/qemu-exfat-model.sh` | PASS |
| persist | `tools/qemu-tui-persist.sh` | **FAIL**, also on `11c71ba6`: it waits for a sixth row on the settings screen, which is not there. It passed earlier on 2026-12-25, before the merges up to `11c71ba6` |
| lifecycle | `tools/qemu-disk-lifecycle.sh` | PASS |
| switch-f | `tools/qemu-model-switch-f.sh` | PASS, 80 selections; the unknown architecture refused as "This phone cannot run a llamz model in Q4_0: unsupported architecture." |
| macos | `tools/exfat-macos-check.sh` | PASS (without `--big`; that passed earlier on 2026-12-25) |
| guard | `python3 tools/ci/device-write-guard.py` | 289 files, no device-write command |
| fuzz | `cargo test --release -p fs-exfat --test fuzz -- --ignored` | PASS: 200 seeds, 26929 changes, 160848 power cuts; `fsck_exfat -n` accepted 76 images |
| matrix | `cargo test --release -p web-chat --test matrix -- --ignored` | PASS: 1 GiB, 4 GiB - 1, 4 GiB, 5 GiB (818 s); the default run covers 0 to 4097 bytes and 1 MiB |

## Gate

| Gate line | Label | Evidence, and what is not covered |
|---|---|---|
| Unified storage APIs implemented | VERIFIED ON HOST, partly | `storage_api::FileStore` serves FAT32, exFAT and `fs-mount` (tests). The shared files have their own `file_share::Volume`: two interfaces, not one. |
| Filesystem bounds checked | VERIFIED ON HOST | `malformed_exfat`, `malformed_fat32`, `refuse` (tests). exFAT writing against a model in memory with cuts at random writes (fuzz). FAT32 check and repair were fuzzed on 2026-12-24 (`docs/usb-files/VERIFICATION.md`), not re-run. |
| Existing RAM storage preserved | VERIFIED ON HOST | `verify_volume::ram_volume_*`, `file-share` and `web-chat` tests. |
| Persistent host image survives process restart | VERIFIED ON HOST | `persist/tests/on_image.rs`; macos. |
| QEMU persistent volume survives reboot | VERIFIED IN EMULATION, partly | disk, run today. Chat, settings, model choice and a kill during an exFAT save are what persist covers, and it fails today (above). |
| exFAT interoperability tested | VERIFIED ON HOST | macos: `newfs_exfat`, `fsck_exfat` and macOS's own mount on image files. fuzz: `fsck_exfat` also accepts volumes this code builds (it refused them before: no FAT chain for the bitmap and up-case table, and a short table). No Windows or Linux check. |
| Files larger than 4 GiB validated on suitable backend | VERIFIED ON HOST | `fs-exfat/tests/large.rs`, macos `--big`; matrix: 4 GiB and 5 GiB up and down over HTTP and WebDAV, cut and resumed, equal SHA-256. The matrix uses a test's own `Volume` over exFAT on an image file: the phone's shared storage has no exFAT backend. |
| FAT32 limitations correctly enforced | VERIFIED ON HOST | `file-share/tests/verify_sparse.rs`: 4 GiB - 1 and not one byte more, refused when the upload is announced, with 413 and words that say FAT32 cannot hold it. |
| Interrupted-write recovery tested | VERIFIED ON HOST, partly in emulation | `fs-exfat/tests/power_cut.rs`, fuzz, `on_image.rs`. The kill in QEMU is part of persist, which fails today. No real medium. |
| MSC ownership transitions validated | VERIFIED ON HOST; on the phone 2026-12-24 | `verify_owner`, `owner` tests; `docs/usb-files/PHONE.md` sessions 1 and 2 (eject, repair, forced away). |
| No conflicting writable mounts | VERIFIED ON HOST | `Owner` states refuse local use while the computer has the disk (`verify_owner`). One writer per store in the kernel: every operation mounts, works and ends. |
| Model catalogue persists | VERIFIED ON HOST | `persist/tests/catalogue.rs`. In QEMU it was seen earlier today (persist). No screen shows it. |
| Runtime model loading works | VERIFIED IN EMULATION; on the phone 2026-12-24 | exfat-model, switch-f; `PHONE.md` session 1 (SmolLM2 over the cable, loaded and answered). |
| Model switching releases resources | VERIFIED IN EMULATION | lifecycle; switch-f: free heap the same after each of 4 models in 20 rounds. CPU only; no GPU memory. |
| Conversation persistence works | VERIFIED ON HOST | `persist` and `tui` tests, among them a renamed chat that goes on and gets its own title back. In QEMU it rests on persist's earlier run. |
| Settings persistence works | VERIFIED ON HOST | `persist` and `tui` tests. In QEMU it rests on persist's earlier run. |
| Transfer resume validated | VERIFIED ON HOST, partly | matrix: an upload cut mid-piece and continued from `/api/transfers`, a download continued with `Range`, a cut WebDAV `PUT` leaving nothing; 0 bytes to 5 GiB. Also `lost_link.rs`, `verify_http.rs`, `files.rs`. Resume after a page reload was not run in a browser. Uploads do not outlive a restart. Nothing above 5 GiB. |
| Physical Android partitions remain protected | VERIFIED ON HOST (static), COMPILES ONLY for alioth | guard; `disk_mode` is not in an alioth kernel; alioth keeps records in memory; the UFS driver has no write command. |
| Physical persistent storage status documented separately | done | `PERSISTENCE.md`: NOT IMPLEMENTED. |
| Full memory budget published | VERIFIED ON HOST, partly | `MODEL-MEMORY.md`, its table checked against the code by `persist/tests/model_memory.rs`. Heap size, GPU arena and stacks are not in the table. |

## Scenarios (Section 4)

| | State |
|---|---|
| A, ordinary chat | Emulation run fails today (persist); it passed earlier on 2026-12-25. |
| B, model installed from a computer | Not reproducible in QEMU (no USB). Parts on the phone 2026-12-24 (`PHONE.md`): upload with equal SHA-256, listed, loaded, answered. Finder's copy of a model, end to end, is not on record. |
| F, model switching | VERIFIED IN EMULATION: switch-f (small, larger, unsupported, oversized, 20 rounds). It uses the interface's model host, not taps. |
| G, persistence | Emulation run fails today (persist); the host tests pass. |

## Open

- FIXED in `66fe689e`: `tools/qemu-tui-persist.sh` failed on `11c71ba6` and on this branch at
  `config_adjust_5_-1` (the settings screen shows rows 0 to 4). Scenarios A and
  G need it.
- FIXED: `fs-fat32/tests/host_baseline.rs` failed: its small fixture is now reported as
  unsupported (`llama.feed_forward_length`), which its snapshot does not say.
- Renaming and exporting a chat are on the web page, not on the phone's screen;
  the page's two buttons were not tried in a browser.
- The catalogue has no screen; no background or incremental scan.
- After a changed model file, the saved choice is kept; choosing the new file
  takes the usual select and confirm on the models screen.
- On a small screen with the keyboard up, the warning is mostly behind the
  "Read only" line of an old chat.
