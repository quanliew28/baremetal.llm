# On the phone

POCO F3 (alioth, 8 GB), RAM boot, a MacBook with macOS. Boot arguments of every run: `bmllm.usb=acm bmllm.net=usb
bmllm.files=on bmllm.msc=ram bmllm.msc.size=128M bmllm.mode=tui`, processor only (no GPU).

## Session 1, 2026-12-24, commit ba9851f2: HARDWARE TESTED

| What | Result |
|---|---|
| Layout serial + network + disk | enumerates; high speed, bulk packet 512; no endpoint fault |
| DMA pool | 0x28000 bytes, as designed |
| Page, code | open; the code from the log lets in |
| WebDAV with curl, 1 and 16 MiB | up 17.1 to 17.5 MB/s, down 32.3 to 33.7 MB/s, SHA-256 equal |
| USB disk | macOS mounts it by itself: `BMLLM`, FAT32, 134.2 MB |
| Disk, 32 MiB file | write 23.2 MB/s with the unmount; read 39.4 MB/s after a new mount; equal |
| Eject on the Mac | the phone takes the disk, its check passes, the file (`big file ü.bin`) reads equal there |
| Give back from `/api/disk` | macOS mounts it again |
| Model over the cable | SmolLM2 135M Q4_0, 77.6 MB, up in 4.5 s at 17.4 MB/s; listed; loaded in 240 ms as a repacked copy; "The capital of France is Paris.", 114 token/s |
| Serial console | alive through all of it |
| Back to Android | by `reboot` on the console |

The sizes are one run each. The 100 Hz limit of about 2 MB/s that USB-DEVICE.md works out does not apply while the
interface's loop polls.

Seen, not explained: one turn of the interface's loop took 357 ms around the load of the model (240 ms of it).

## Session 2, 2026-12-24, images 0d18c088, 4374bd76, and 4374bd76 with the reconnect fix: HARDWARE TESTED

| What | Result |
|---|---|
| Reply while 64 MiB comes in | 558 token/s alone, 542 during it (stories15M); the upload keeps 17.1 MB/s, SHA-256 equal |
| `mount_webdav` | folder "Fotos ü 日本" made by a rename, 64 MiB copied in 3.9 s and equal on the phone, folder removed |
| An upload cut in the middle | no file, no open transfer left |
| 77.6 MB folder memory to USB disk, renamed there, and back | 1.5 s, 2 ms, 1.0 s; SHA-256 equal |
| Files page, by taps over the serial line | upload shown and cancelled; disk taken; model loaded (240 ms) and answers, 113 token/s |
| `status` round trip of the interface | median 26 ms idle, 24 ms while 48 MiB comes in |
| Memory report | all lines; free heap 7.98 GB of 8.52 GB RAM with a 128 MiB disk |
| Disk forced away, emptied, given back | FIRST: the Mac wrote its old file table back (`old.txt` returned). FIXED: it lets go after 0.7 s and mounts the empty disk after 3.4 s |
| Disk forced away, then `repair` | the Mac mounts it again with its file; after the eject the check passes |

Found here and fixed: the disk above; a model that nobody had listed yet was refused.

**`mount_webdav` takes 90 s until its first listing on this Mac.** The same happens with the same server on the Mac
itself, without a phone. The program then waits inside the system's `mount` call with no request open, and the
cause was not known then. FIXED after session 4: it was the quota that the server told (WEBDAV.md, Properties).

## Session 3, 2026-12-24, the GPU image: HARDWARE TESTED

Loyal 27B from the phone's disk (6.2 GB, GPU and processor), with files, network and a 64 MiB USB disk.

| What | Result |
|---|---|
| Reply alone, and while a 30 or 48 MiB file comes in | the same words; 2.6 to 2.9 token/s both ways (13 tokens, so a rough number) |
| Upload during a reply | 2.7 and 4.0 MB/s (17 MB/s with no 27B reply), SHA or bytes equal |
| USB disk | written by the Mac, ejected, read equal on the phone |
| Room | FIRST: 1.65 GB offered with about 77 MB really free, as it was measured before the model was loaded. FIXED: measured again as models come and go; 64 MB offered, 200 MiB refused (507) with and without its size, the chat goes on |
| Speed before and after that fix, 68 tokens, two runs each | 2.78 and 2.75; 2.79 and 2.81 token/s |

Not tried yet: in-place loading, a model on the USB disk, heat over a long transfer,
a finger on the Files page.

## Session 4: Finder and a pulled cable (2026-12-24, image f5 of `25801b11`)

The owner used Finder's Connect to Server and pulled the cable by hand.

- Finder connected, slowly; the cause is found and fixed after this session
  (see WEBDAV.md, Properties). Session 5 has it on the phone.
- The cable was pulled while Finder copied a 1 GB file. Finder said "error code
  -50". Plugged back in, the phone answered at once, an earlier small file was
  intact, and the unfinished copy was left as an empty file, not a part of one.
- **Open: the phone restarted during the next 1 GB upload** (`curl`, about 554 MB
  sent). Android's kernel started at 17:06:42; the Mac's lid closed at 17:06:32.
  Whether it was restarted by hand or crashed is not known: no log was kept. The
  same 1 GB goes through the same server on the Mac in 2.9 s, intact. See
  session 5.

## Session 5: the 1 GB upload again (2026-12-24, image f6 of `3fe86f9f`)

- 1 GB by `curl`: 59.1 s (17 MB/s), SHA-256 equal; the page answered in 3 ms
  all the while.
- A second 1 GB file beside it: 60.6 s, all of it taken (201; its checksum was
  not read back), while Finder copied 30 MB to the mounted phone (equal).
- `mount_webdav` to its first listing: 0.2 s (90 s before the fix).
- The restart of session 4 did not come back. What was different then: the
  Mac's lid was closed during the upload, on battery, after a pulled cable. The
  Mac going to sleep in the middle of a transfer is still to be tried.
