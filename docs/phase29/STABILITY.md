# Forward progress (brief 29.6)

## What keeps running

| Work | Served by | While the main program is in a long step |
|---|---|---|
| Watchdog, deadline | core 0's 100 Hz tick | yes |
| USB events, endpoint restarts | the tick (and the main loop) | yes; a disk moves at most one 64 KiB buffer a tick |
| Touch sampling | the tick | yes (handling and drawing wait) |
| cpufreq temperature, with `bmllm.cpufreq=` | the tick | yes |
| Network stack, HTTP, WebDAV | main loop, and between layers of a reply | no, except in a reply |
| Serial input, display, chat guard | main loop, and between layers of a reply | no, except in a reply |
| USB stuck-output repair, return after `detach` | main loop (`read_byte`) | no |

A computer that sleeps or stops reading cannot hold the main program: a console
write waits at most 300 ms, once, until the host reads again.

## Measuring

The flight record keeps the longest and the current time between services of
`tick` (also touch), `wdt`, `usb`, `main`, `display` and `thermal`
(`BMLLM: REC gap ...` lines of `status`). The longest is since the start, so it
includes model loading. No figure has been measured on the phone with it.

## Long synchronous steps

| Step | Where | Now |
|---|---|---|
| Model verify, a model in the shared files | `Verifying` in `model-store`, `verify_step` in the kernel | 2 MiB a loop turn, the percentage on the model screen, Verify is Cancel meanwhile; a file that changes or goes ends it |
| Model verify, a model on the QEMU disk or built in | `tui_mode.rs` `verify` | one step, as before; the phone's models are shared files |
| Listing models in the files | `shared::scan` | not split: a page of 512 entries made 2,048 files on the USB disk 7 ms on a Mac, from 63 ms |
| Model load or switch: GGUF parse, tokenizer, the copy, repack, KV allocation | `tui_mode.rs` `select_once` | not split; 357 ms loop turn, 240 ms of it the load (SmolLM2, PHONE.md) |
| Disk check and mount after an eject | `file-share` `Owner::admit` | not split, not measured; grows with the files |
| One engine step (a token, or a prefill chunk) | engine | up to 0.5 s and more; input and network are served between layers |
| Disk format, USB bring-up pauses (about 1 s each), wait for enumeration (10 s) | boot only | before the loop |

None can trip the watchdog. The copy before a load is one call inside a
selection that has already dropped the old engine; to split it, a selection
must become a job of several turns, with the screen, the restore of the model
before and the GPU reload in each state. PROPOSED, not done.

One cost was removed: with `bmllm.ramoops=1` every console write cleaned the
whole log from the cache, up to 2 MiB.

## The host programme

`tools/phase29/reliability.sh` (quick, 100 cycles) and `--full` (1,000 cycles
and the whole suites). Measured on a Mac after a first build: 11 s and 394 s.
It prints what it leaves out and why.

## What a lost connection leaves

`crates/web-chat/tests/lost_link.rs` takes the computer away without a word at
several points of 13 kinds of request, and brings it back at another address:
no file is left half written, no connection stays taken, and the only write
left open is the upload that can be taken up again (it expires after 10
minutes without growing). Fixed there: WebDAV locks on the USB disk outlived
a hand-over; a folder copy broken off by one stayed on the disk under a
temporary name; an unsent picture or sound was held until the next one; the
page could count an old file of the same size as a replaced upload.

Left as it is: an upload cut off on the USB disk keeps "Give to the computer"
refused until it is cancelled in the page or expires; a WebDAV lock whose
answer was lost holds until its timeout, at most an hour; a picture or sound
the chat already has is not affected by the connection.

## A main loop that stops

`bmllm.stall=<seconds>|off` (default 60; 300 inside a model load, a check or a
benchmark, unless the limit given is longer). When the loop has not turned for
that long, the tick on core 0 prints `BMLLM: STALL`, writes the record to the
log that lasts through a reset, takes a serial `reboot`, and stops feeding the
watchdog. Only `bmllm.wdt=on` turns that into a reset, 13 s later.

The line gives core 0's place, not the loop's: by default the loop runs on
core 7 (`bmllm.main=0` keeps it on core 0). VERIFIED ON DEVICE, 2026-12-25: a frozen loop was
reported after 8 s (`bmllm.stall=8`) and the phone was back in Android by itself.

## Not done

- Touch-to-screen targets of the brief: not measured here.
