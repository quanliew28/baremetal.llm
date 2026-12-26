# Audit of the experimental commit (`f08c646`)

By reading, 2026-12-24. It builds for the workspace and for alioth, and its own tests pass. Not run on a phone.

| # | Where | Severity | Finding | Correction |
|---|---|---|---|---|
| 1 | `platform/alioth/src/usb/mod.rs` `RAM_DISK` | high | 1 MiB of BSS on every boot, with the disk off too | heap, on attach |
| 2 | `crates/usb-acm/src/msc.rs` `Phase::Reset` | high | A bad CBW, a wrong direction or a short write ends all transfers and stalls neither endpoint: the computer waits for its time-out | stall as BOT 6.6.1 and 6.7 ask |
| 3 | `platform/alioth/src/usb/dwc3.rs` `pump_disk` | high | `transmit` moves on before `start_transfer` succeeds: a failed start loses 512 bytes of the disk, silently | advance on completion |
| 4 | `msc.rs` START STOP UNIT | high | Eject does nothing, the medium stays ready: macOS mounts it again, and nothing knows that the computer is done | medium state, events |
| 5 | `msc.rs` READ/WRITE(10) | medium | Any transfer length other than the exact one is refused; the thirteen BOT cases are not told apart | all thirteen |
| 6 | `msc.rs` | medium | 512 bytes a transfer, one at a time | up to the driver's buffer |
| 7 | `control.rs` CLEAR_FEATURE | medium | A cleared halt on the disk's endpoints is not told to the transport | `halt_cleared` |
| 8 | `crates/web-chat/src/http.rs`, `files.rs` | high | A file is a request body (64 KiB) and a response buffer; no ranges, no resume | streaming |
| 9 | `crates/web-chat/src/server.rs` `SLOW_MS` | high | 10 s for a whole request: a longer upload is cut off even while bytes come | time without progress |
| 10 | `files.rs` PROPFIND | medium | No `Depth` default, no namespaces read, unknown properties not reported, no `getlastmodified`/`getetag`; Finder needs LOCK to write | full DAV module |
| 11 | `files.rs` `reply` | low | `DAV: 1` is claimed without COPY, MOVE, MKCOL, PROPPATCH | claim what works |
| 12 | `descriptors.rs` `storage` | low | The doc comment of `network` now stands on `storage`; storage and network exclude each other in the layout | composite D |
| 13 | `files.rs` | low | Names are ASCII only | UTF-8, percent-encoding |

Authentication was checked on every route: `/api/*` needs `X-Code`, `/dav/*` the same code as a password; only the
page itself is open. The pause after five wrong codes covers both. DMA buffers do not overlap: the network's and the
disk's use the two places that the serial port leaves free, and only one of them is on in a boot.
