# Phases 36 and 37: independent review, part 1

Date: 2026-12-25. Reviewed: the diff of `integration/phase36-37` against `main` for the crates and files of the task.
No product code was changed. VERIFIED ON HOST or read in the code; the phone was not touched.

## Findings, most severe first

No certificate check that can be passed by, no panic on outside input and no unbounded buffer was found.

| # | Where | What happens | How to make it happen | How sure | Fix (one line) |
| --- | --- | --- | --- | --- | --- |
| 1 (medium) | `web-chat/src/page.html:508`, `net-fetch/src/manager.rs:220`, `net-http/src/retry.rs:83` | A failed download cannot be gone on with from the page. The one button, OK, sends `cancel`, which removes the partial file. `Download::retry` has no command. Left alone, the partial expires after 10 minutes. | Half a file, then no network for 31 s (5 tries, pauses 1+2+4+8+16 s). `Failed(NoNetwork)` with 1 open write; after `cancel`, 0. | shown by a test | Add a `retry` command and button that call `Download::retry`, hold the partial while Failed, and cancel only on an explicit "discard". |
| 2 (medium) | `server.rs:661`, `page.html` (download dialog), `kernel/src/web.rs` | In the `client` and `static` roles the page is plain HTTP on a shared network. The access code, chat text, sound and the typed Hugging Face token cross it readably. The pause after 5 wrong codes is global, so any host there can keep the owner locked out. | Listen on the LAN; or send one wrong `X-Code` every 12 s from another host. | read in the code | Say so on the screen and in the dialog, refuse a token outside `standalone`, and count wrong codes per source address. |
| 3 (medium) | `net-fetch/src/manager.rs:209` | The target is the bare file name, so every download goes to the memory volume, whatever folder the page shows (also `usb/`). The model is gone at a restart and must fit in memory, with nothing on the page to say so. | Open `usb/` on the page, "Download a model". | read in the code | Send the shown folder with `start`, or say in the dialog that the file is kept in memory until restart. |
| 4 (low) | `net-http/src/redirect.rs:64`, `net-fetch/src/manager.rs:93` | The rule "plain http only at home" is checked for the typed address alone. An http server on the LAN may redirect to any public http host, and the file is taken from there. | `302 Location: http://public.example/m.gguf` from `http://192.168.1.2/m.gguf`: the next connection wanted is `public.example:80`. | shown by a test | Refuse an http redirect target that is not a private IPv4 literal. |
| 5 (low, latent) | `net-download/src/download/partial.rs:27` | A record is matched to an open write by its number alone, and numbers start again each boot. Another upload of the same name that has the recorded number is taken for the partial file and aborted. Today the page cannot put a download on the USB disk, the only place where a record outlives a boot. | A record left on a disk, a new boot, an upload of `m.gguf` with the same number, then a download to it: the upload's write is gone. | shown by a test (simulated restart) | Put a boot nonce in the record, or take a write only if `hold` shows this target's holder already had it. |
| 6 (low) | `kernel/src/web.rs:70-83` | If the hardware generator fails, the access code and the network seed come from the timer, with one console line and nothing on the screen. The comment's reason ("on a cable") does not hold in the `client` or `static` role. | Generator fails at boot with `bmllm.net_role=client`. | read in the code | Outside `standalone`, turn the web page off and say why on the screen. |
| 7 (low) | `net-fetch/src/manager.rs:181` | While a partial file is read again (`Checking`), `busy()` is false, so the main loop may wait between pieces of 64 KiB. For gigabytes this is likely to take minutes. | Resume a large partial file that must be rehashed. | suspected (not timed) | Count `State::Checking` as busy. |

Documentation: `docs/phase36/DOWNLOAD-MANAGER.md` says of 404, retries and no room that "the partial file stays"; with
finding 1 it stays for 10 minutes at most, and not past OK.

## Checked and found right

- `net-http`: head, header, chunk, trailer and interim limits; conflicting `Content-Length`/`Transfer-Encoding` refused;
  CR/LF cannot enter a request; secrets dropped on another origin; https to http refused.
- `net-download`: a file is committed only at the full size and, when one is wanted, the right SHA-256; ranges, total
  and identity are compared before appending; a token is not in the record, `Debug` or an error.
- `net-fetch`: each path out of a connection aborts it or cancels its lookup; bytes per turn are bounded; no token over http.
- `net-tls`: certificate chain, name and dates checked by rustls and webpki; no time means no https; a cut stream
  without close_notify is an error; buffers capped; random bytes used once.
- DNS: compression pointers only go back; record, alias, address and cache counts bounded; source and id checked.
- Page server: `Host` and `Origin` follow the phone's address; a role word that is wrong turns the page off rather than
  starting the DHCP server; the DHCP server, moved to `net/dhcp.rs`, answers as before.
- `sm8250` RNG: a timeout, a stopped clock or a repeated or stuck word gives zeros and an error; TLS then refuses.
- `openai-api`, `image-prep`, `pcm` frames and ring, `parked.rs`, the FAT32 read-back: limits and indexing held.
- `companion.py`: loopback only, `Host`, `Origin` and `Sec-Fetch-Site` checked, fixed route list, nothing logged.

## What was run

- `cargo test -j 2 -p net-download -p net-fetch -p net-tls -p net-http -p web-chat -p file-share -p fs-fat32`: all pass.
- `cargo test -j 2 -p openai-api -p pcm -p image-prep`: 100 passed, 0 failed, 2 ignored.
- `cargo test -j 2 -p sm8250 rng` (3 passed), `cargo test -j 2 -p inference-core --lib parked` (2 passed).
- Scratch tests for findings 1 (the outage and `cancel` part), 4 and 5, then removed.

## Not checked

- Anything on the phone: the time a turn takes against the 20 ms limit and the watchdog (TLS handshake and disk writes
  inside an engine step), the stack the handshake needs there, the real generator.
- Real public servers and Hugging Face (those tests are ignored by default).
- The companion's own tests and its page in a browser; `companion/page.html` was only read in parts.
- `openai-api`, `pcm` and `image-prep` as part of a running system: no code of the phone calls `openai-api` yet.
- `crates/tui`'s use of `parked.rs` (not in scope).

## What was done about the findings (2026-12-25, by the integrator)

| # | Outcome |
| --- | --- |
| 1 | Fixed. The partial file is kept while the download has failed for a reason that a new try can help with; the page has "Try again" and "Throw away". Test in `net-download`. |
| 2 | Partly fixed. In `client` and `static` only the network's gateway is answered (test in `web-chat`), and the dialog says that a token crosses the cable unencrypted. With `bmllm.net_page=all` the finding stands as written. The pause after wrong codes is still one for all. |
| 3 | Said on the page: the file is kept in memory until a restart. Downloading to the USB disk is not implemented. |
| 4 | Fixed, with a test. |
| 5 | Fixed: a write is taken only by the holder that had it, with a test. |
| 6 | Fixed: without the hardware generator the page stays off in `client` and `static`. Read in the code; the failure was not produced on the phone. |
| 7 | Fixed: checking counts as busy. Not timed. |
