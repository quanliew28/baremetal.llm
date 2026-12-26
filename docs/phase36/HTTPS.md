# HTTPS (36.6): `crates/net-tls`

Date: 2026-12-25. Bytes in, bytes out; no socket, clock or generator of its own.

## Choice

`rustls` 0.23.49 (`UnbufferedClientConnection`, `no_std` + `alloc`), `rustls-webpki` 0.103.17 for certificates, `ring`
0.17.14 for ciphers, hashes and signature checks, `x25519-dalek` 3.0.0 for the key exchange, `webpki-roots` 1.0.12.

| Candidate | Bare `aarch64-unknown-none` | Certificate and name checks | Crypto review | Verdict |
| --- | --- | --- | --- | --- |
| `rustls` + `ring` | Yes, with the three steps under "Bare build" | `rustls-webpki`: chain, dates, name | Cure53 reviewed `rustls`, `webpki` and `ring` in 2020 (older versions) | **Chosen** |
| `rustls` + `rustls-rustcrypto` 0.1.0-pre.0 | Builds (all Rust) | Same | Its README: do not use in production | Rejected |
| `rustls` + `graviola` 0.4.6 | Build fails: needs `std` | Same | Young; parts formally proven | Rejected |
| `rustls` + `aws-lc-rs` | Not tried: a large C library | Same | | Not considered further |
| `embedded-tls` 0.19.0 (TLS 1.3 only) | Not built here | One CA; its source says intermediates are not supported; `webpki` 0.101.7; offers `NoVerify` | None found | Rejected |

Licences: `rustls` Apache-2.0 OR ISC OR MIT, `ring` Apache-2.0 AND ISC. No review covers the versions used here.
The 2020 report: <https://cure53.de/pentest-report_rustls.pdf>. `curve25519-dalek` was reviewed by Quarkslab in 2019,
`x25519-dalek` more lightly: <https://blog.quarkslab.com/security-audit-of-dalek-libraries.html>.

No cryptography is written here. `src/provider.rs` is glue: it hands the caller's random bytes to `rustls` and to X25519.

## Use

```rust
let mut tls = TlsClient::new(host, &Roots::mozilla(), unix_time, &mut random)?;
```

Then repeat: `take_cipher` to the socket, `feed_cipher` from it, `send_plain`, `receive_plain`. Call `transport_ended`
when the socket ends and `close` to end the stream. `feed_cipher` and `send_plain` may take less than offered.
`receive_plain` returns `Data`, `Nothing`, `End` (the peer's close_notify), or an error; a stream cut without
close_notify is `Error::Truncated`. After an error, `take_cipher` still holds the alert for the server.

Offered: TLS 1.3 and 1.2 (ECDHE with AES-GCM or ChaCha20-Poly1305, extended master secret required), X25519 only, SNI,
ALPN `http/1.1`. No resumption, no early data, no client certificates, no post-quantum exchange. A server without
X25519 is refused.

Limits: `INCOMING_MAX` 72 KiB, `PLAIN_MAX` 64 KiB (can be passed by at most `INCOMING_MAX`), `OUTGOING_MAX` 64 KiB
(likewise passed by one record or alert), `RECORD_MAX` 16 KiB, `RANDOM_POOL` 256 bytes. `rustls` itself allocates
without a way to report failure.

All calls into `rustls` take one global spin lock, so two connections on two cores take turns. Never call from an
interrupt.

## Randomness

The caller implements `Random`; on the phone, over the hardware generator. `new` draws 256 bytes once. `rustls` asks
for `'static` provider objects, so those bytes are lent to them through a locked global for the length of each call.
Each byte is used once and erased. A failed generator is `Error::NoRandom` and there is no connection.

`ring` depends on `getrandom` 0.2, which needs its `custom` feature to build here, but nothing references the
generator, so no `getrandom` function is registered. Code that later uses `ring`'s own generator will fail to link.

## Time

`new` takes `Option<u64>` Unix seconds; `None` is `Error::NoTime` and nothing is sent. The caller keeps the time
current (a set time plus the monotonic clock). Ways to set it, neither built yet:

1. The user types or confirms the date and time on the phone.
2. The paired web page sends the computer's time over the cable, and the phone shows it for confirmation.

Plain network time (SNTP, an HTTP `Date` header) is not enough: it is unauthenticated, and whoever controls the path
could move the clock back until an expired, stolen certificate passes. It may be offered to the user as a suggestion.

## Roots

`Roots::mozilla()` is all of `webpki-roots`: 112 anchors, 49,875 bytes of DER, 54,720 bytes added to the image,
8,104 bytes of heap (shared by clones). `Roots::from_der` trusts only what it is given.

The licence of `webpki-roots` 1.x is CDLA-Permissive-2.0 (not MPL). Sharing the data requires making the licence text
available, so releases must include it. The data comes from the CCADB.

To renew: change the `=` version in `crates/net-tls/Cargo.toml`, run `cargo update -p webpki-roots`, run the tests,
commit both files. `Cargo.lock` records the checksum, so the same commit gives the same roots. Do it for each release.

## Bare build

Nothing to set by hand; `clang` must be installed.

1. `.cargo/config.toml`: `clang` builds `ring`'s C with `-ffreestanding -nostdlibinc -DRING_CORE_NOSTDLIBINC=1`.
2. The same file: `ar-elf.sh` as archiver. Apple's `ar` otherwise drops every ELF object without failing, and only the
   final link shows it.
3. `build.rs`: `ring` assembles nothing when the target OS is `none`, yet calls the routines on any AArch64. We
   assemble its own unchanged files (`ring-asm/`).

`ring` picks AES and SHA-2 instructions only from compile-time target features on a bare target. Without
`-C target-feature=+aes,+sha2` it uses its portable and NEON code.

## Results

| What | Label | Result |
| --- | --- | --- |
| Tests against a `rustls` server in the process (22, one of them ignored by default) | VERIFIED ON HOST | pass |
| `HEAD https://huggingface.co/` with `std::net` and `Roots::mozilla()` | VERIFIED ON HOST | `HTTP/1.1 200 OK` |
| Recorded TLS 1.3 and 1.2 handshake and data replayed on bare QEMU `virt` (cortex-a76), with and without `+aes,+sha2` | IN EMULATION | pass |
| A copy of the kernel calling `TlsClient`, through `kernel/mkimage.sh`, default and `alioth` | VERIFIED ON HOST (link only) | links, no undefined symbols |
| Linux build host; the phone | not run | |

## Host figures

Apple M5, busy with other work, release build, Rust 1.94.1. Test chain: one ECDSA P-256 leaf under one root.

- Handshake, client CPU time only: median of 500 was 1.4 to 2.6 ms across three runs.
- Heap for one connection: peak 15,644 bytes, about 4.8 KB held after the handshake. Real chains are larger.
- Added to a `aarch64-unknown-none` release binary (`text` + `rodata` + `data` + `bss` against an empty one, LTO):
  725,952 bytes with own roots, 780,672 with Mozilla's, 837,120 with Mozilla's and `+aes,+sha2`.
- The phone's time, memory and stack use are not measured.
