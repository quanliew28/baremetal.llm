# Phases 36 and 37: contracts between the parts

Date: 2026-12-25. Branch `integration/phase36-37`, started from the finished work of phases 29 to 35. It is not merged into
`main` without the owner's word.

## Rules for every part

- New code goes in the crate named below: `no_std` with `alloc`, `forbid(unsafe_code)`, tested on the host. No Android,
  Linux, libc or `std` in what the phone runs.
- **Nothing waits.** A part is a state machine: the caller hands it bytes and the time in milliseconds, and it does a bounded
  piece of work. It owns no socket, clock, thread or file.
- Every buffer, count and time has a limit that is a named constant. Sizes of bodies and files are `u64`. Memory that depends
  on what the other side sends is reserved with `try_reserve` or capped first.
- Errors are enums that a person can be told apart by. No secret (key, password, `Authorization`, code) and no text, sound or
  picture of a user may be in an error, a `Debug` output or a log.
- Off unless asked for: outbound connections, the API server, remote inference, microphone and camera.
- Results are labelled: VERIFIED ON HOST, IN EMULATION, HOST-ASSISTED, ON BARE-METAL DEVICE, or not at all.

## Who owns what

| Part | Crate or folder | Phase |
| --- | --- | --- |
| Interface, roles, DHCP client, route, DNS, outbound sockets | `crates/web-chat/src/net/`, `server.rs`, `dhcp.rs` | 36.1 to 36.4 |
| HTTP client | `crates/net-http` | 36.5 |
| TLS | `crates/net-tls` | 36.6 |
| Downloads | `crates/net-download` | 36.7 |
| Chat API format, server side and client side | `crates/openai-api` | 36.9, 36.11 |
| Sound: buffers, rates, speech detection, conversation | `crates/pcm` | 37.2, 37.3, 37.6, 37.9 |
| Pictures | `crates/image-prep` | 37.13 |
| Companion page on the computer (microphone, camera) | `tools/companion` | 37.4, 37.12 |
| Hardware studies | `docs/phase36/WIFI-FEASIBILITY.md`, `docs/phase37/{INTERNAL-AUDIO,INTERNAL-CAMERA,USB-AUDIO,USB-CAMERA,SENSORS}.md` | 36.12, 36.13, 37.10 to 37.17 |
| Kernel, `crates/tui`, `page.html`, root `Cargo.toml`, the phone | the orchestrator only | |

## The network, as the other parts see it

```text
frames <-> Link (USB card, simulated) <-> net: smoltcp, addresses, route, DNS, sockets
                                            |                         |
                                   Server (HTTP, WebDAV, API)   Outbound connection
                                                                      |
                                              net-tls (bytes in, bytes out; optional)
                                                                      |
                                              net-http (bytes in, events out)
                                                                      |
                                              net-download / openai-api client
```

- An outbound connection is named by a small handle. Its owner calls `state`, `send(&[u8]) -> usize` and
  `receive(&mut [u8]) -> usize`; both may take less than offered. `close` and `abort` end it. At most four at once.
- `net-tls` and `net-http` only transform bytes. The same code therefore runs against a real socket in host tests.
- The clock for certificates is separate from the monotonic one: `Option<unix seconds>`. Without it HTTPS is refused with a
  reason, never tried without checking the dates.

## Network roles (`bmllm.net_role=`)

| Role | Phone's address | DHCP | Route and DNS |
| --- | --- | --- | --- |
| `standalone` (default, as today) | 192.168.77.1/24 | serves 192.168.77.2 | none |
| `client` (B and C of the brief) | from the computer's or router's DHCP server | client only | from the lease |
| `static` | as configured | none | as configured |

Never a DHCP server and a client on one link. `INTERNET_READY` needs a verified HTTPS answer, not a link or a lease.
The web page's `Host` and `Origin` checks follow the phone's address.
