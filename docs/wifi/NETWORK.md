# The Wi-Fi interface, the screen and the kernel's part

2026-12-25. Branch from `integration/wifi`. Host tests; used with one real network. What has run on the phone: [`PHONE.md`](PHONE.md).

## What it does

- `crates/web-chat/src/net/wifi.rs`: a second `Net` (its own smoltcp interface, sockets, DHCP client, route, resolver and four
  outbound connections) over `wlan::radio::Radio`. The cable's `Net` holds it (`attach_wifi`), and its `connect`, `resolve`,
  `state`, `send`, `receive`, `close` and `abort` go to it when it has a lease, so `net-fetch` needs no change but
  `Wire::verified(conn)`, which now says which connection was verified.
- `crates/tui/src/{app,screens}/wifi.rs`: System > Wi-Fi, and the `WIFI` mark.
- `kernel/src/wifi_station.rs`: `bmllm.wifi=on`; turns in the main loop and inside engine steps.

## Order

The kernel takes `platform_radio()`, gives one handle to the screen and one to the interface. The screen turns the radio on,
scans and joins. The interface calls `Radio::poll` and, while the status is `Up`, runs DHCP and the frames. Any other status takes
the interface down: its connections fail with `LinkLost` ("there is no network", which a download retries), its lease and lookups
are dropped, and new connections use the cable.

## Why nothing answers over Wi-Fi

The web server's listening sockets are in the cable's socket set only; the Wi-Fi set never gets one. Before the stack sees a
frame, everything is dropped but ARP, TCP segments of a connection of ours (other than a bare SYN), and UDP from port 53 or
67 to a port a socket of ours waits on. So no resets, no port-unreachable, no ping replies. smoltcp does not forward.
Tests: `crates/web-chat/tests/wifi.rs`. The price: a server whose connection the phone forgot (the link was lost) gets no
reset and keeps it until its own time limit.

## Limits and choices

- A lease whose subnet overlaps the cable's addresses is refused (`cable_subnet`, and the screen says so): the access
  point must not be able to take what is meant for the computer on the cable.
- An address on the cable's subnet, and not on Wi-Fi's, goes by the cable even with Wi-Fi up. This goes beyond the brief's rule.
- The cable's addresses stay what the page is served at and what `GET /api/network` reports; `interface`, `wifi_state` and
  `wifi_address` were added there.
- A frame the radio refuses (`send` false) is dropped; TCP and the lookups send again.
- A connection made over the cable stays on it when Wi-Fi comes up.
- Without `bmllm.net=usb` there is no web server: the interface gets an address, but nothing on the phone can start a download.
- Opening the password entry un-hides the on-screen keyboard, also for the chat.

## Facts and sources

The contract (`CONTRACTS.md`), smoltcp 0.14's behaviour as the tests show it, and nothing from Linux, HakiOS or the phone.
No file was ported; `NOTICE` and `docs/provenance.md` need no entry.

## Not verified

Everything on hardware: the radio itself, the time `turn_on` and `join` block the loop (both are marked as long steps), the
keyboard's feel, real routers' DHCP and DNS, throughput with a model answering (the radio is polled between engine layers, as
USB is). The kernel was built (`--features alioth`, and QEMU) and not booted.

## First run on the phone, with a real network

Replace `platform_radio()` in `kernel/src/wifi_station.rs`. A good run prints, in order:

```text
BMLLM: WIFI offered, off until turned on at the screen
BMLLM: WIFI state=Idle address=None router=None dns=0        (after Turn on; Scanning may show too)
BMLLM: WIFI state=Joining address=None router=None dns=0
BMLLM: WIFI state=Up address=None router=None dns=0
BMLLM: WIFI state=Up address=Some(192.168.x.y) router=Some(192.168.x.1) dns=1
```

Wrong: `no radio in this image`; `state=Failed("...")`; `state=Up address=None` that never changes (frames do not pass, or DHCP
is not answered; after 30 s the screen says `No address: no_dhcp_server`). Then from a computer on the same network, a ping or
`curl http://<phone's address>/` must get no reply. No line may contain a network's name or the password.
