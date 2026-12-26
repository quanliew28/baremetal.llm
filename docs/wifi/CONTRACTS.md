# Wi-Fi: contracts between the parts

2026-12-25. Branch `integration/wifi`. Chip: QCA6390 (`17cb:1101`) on PCIe root complex 0 of the POCO F3. The aim is a station that
joins one WPA2 or WPA3 home network and gives the phone an internet connection without a computer. No access point, no monitor
mode, no Bluetooth, no roaming between networks, no power saving at first.

## Rules

- `no_std` + `alloc`, `forbid(unsafe_code)`, tested on the host against a simulated chip. No interrupts: everything is polled.
- **Nothing waits long.** Starting the link may take its time in named, bounded steps. After that a call does bounded work.
- What the chip or the air sends is hostile: check every length, index, count and ring pointer before use. Never index by a value
  from outside without `get`. Nothing panics.
- The chip is a bus master only after `Bus::confine` said yes, and reaches only the arena. Before the arena is wiped or the SMMU
  released, the chip is held in reset.
- Every buffer and ring entry has one owner at a time: the host, or the chip. State which in the code.
- Never logged, never in `Debug` or an error: passwords, keys, frames' contents, whole hardware addresses, the names of networks
  (say how many were found). Keys are wiped after use.
- Regulatory: only the channels the firmware lists for the country the user gave. Without a country: passive listening only. No
  radar channels. Never more power than listed. No way round it in code, not even for tests on the phone.
- Off unless asked for (`bmllm.wifi=`), and a mark on the screen while on.
- Licences. `ath11k` (BSD-3-Clause-Clear) may be ported; a file that does so carries its copyright lines and
  `SPDX-License-Identifier: BSD-3-Clause-Clear` beside ours, and is listed in `NOTICE`. Linux's `mhi`, `qrtr`, `qmi`, PCIe and
  `mac80211` are GPL, and HakiOS is APSL or MIT: **facts only** (registers, values, order, formats), written anew in our own form
  and listed in `docs/provenance.md`. Do not translate them line by line.
- No firmware, board file or anything taken from the phone in the repository, a test, a log or a message.
- Cryptography from known crates, checked against published test vectors. None of our own.

## Parts

| Part | Files | Gives |
| --- | --- | --- |
| link | `drivers/qca6390/src/pcie.rs`; `platform/alioth/src/wifi.rs` | supplies, clocks, PHY, link, BAR; `Bus` and `Memory` on the phone, with the SMMU |
| start | `mhi.rs`, `qrtr.rs`, `wlfw.rs` | firmware loaded and told about the host; "firmware ready" |
| commands | `hal.rs` (rings and registers), `ce.rs`, `htc.rs`, `wmi.rs` | scan, channels, joining, keys; events |
| data | `dp.rs`, `dp/` | Ethernet frames out and in |
| station | `crates/wlan` | 802.11 frames, list of networks, join, WPA2 and WPA3 handshakes |
| glue | `station.rs`, kernel, `net`, the screens | the orchestrator, later |

## Interfaces

```text
Link::start(bus) -> Link                       pcie:  link.read(bus, offset), link.write(bus, offset, v): BAR 0, 1 MiB,
                                                      with the chip's register window handled inside; link.stop(bus)
Mhi::start(bus, mem, arena, link, firmware)    mhi:   poll(..) -> events; send/receive on a named channel (IPCR)
Qrtr, Wlfw                                     start: a state machine from messages; Wlfw::ready() when the firmware is
Hal: rings (`Ring::setup`, `next_to_fill`, `next_done`), shadow registers, CE and data rings alike
Wmi::command(..) / Wmi::event(..) -> Event     Event: ServiceReady, Ready, ScanDone, Management { frame, channel, dbm },
                                                      Channels(Vec<Channel>), VdevStarted, PeerAssociated, KeySet, ...
Dp::send(&[u8]) -> Result<(), Error>, Dp::receive() -> Option<Frame>      Ethernet II frames; EAPOL comes out marked
wlan::Station::handle(Input, now_ms) -> actions (send frame, set channel, install key, up, down(reason))
```

**A message-signalled interrupt is only a write to memory.** The chip needs one configured for some rings; give it an address
inside the arena that nobody else uses. `Bus` has no interrupts.

The simulated chip of the tests lives in `drivers/qca6390/src/sim/`, one file for each part.

**Registers.** The link implements `LinkRegs` (`mhi.rs`; it is handed the bus). The rings, commands and data use `Regs`
(`hal.rs`); `Bar { bus, link }` turns the one into the other. The chip is held awake from mission mode on by the MHI wake doorbell.

## The radio, as the rest sees it (`crates/wlan/src/radio.rs`)

```rust
pub enum Status { Off, Starting, Idle, Scanning, Joining, Up, Failed(&'static str) }
pub struct Seen { pub ssid: Ssid, pub security: Security, pub mhz: u16, pub dbm: i8 }   // Debug without the name
pub trait Radio {
    fn status(&self) -> Status;            // Failed: a sentence for a person
    fn mac(&self) -> Option<Mac>;
    fn turn_on(&mut self, country: [u8; 2]);
    fn turn_off(&mut self);
    fn scan(&mut self);
    fn seen(&self) -> Vec<Seen>;           // strongest first, one for each name and security
    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security);  // the security the person saw
    fn leave(&mut self);
    fn poll(&mut self, now_ms: u64);       // bounded work, called from the main loop
    fn send(&mut self, ethernet: &[u8]) -> bool;     // false: not now
    fn receive(&mut self) -> Option<Vec<u8>>;        // Ethernet II; the handshake's frames never come out here
}
```

Starting takes about 1.5 s on the phone (link 0.2 s, firmware 0.9 s): it may be one blocking step, said on the screen first.

- The Wi-Fi interface is a DHCP client only. **No server of ours answers on it**: no web page, files, WebDAV, API or DHCP. Outbound
  connections (downloads, remote inference) use it when it is up and has a lease, else the cable as today.
- The password is typed on the phone's screen (or its serial console in tests), kept in memory only, never shown again, never in
  the console's log, the chat history or a file. Joining an open network asks each time.
- A mark is on the screen while the radio is on. Off at every start.

What has run on the phone: [`PHONE.md`](PHONE.md).
