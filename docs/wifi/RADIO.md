# Wi-Fi: the radio

2026-12-25. `drivers/qca6390/src/{radio.rs,radio/}` joins the link, the firmware start, the commands, the data path and
`crates/wlan`'s station behind `wlan::radio::Radio`. The phone's side is `platform_alioth::wifi::radio(say)`.
Host tests use simulated chips and a simulated access point. It has joined one real WPA2 network. What has run on the phone: [`PHONE.md`](PHONE.md).

## Use

`radio(say)` gives the one radio of the image (`None`: no firmware in it, no memory, or already given out). It is off
until `turn_on(country)`, which blocks while the chip starts. Every other call returns at once; `poll` must be called
from the main loop, often (each turn). The radio keeps its own time (`Bus::now_us`). The blue mark is on the screen
while the chip has power; `wifi::quiesce` turns the chip off from a panic or a stall, as before.

## Order

`turn_on`: arena, PCIe link and bus master, firmware (`START.md`), ring registers and reordering set-up, HTC and WMI,
"ready" and two-band mode, pdev settings (protected-management QoS, dynamic bandwidth, no ARP access category, mesh
multicast), Ethernet encapsulation and decapsulation and the stream count on the interface, HTT announced and its
version answered, the country, its channel list, 500 ms of rest.

Joining (`ath11k`'s order for this chip, which starts the channel after the peer):

1. peer create, wait for the HTT peer map;
2. default routing (ring 3) and 17 reorder queues;
3. power limit, channel start (20 MHz, HT), wait;
4. authentication and association, as management frames over WMI;
5. peer association, wait; interface up; keep to the access point's DTIM;
6. handshake frames over the data rings;
7. pairwise key only after message 4 has been reported sent; group key;
8. authorize the peer, tell the data path the keys are in.

Leaving: the goodbye frame, keys removed, interface down and stopped, data path's peer flushed, peer deleted. The next
join starts only after that. `turn_off`: leave, delete the interface, firmware stop, chip reset, link down, arena wiped.

Any chip error (firmware gone, SMMU fault, an answer that does not come, a refusal) turns everything off in that order.
`status()` is then `Failed` with a fixed sentence, and `turn_on` starts again. A network that cannot be joined (wrong
password and so on) is `Failed` too, with the radio still on.

## Management frames

The chip reports only frames whose decryption and check held (`wmi::event`). It decrypts protected unicast frames and
leaves the CCMP header and check on them: the radio takes them off, checks that the packet number rises, and hands the
frame on as decrypted. Protected group frames are not decrypted and are dropped; signed group frames (BIP) are checked
by the station, and the integrity key is not given to the chip (`ath11k` does this check in the host too). Protected
frames we send get the header and room for the check; the firmware encrypts.

## Limits

- 20 MHz, at most HT (802.11n). **40 and 80 MHz, VHT and HE are not done.**
- One access point, no roaming by the chip, no power save, no hidden-network list.
- `turn_off` and a failed start block up to a few seconds.
- A scan while joined leaves the channel with nothing told to the access point.
- Waits: 3 s for any answer, 25 s for a scan, 15 s for the radio, 5 s for the channel list.
- 96 steps and 128 received frames are held at most.

## Where it is from

The order of the steps: Linux 6.12 `ath11k` (`core.c` `ath11k_core_start`; `mac.c` `ath11k_mac_op_start`,
`add_interface`, `assign_vif_chanctx`, `sta_state`, `bss_assoc`; `dp_tx.c`), BSD-3-Clause-Clear. The settle time and
the retried cancelled scan: seen on this phone (`listen.rs`).

## Not verified on the phone

- That it leaves the CCMP header and check on decrypted management frames (if it strips them, protected goodbyes and
  SA Query fail on networks with protected management frames).
- That the access point's beacons reach the host. If the chip keeps them, the station asks with a probe request after
  a few silent seconds and the answer keeps the link; on a listen-only channel nothing may be asked and the link would
  drop.
- That removing keys and stopping a channel are answered as `ath11k` expects.

## Step 6

`bmllm.wifi_step=6 bmllm.wifi_country=XX`: on, one scan, off, twice. It joins nothing, and there is no boot word for a
network name or password. Right:

```text
BMLLM: wifi round 1: turning on
  (the start's lines, as in START.md)
BMLLM: wifi data path ready
BMLLM: wifi N channels for XX
BMLLM: wifi radio ready: N channels
BMLLM: wifi on after N ms
BMLLM: wifi scan: listening, N channels
BMLLM: wifi scan: asking, N channels
BMLLM: wifi scan over: N networks
BMLLM: wifi round 1: Idle, N networks
BMLLM: wifi off
  (round 2, the same)
BMLLM: wifi both rounds done
BMLLM: wifi step done
```

Wrong: `start failed: ...` or `...; turning off` with the error's name (the word in it says which wait: `the data path`
means HTT got no version answer); `0 networks` where Android hears some; round 2 failing where round 1 did not (the chip
was not left clean).

## First real join: what should be printed

After `radio ready`, the scan, and then (no name, address or key appears):

```text
wifi joining on N MHz, at most N dBm
wifi peer mapped
wifi channel started
wifi sending authentication, N bytes
wifi management frame sent, status 0
wifi heard authentication, sequence 2, status 0
wifi sending association request, N bytes
wifi management frame sent, status 0
wifi heard association answer, status 0
wifi eapol heard, N bytes
wifi interface up, association N
wifi eapol sent, acknowledged: true
wifi eapol heard, N bytes
wifi eapol sent, acknowledged: true
wifi key in: Pairwise 0
wifi key in: Group N
wifi up
```

`eapol heard` may come before `interface up`. An open network has no `eapol` or `key` lines. WPA3 has two
authentication exchanges (sequence 1, then 2). Where it stops says what failed:

| Last line | Look at |
| --- | --- |
| `joining on` | peer create, or HTT got no peer map |
| `peer mapped` | routing, reorder queues or the channel start |
| `management frame sent` with a status other than 0 | power, channel or the management command |
| status 0, nothing heard | the receive filter or channel; management events |
| `heard association answer`, no `eapol heard` | peer association, or the data path's receive rings |
| `eapol sent, acknowledged: false` or no such line | the transmit ring |
| `key in` missing | the key command |
| `up` but no data | authorize, encapsulation, or the data rings |
