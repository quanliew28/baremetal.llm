# Wi-Fi on the phone: what has run

POCO F3 without Android, 2026-12-25. The only page that says what ran on hardware; the others describe the code.

| Part | State |
|---|---|
| Chip powered, PCIe link, confined to its memory by the SMMU | VERIFIED ON BARE-METAL DEVICE |
| Firmware started, radio on and off again | VERIFIED ON BARE-METAL DEVICE |
| Listening for networks, the list on the screen | VERIFIED ON BARE-METAL DEVICE |
| Peer create, channel start and stop with a made-up access point; nothing sent | VERIFIED ON BARE-METAL DEVICE |
| Joining a WPA2 network on 5 GHz, password typed on the phone | VERIFIED ON BARE-METAL DEVICE, once |
| Address from the router, name lookups, HTTPS downloads from Hugging Face, leaving | VERIFIED ON BARE-METAL DEVICE, once |
| WPA3, open networks, 2.4 GHz, group key change, channel switch, a lost link | IMPLEMENTED BUT UNVERIFIED; host tests with a simulated access point |
| The attacks in [`REVIEW.md`](REVIEW.md) | host tests only |

## First join, 2026-12-25

One run with one home router. About 3 s from Join to "up", nearly all of it the scan; the address about 3 s later.
stories260K (1.2 MB) in 2.7 s and SmolLM2-135M Q4_0 (91,893,088 bytes) in 167.7 s, 0.55 MB/s, both with the SHA-256 the server
gave. 43.4 °C at the end, longest turn of the main loop 11 ms, no panic. The cable was used to start the downloads and to read
the log; the bytes came over Wi-Fi. What limits the speed is not known. No line said that a broadcast's packet number could not
be read.

## Settings page, 2026-12-29

One phone, one home router (WPA2, 5 GHz), opened from a Mac on the same network. The page came 1.1 s after its switch was
turned on. Settings changed over Wi-Fi were read back over the cable. Every other path tried answered 404, a missing code or the
cable's 401, a foreign origin 403, a foreign host 421. With the page asking every two seconds, SmolLM2-135M
replied as fast as without it: like replies ran at about 70 or about 49 tokens/s both ways. Why there are two speeds was not
looked into. With the pause between replies set to 0, the heat guard stopped some of them (`RapidRise`).

**Late frames.** The last frame of an answer often came a second late, when TCP sent it again. The chip had missed that its send
ring was filled. The driver now tells it again every 10 ms while frames are left, as ath11k does. Before and after, same phone and network:

| Over Wi-Fi | Before | After |
|---|---|---|
| Small answers, 0.3 s apart, with a late last frame | 23 of 80 | 0 of 80 |
| Page loads over half a second | 13 of 40 | 0 of 40 |
| Slowest page load | 1.16 s | 0.10 s |
| Requests reset, sent back to back | 3 of 60 | 0 of 60 |

A frame the radio has no room for also waits now instead of being lost; that is HOST TESTED only.

**Downloads.** SmolLM2-135M Q4_0 from Hugging Face over Wi-Fi, samples of 7 s: 0.49, 0.53 and 0.57 MB/s with the page closed, 0.28,
0.45 and 0.51 MB/s with it asked every two seconds. The samples are few and vary. One whole file (91,893,088 bytes) had the right
SHA-256. A Mac on the same network got 27 MB/s. The cause was found
the next day, below.

Not tried: the page from a second phone, other routers.

## Faster downloads, 2026-12-30

The phone let a server send four frames, 5.8 KB, before it heard back: a limit of the network stack (`max_burst_size`) set for
the cable. Over Wi-Fi there is none now, and the receive buffer is 256 KiB instead of 16. The cable is as before. In a simulation
with 10 ms to the server, 4 MB took 688 steps of 10 ms before, 88 with the buffer alone, 492 with the limit alone, under 60 with both.

SmolLM2-135M Q4_0 (91,893,088 bytes, HTTPS from Hugging Face), whole, over Wi-Fi on the same phone and network:

| Run | Time | Rate |
|---|---|---|
| 25 December, before | 167.7 s | 0.55 MB/s |
| 1 | 10.2 s | 9.0 MB/s |
| 2 | 9.7 s | 9.5 MB/s |
| 3 | 9.8 s | 9.4 MB/s |
| 4 | 10.6 s | 8.6 MB/s |

Every file had the right SHA-256. The longest turn of the main loop was 13 ms, the phone 58 to 60 °C; the page on the cable answered within
0.02 s meanwhile. What limits the rate now was not measured. The settings page over Wi-Fi was not opened during these runs.

## Broadcasts are lost

Under this driver no frame to the broadcast address arrives, ARP requests among them; multicast and unicast frames do. Of 200 UDP
broadcasts from a Mac, Android on the same phone and network counted 175 and 137, this driver none (0 of 869 and 0 of 1333 in
longer runs). Listening from Android in monitor mode, the router sent both kinds alike: 6 Mbit/s, the same key. No counter of the data path moves, so
the firmware or the chip keeps them. The cause is not known. Tried without effect, on a link that was up:

- DTIM policy 2 and 3; receive decapsulation native Wi-Fi; mesh multicast off; idle power save off;
- `WMI_HW_DATA_FILTER` off; `WMI_SET_MCASTBCAST_FILTER` with the broadcast address, which stopped all multicast until removed;
- wake policy "stay awake"; default routing without hash steering; a restart of the interface on the same channel.

The driver used to send DTIM policy 1, which means "ignore"; it is 3 ("stick") now, as in ath11k. That did not bring broadcasts back.

## The steps before it

Firmware ready 0.84 to 0.87 s after loading began, without Android. Radio ready with 22 channels for MY (no radar channels, at
most 20 dBm on 2.4 GHz and 24 dBm on 5 GHz). One listening scan of 20 channels in 2.0 s heard 32 networks, 5 of them on 5 GHz.
Learnt there: a QRTR confirmation shorter than 20 bytes is dropped and the firmware falls silent after ten messages; the
hypervisor takes an SMMU entry for stream 0x1c01 alone only; without two-band mode and just after a new channel list the
firmware cancels a scan (reason 1).

The first real join (2026-12-25) stopped the firmware at `peer create`, before anything was sent. Cause, found by trials with an
access point that does not exist (`bmllm.wifi_step=7`): this phone's chip has no address of its own and reports zero, and the
firmware asserts at the first peer. The radio now makes a new random, locally administered address at each start. Android's
address is not read or used. With it, peer create, channel start, stop and peer delete pass on the phone.

Idle with the radio on, 2026-12-25: twice the firmware's own watchdog stopped it ("DOG BARK Starvation"), after 11.7 and 7.9
minutes. Since the packet log's pipe is emptied and the firmware may rest when idle (both as ath11k does), one run of 28.3
minutes ended without a stop. Which of the two was the cause was not separated.
