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
