# Wi-Fi data path

`drivers/qca6390/src/dp.rs` and `dp/`: Ethernet II frames out and in, for one station with one peer (the access point).
What has run on the phone: [`PHONE.md`](PHONE.md). The tests run against a simulated chip written from the same reading of ath11k as
the driver, so they show that the bookkeeping holds, not that the layouts are right.

## Use and order

1. `Hal::new`, then `Dp::new(config, &mut Io::new(&hal, &mut regs, &mut mem), &mut arena)`: rings, idle link
   descriptors, REO registers, empty receive buffers.
2. HTC connects the HTT service. `start()`; send every `htt_pending()` over HTT, then `htt_sent()`; give every HTT
   message to `htt_receive()`. `ready()` turns true when the version (major 3) came and the ring set-up has gone out.
3. Make the vdev (tx encapsulation and rx decapsulation type 2, Ethernet) and the peer over WMI. `add_peer()` returns 17
   `QueueSetup`s, one a TID: send each as `WMI_PEER_REORDER_QUEUE_SETUP` (queue number = TID), and set the peer's default
   routing to `DEFAULT_ROUTING` (3).
4. `send_eapol()` and `receive()` for the handshake; after the keys are in the firmware, `keys_installed()` (again after
   each new pairwise key).
5. `poll()` often; `next_event()` for handshake frame results, peer map and unmap, a wrong HTT version.
6. `remove_peer()`, poll until `add_peer()` is accepted again.

**For the station part:** under Linux, mac80211 answers ADDBA and DELBA. Here the station must do it and call
`block_ack_start(tid, ssn, window)` or `block_ack_stop(tid)`, send the returned `QueueSetup` again, and answer with the
returned window. If nobody does, refuse block ack.

## Choices

- **Ethernet encapsulation** by default. ath11k's default is native Wi-Fi; HakiOS runs it in Ethernet mode on this phone
  family with Wi-Fi working. `Config::encap` selects native Wi-Fi.
- **EAPOL clear or encrypted:** with Ethernet the firmware decides by the keys it has, and the `encrypted` argument of
  `send_eapol` does nothing. With native Wi-Fi it sets the protected bit.
- After the keys, a received frame that is not EAPOL and was not decrypted is dropped.

## Memory

Default configuration, from `Config::arena_need()`: 512 receive and 64 transmit buffers of 2 KiB, 2048 link descriptors
of 128 bytes, 17 receive queues of 512 bytes, about 1.4 MiB. The rings add `RING_BYTES` (about 214 KiB) and 32 KiB for
the idle link ring; `hal` and the copy engines are extra. At most 64 frames are in flight out, 128 wait for `receive`.

## Limits

- No fragment reassembly: fragmented frames are dropped.
- A delivered frame whose destination is `aa:aa:03:00:00:00` (an injected A-MSDU, CVE-2020-24588) and a handshake
  frame not addressed to us are dropped.
- Group replay: the hardware checks packet numbers of unicast only. For group-addressed frames the host reads the CCMP
  header behind the 802.11 header in the descriptor's `hdr_status` (byte 264), which is where ath11k takes it from, and
  accepts each number once per key id, above message 3's counter, with a window of 64 for the order of the rings. A frame
  whose number cannot be read is dropped. NOT VERIFIED on the phone: that this firmware fills `hdr_status`. If it does
  not, broadcasts stop after joining (ARP from the router among them) and the console says "a group frame without a
  readable packet number: dropped" once.
- One TCL ring, best effort (TID 0) only; no QoS, no checksum offload, no TSO.
- No monitor rings, no REO reinject ring, no TCL command or status rings, no DSCP-to-TID table set-up.
- Polled: the firmware rings are announced without a message-signalled interrupt address.
- Frames of 14 to 1518 bytes out; a received MSDU of at most 11454 bytes in at most 8 buffers.

## Not verified on hardware

Every layout and offset; in particular the 384-byte receive descriptor's offsets, the HTT ring set-up, the ring numbers,
whether the firmware accepts Ethernet mode, whether it needs the RX ring selection message (`htt::rx_ring_selection`
exists and is not sent, as ath11k sends it only for monitor rings) or an interrupt address on its rings, the REO register
writes, and the queue descriptors.

## First run: what to look at

In this order, with `stats()` and `next_event()`:

1. `ready()` true. A `BadVersion` event, or `htt_unknown` rising and never ready: HTT is wrong.
2. `PeerMapped` after the peer is made. Without it the HTT messages or the peer's address are wrong.
3. `EapolSent { acked: true }`. `acked: false` or no event: TCL entry, completion ring, or the firmware's encapsulation.
4. `rx_frames` rising, the first EAPOL message arriving. `rx_not_done` or `rx_bad_length` rising: the receive
   descriptor's offsets. `rx_bad_frame`: the decapsulation mode does not match.
5. After the keys, `rx_unprotected` should stay near zero; if it rises with every frame, the "decrypted" bit is read in
   the wrong place.
6. `bad_cookie`, `bad_link`, `ring_faults` and `reo_errors` stay 0. `rx_rejected` rising with `rx_frames` still: the
   queues or the default routing.
