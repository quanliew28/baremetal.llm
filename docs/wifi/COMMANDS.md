# Wi-Fi: the command channel

2026-12-25. `drivers/qca6390/src/{hal.rs,hal/,ce.rs,htc.rs,wmi.rs,wmi/}`; simulated chip in `sim/commands.rs`.
Host tests run against a simulation. What has run on the phone: [`PHONE.md`](PHONE.md).

## Order

1. The start part reaches "firmware ready".
2. `wmi::Control::start` sets up the pointer arrays and the copy-engine rings and posts the receive buffers.
3. The caller gives `control.hal().shadow_targets()` to `wlfw.run` (30 registers).
4. `Control::poll`: HTC ready, connect HTT, connect WMI control, setup complete, service ready (and the second
   extended event when service 220 is there), init, ready, vdev create (station), power save off, channel list.
5. `set_country`, then `scan`. Joining, one call a step: `peer_create`, `vdev_start`, `send_management`
   (authentication and association), `associate`, `vdev_up`, `install_key`, `authorize`. `leave`, `shut_down`.

For the data part: `hal::Ring` (all ring types), `htt_send`, `next_htt`, `reorder_queue`, `set_vdev_param`.
`wmi::Control` is not `start::Control` (the one exported at the crate root).

## Rules enforced

No country: scans only listen, nothing is sent. With one: only the channels the firmware lists for it, none with radar
(flag, or 5250 to 5730 MHz), powers from the list, and on a listen-only channel nothing is sent before a beacon or probe
response was heard there. 2.4 and 5 GHz only.

## Limits

- 20 MHz channels only; no HE, no short guard interval, no 6 GHz.
- One command credit (as `ath11k` does with shadow registers); 32 commands and 128 events queued, then `Full` or the
  oldest event is dropped and counted. 4 management frames in flight. A poll takes at most 64 messages.
- Start must finish within 10 s of `Control::start`. No recovery after an error: reset the chip and begin again.
- Keys are zeroed in the command buffers after sending; the caller wipes its own copy.

## Not verified on the phone

- Every register offset, ring set-up and shadow register of the copy engines (ported, not tried).
- That the chip is awake enough for them: `wake`/`sleep` do nothing, the MHI doorbell holds it awake.
- That rings named with an interrupt work with the interrupt written and never serviced.
- The resource configuration, the record layouts (their sizes are tested, their meaning is not), the service bit numbers.
- That this firmware sends the events as read here; the order of the first regulatory event.
- Whether association needs commands not sent (RTS threshold, QoS parameters, rate masks).

## First run: what to print

After `start`: HTC ready (credits and size), the two endpoints, "service ready" with the chain count (2) and the service
count, "ready" with status 0, then the number of channels (not the address). After `set_country`: the country and the
number of channels. After a passive scan: started, completed, and the number of frames heard (more than 0 near any access
point). Print `control.counts` last: `malformed` must be 0; `unknown_events` above 0 is normal.
Wrong signs: `Timeout("HTC ready")` (rings, shadow list or pipe tables), `Surprise{ring pointer}` (ring set-up),
`Refused{WMI init}` (resource configuration), an SMMU `Fault` (a wrong address).
