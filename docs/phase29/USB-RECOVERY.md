# USB lifecycle and recovery (brief 29.5)

Status: VERIFIED ON HOST against a simulated controller
(`platform/alioth/src/usb/sim.rs`). Not tried on the phone.

## The simulator

It models the registers the driver reads, endpoint commands, one TRB per
endpoint in real memory and the event ring, and notes a start on a busy
endpoint. It does not model timing, the PHY, the link or how a real controller
misbehaves. There was no simulated controller for this driver before; the
earlier USB tests cover the protocol crate.

## Defects shown on the old driver and fixed

| Defect | Fix |
|---|---|
| A late completion of an ended serial or network transfer completed the next one, and a busy endpoint was started again. On hardware this needs an old event still in the ring when the next transfer starts. | A transfer counts only once the controller has let go of its TRB (the disk's already did). |
| SET_CONFIGURATION lost the console text on its way. | It is sent again. |
| The network stayed "up" while the device was off the bus. | `detach` turns it off. |
| A console write against a controller that stops answering blocked for minutes (200,000 polls of up to 100 ms each). | The wait is at most 300 ms. |
| A panic while the driver's lock was held waited on itself for ever, with the watchdog still petted. | A fatal report waits at most 50 ms. |

## Tests

`cd platform/alioth && cargo test usb::` (aarch64 host). Every one of 16 faults
after every one of 14 steps of a session, and 1,000 random sequences of 40
operations: bus reset, disconnect, sleep and wake, detach, forced disk removal,
halt clear, BOT reset, SET_INTERFACE, configuration off and on, port close,
spurious completion, bus error, a cut control request, overflow. After each
operation the driver and controller agree on every bulk endpoint; after each
sequence serial input, serial output and a disk command work again.

## Not covered here

These are in crates this work does not own, and were not re-audited: HTTP
connection cleanup, WebDAV locks, upload identifiers across remounts,
authentication after a reconnect, ownership of the disk after a disconnect
(docs/usb-files/ describes them and their own tests).

Known limits of the driver:

- A pulled cable may give no event (VBUS is forced). Connections then end by
  their own timeouts.
- ENDTRANSFER on DWC_usb31 is not confirmed (1 ms wait).
- Link state is read and recorded, but no suspend event is enabled.
