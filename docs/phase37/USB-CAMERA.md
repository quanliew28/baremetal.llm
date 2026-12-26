# USB cameras (UVC) on the POCO F3

2026-12-25. Study only; nothing run on the phone. **Verdict: NOT IMPLEMENTED; depends on USB host, which is
PROPOSED (`USB-AUDIO.md`).** For pictures today the computer's camera through the companion page is the other
route (`docs/phase36/CONTRACTS.md`).

Sources: **DT** the phone's device tree; **M** Linux v6.12; USB Video Class 1.5 (usb.org). "Inferred" marks our
reading.

## Chip and bus

The camera is an outside device on the phone's one USB 2.0 port (DWC3 at `0xa600000`, high speed only, DT).
No Qualcomm firmware, no DSP.

## Layers, power to frames

| Layer | Have | Needed | Size and licence elsewhere |
|---|---|---|---|
| 5 V, DWC3 host mode, xHCI, hubs | nothing on the host side | all of `USB-AUDIO.md` | see there |
| UVC control: probe and commit, formats, sizes | nothing | a bounded descriptor parser | M `uvc_driver.c` 3,124, GPL-2.0-or-later |
| UVC stream: payload headers, frame assembly | nothing | isochronous or bulk receive | M `uvc_video.c` 2,333, GPL-2.0-or-later |
| Uncompressed YUY2 to RGB | nothing (`crates/image-prep` is a stub in this branch) | integer conversion | small |
| MJPEG decode | nothing | a decoder | crate not chosen |

Only the two driver files were counted; the headers and controls are extra.

## Bandwidth (arithmetic, not measured)

- High-speed isochronous ceiling: 3 x 1024 bytes per 125 µs = 24.6 MB/s (USB 2.0, 5.6.4). xHCI, hubs and our
  polling take from that.
- YUY2 640x480 at 30 frames: 18.4 MB/s. At 5 frames: 3.1 MB/s.
- A model wants one still picture now and then, not video. So ask for the lowest frame rate offered and keep the
  first complete frame. Frame memory is bounded by the negotiated `dwMaxVideoFrameSize`, capped by us first.
- MJPEG needs far less bus but adds a decoder that reads untrusted bytes.
- Some cameras offer bulk instead of isochronous; simpler, not to be relied on.

## Power

A webcam may draw up to 500 mA. From the phone that needs `OTG_EN` with the current limit (`USB-AUDIO.md`); from a
powered hub or Y cable it does not. No over-current behaviour was tested.

## Testing and recovery

As in `USB-AUDIO.md`. No console while the camera is plugged: the result goes to the screen and is replayed to the
computer afterwards.

## First thing to show

Nothing camera-specific comes before host mode. The first is the VBUS register read in `USB-AUDIO.md`; the first
with a camera is reading its device descriptor (18 bytes, `bDeviceClass` expected `0xEF` for a UVC device with an
interface association, UVC 1.5). Harm: none beyond host mode itself.

**What would change the verdict:** host enumeration working, then one YUY2 frame received at low rate.
