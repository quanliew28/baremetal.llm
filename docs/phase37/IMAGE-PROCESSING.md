# Phase 37.11: pictures before a vision model (`crates/image-prep`)

Status: VERIFIED ON HOST. Not run on the phone, not wired to the chat, no camera frame has been through it.

## What it does

`prepare(&Frame, &Options) -> Rgb` turns RGB, RGBA, BGR, BGRA, YUY2 or NV12 (any stride) into upright, cropped, resized
RGB. That is what the image encoder takes today (`tui::engine::Picture`, `inference_core::vision`): raw RGB, at most
16 Mi pixels. The encoder chooses its own patch-grid size and resamples with antialiased bicubic, so nothing here aims
for that size; the default only caps the picture at 2 Mi pixels, as the web page does. Alpha is laid over white, as on
the page.

- Orientation: all eight EXIF cases, applied first; `then_mirrored` and `then_turned` add to it. The crop is in upright
  coordinates.
- Resize: area average to make smaller, bilinear (pixel centres, edges repeated) to make larger, each axis by itself,
  in whole numbers with one rounding at the end.
- Memory: the output, one input row, two rows of sums and a table of column weights. Input is read in place.
- EXIF: `exif_orientation` reads the orientation tag of a JPEG or a bare EXIF block. No other tag is read, kept or
  logged; `Debug` of a frame or picture shows its size only.
- Colour from a pair or square of YUV pixels is taken as it is (nearest), not interpolated.

## Colour defaults

`Yuv::default()` is BT.601, limited range. The frames meant are those of a USB camera (UVC). A stream with no colour
descriptor is taken by Linux (`drivers/media/usb/uvc/uvc_driver.c`, read on 2026-12-25) as sRGB colorspace with default
encoding, which V4L2 defines as BT.601 and limited range. A camera that sends a descriptor, or another source, may say
BT.709 or full range: pass what it says. Phone camera pipelines often give full range; no camera of this device has
been read, so that is not assumed. JPEG is full range BT.601, if a decoder is ever added.

## Limits

`MAX_SIDE` 16384; `MAX_INPUT_PIXELS` and `MAX_OUTPUT_PIXELS` 16 Mi; `DEFAULT_MAX_PIXELS` 2 Mi; EXIF directory
512 entries. All sizes are checked with checked arithmetic before anything is allocated.

## Decoders: none taken

Checked on 2026-12-25 with `cargo info` and a build for `aarch64-unknown-none` with default features off.

| Crate | Version | Licence | Builds without `std` | Limits | Fuzz targets | `unsafe` |
| --- | --- | --- | --- | --- | --- | --- |
| `zune-jpeg` | 0.5.19 | MIT, Apache-2.0 or Zlib | yes | width and height options | in the repository | SIMD, can be turned off |
| `zune-png` | 0.5.4 | MIT, Apache-2.0 or Zlib | yes | width and height options | in the repository | some |
| `minipng` | 1.0.0 | 0BSD | yes, no `alloc` either | caller's buffer | none found at `fuzz/` | none found |
| `png` | 0.18.1 | MIT or Apache-2.0 | no | | | |
| `jpeg-decoder` | 0.3.2 | MIT or Apache-2.0 | no | | | |

Refused for now:

- Nothing needs one. The web page decodes in the browser and sends RGB; cameras give YUY2 or NV12; the API as written
  takes no pictures.
- The phone has `panic = "abort"`. The README of `zune-jpeg` says panics are acceptable until reported, so a hostile file
  could stop the device.

If a source appears that only gives compressed pictures (an MJPEG-only camera, pictures in API requests), `zune-jpeg` and
`zune-png` are the candidates: default features off, pinned, dimensions capped, and fuzzed here first.

## Host cost

Apple M5, release build, 1920x1080 input, fastest of 30 runs, with a load average of about 150 from other work. These
are host figures, not the phone's, and likely worse than on an idle machine.

| Case | ms per input megapixel |
| --- | --- |
| RGB copy | 2.9 |
| RGB turned 90 degrees | 3.6 |
| YUY2 to RGB | 6.9 |
| NV12 to RGB | 6.4 |
| RGB to half size | 8.9 |
| NV12 to 512x288 | 13 |
| RGB to twice the size | 141 (35 per output megapixel) |
