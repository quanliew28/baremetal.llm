# The phone's own microphone and loudspeaker

Date: 2026-12-25. **VERIFIED ON BARE-METAL DEVICE**: the microphone records and follows a test tone's level; the
loudspeaker's amplifiers take sound. **The owner heard nothing from the loudspeaker (2026-12-25), at the ceiling below: whether it makes any sound is not known.** Results:
[`HARDWARE-VALIDATION.md`](HARDWARE-VALIDATION.md).

The first version of this document said the way was closed. That was wrong: it looked at Linux v6.12 alone. HakiOS for
this phone (`xiongnemo/hakios-alioth`) reports speakers and microphone working, with the audio DSP started through the
secure world with the phone's own signed firmware. We take facts from it (addresses, values, order, timing) and none
of its code.

## Parts

| Part | What |
| --- | --- |
| `drivers/audio` (`phone-audio`) | SoundWire master, WCD938x microphone path, TX and VA macros, I2C by hand, CS35L41, limiter, the steps. Over a `Bus` trait |
| `platform/alioth/src/audio.rs` | the registers it names and no others, the timer, a red bar on the screen, the panic mute |
| `kernel/src/audio.rs` | the boot words, and the adapter from the audio DSP's `lpass_dsp::audio::Audio` |

The audio DSP (votes, clocks, streams) is the other half (`crates/lpass-dsp`). Without it the microphone steps and speaker
steps 3 and 4 touch nothing. **Speaker steps 1 and 2 need no DSP.**

## Chips and wires

- Amplifiers: two CS35L41 (revision B2 expected), I2C on GPIO119/120 (serial engine 3's pins, driven by hand), address
  `0x40` earpiece, `0x41` loudspeaker, shared reset GPIO114. Sound on the tertiary MI2S port `0x1004`, data line 1:
  GPIO133, 135, 137. **The earpiece amplifier is never powered up.**
- Microphone: WCD938x codec (reset GPIO32), SoundWire master `0x03230000` (version 1.5.1) on LPASS pins 0, 1, 2, TX macro
  `0x03220000`, VA macro `0x03370000`, ADC1, decimator 0, port `TX_CDC_DMA_TX_3` (`0xb037`).

## The steps

Nothing happens without a boot word. Every step says on the console what it will touch before it does, stops at the first
surprise, and puts back what it changed. Run them in order.

| Boot word | Touches | Good result |
| --- | --- | --- |
| `bmllm.mic=1` | DSP votes and TX clocks; **reads** the macros, the SoundWire version and GPIO32 | values printed, version `0x0105....` |
| `bmllm.mic=2` | + GPIO32, LPASS pins 0-2, TX macro clocks, SoundWire master | the codec's device number and chip id |
| `bmllm.mic=3` | + codec set-up, ADC1, decimator 0, the DSP's capture | a level in dBFS each second, never samples |
| `bmllm.mic=4` | as 3 | 16 kHz mono `pcm` frames of 20 ms to the voice conversation |
| `bmllm.speaker=1` | GPIO119/120, GPIO114 | both ids `0x35a40`, revision `0xb2` |
| `bmllm.speaker=2` | + every amplifier setting, muted and off | "both set up, muted and off" |
| `bmllm.speaker=3` | + MI2S pins and port, loudspeaker powered | 1 kHz for 1 s, very quiet or inaudible |
| `bmllm.speaker=4` | as 3 | speech of at most 10 s |

`bmllm.mic_secs=` sets the listening time (10, at most 30 s).

The registers of the LPASS are read only after the DSP has acknowledged both votes (`LPASS_HW_MACRO`, `LPASS_HW_DCODEC`)
and both TX clocks (`0x30c`, `0x30d`); without that the adapter gives everything back and nothing is read. This is
enough on this phone. A register without its clock hangs the bus, so run
`mic=1` only with the watchdog armed.

## Loudspeaker protection

A speaker can be damaged for good. **The vendor's protection firmware is not loaded**: there is no model of cone travel or
coil temperature here. The amplifier plays its I2S input directly.

What holds the level down (no caller can change any of it):

| Where | Limit |
| --- | --- |
| amplifier | boost off, analog gain code 0 (lowest), digital volume -40 dB, 30 ms soft ramp, raised from -76 dB in 6 dB steps |
| software | 2nd-order high-pass at 500 Hz, peaks at -12 dBFS, rms at -20 dBFS per 10 ms (gain only goes down), tone 1 s at -20 dBFS with 100 ms ramps, speech 10 s |
| watched every 10 ms | over-temperature and its warning, output short, boost short, under- and over-voltage; any one ends the sound |
| watched every 100 ms | volume, gain and boost read back as set |
| on any error or cancel | the reset line is pulled low first, then the registers are muted |
| on a panic | `platform_alioth::audio::quiesce()` pulls the reset low (needs the wiring below) |

Sound is fed no more than 30 ms ahead of what plays, so the checks keep pace with it.

**What is not there:** excursion and temperature modelling, per-unit calibration, the factory trims (not applied), any
protection while the kernel is hung (the queued sound is at most tens of milliseconds, then the port runs dry), and
knowledge of what a restart does to GPIO114. Whether the amplifier runs with its boost off on this board is not verified:
if it does not power up, step 3 stops.

**The highest level we consider safe, and why.** The ceiling above: -40 dB digital at the lowest analog gain, peaks at
-12 dBFS, so 52 dB under what the output gives at full scale there. Even if full scale reached the whole battery voltage
(about 4.4 V peak, assumed), the peaks would be near 11 mV, far below one milliwatt into a few ohms. It may well be too
quiet to hear in a room. **No step goes louder. Do not raise it without the protection firmware running.**

Android, for comparison (read from the phone's own files, which stay out of the repository): its tuning runs the speakers
through the amplifier's DSP with an excursion limit, a coil-temperature limit and calibration, and with the analog gain
near the top of the range. It can be that loud only because of that. Ours has none of it and stays far below.

## Microphone rules

Off unless `bmllm.mic=` asks. A red bar and `MICROPHONE ON` while it listens. No sample is logged or kept: step 3 says
levels, step 4 hands frames on and clears its buffer.

## Sources and where they disagree

- HakiOS: `hakios.mic.c` (as patched for this phone), `hakios.speaker.c`, `hakios.sound.c`. No licence stated in the
  files: facts only.
- The phone's device tree: the chips, pins, supplies, mic bias 2750 mV, the SoundWire version and device id.
- Linux v6.12 `cs35l41.h`, `cs35l41-lib.c`, `cs35l41.c`: register names, the B2 errata, the volume and gain fields.
- The device tree names function `func2` for the codec's reset pin (GPIO32); HakiOS drives it as a plain GPIO and reports
  the codec answering. We follow HakiOS.
- The mic file's comments name another phone (redwood, reset on GPIO83); its alioth patch gives GPIO32, which the device
  tree confirms.
- HakiOS always plays through the protection DSP. The direct path used here is from Linux's register layout and has **not**
  been run by anyone we know of on this board.

## Not done

Headset, digital microphones, the other ADCs, the earpiece, loudness above the ceiling, the protection firmware, factory
trims, interrupts, voice conversation wiring of steps `mic=4` and `speaker=4`.
