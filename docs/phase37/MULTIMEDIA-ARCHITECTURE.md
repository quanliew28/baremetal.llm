# Sound and pictures: how the parts fit

2026-12-25. What was tested where is in [`HARDWARE-VALIDATION.md`](HARDWARE-VALIDATION.md).

```
 browser page ── WAV, picture ──┐                       ┌── /api/said ── browser
 (host-assisted)                v                       │
                          tui: one turn at a time ──────┤
 phone's microphone             ^     │                 │
  codec ─ SoundWire ─ LPASS ─ DSP ─ phone-audio::voice  └── phone-audio::voice ─ DSP ─ amplifiers ─ loudspeaker
                                ^     v
 phone's camera           LFM3 encoders, language model, voice (CPU)
  sensor ─ CSIPHY ─ CSID ─ IFE-lite ─ memory ─ isp ─ picture
```

| Part | Does | Knows no hardware |
| --- | --- | --- |
| `crates/pcm` | rings of samples, resampling, mixing, voice detection | yes |
| `crates/image-prep` | checks, turns, scales pictures; the still of a browser camera | yes |
| `drivers/audio` (`phone-audio`) | codec, SoundWire, decimator, amplifiers; the spoken turn | reaches registers through a trait, so it runs against a model on a computer |
| `crates/lpass-dsp` | loads the phone's own signed audio firmware, talks to its services | the same |
| `drivers/camera` | power, sensor tables, receiver, exposure, development of the raw picture | the same |
| `platform/alioth`, `kernel` | the real registers, memory and boot words | no |

## Who owns what

- One turn at a time: a sound or a picture belongs to the question it goes with, and is dropped with it.
- The DSP and the camera write only to buffers set aside for them, behind their own SMMU entries. The buffers are wiped
  after use. A device that was not proven stopped keeps its buffer.
- Everything is polled in short steps from the main loop, so the screen, the cable and the watchdog go on.
- A fault, a frozen loop and a restart all stop the microphone, the loudspeaker and the camera first.

## Boot words

All off without their word: `bmllm.voice=on`, `bmllm.camera=on` (with `bmllm.cam_sensor=wide|front|ultra|macro`), and the
test steps `bmllm.mic=`, `bmllm.speaker=`, `bmllm.adsp=`, `bmllm.cam=`. The microphone and the camera also need a press each
time, and a red mark shows on the screen while either is on. Nothing recorded leaves the phone.

An image that can use them holds the phone's own firmware and camera tables. **Such an image must not be shared.**
