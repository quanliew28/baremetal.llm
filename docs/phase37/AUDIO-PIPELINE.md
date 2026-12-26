# The sound pipeline (`crates/pcm`)

Date: 2026-12-25. VERIFIED ON HOST with made-up signals and the two `.pcm` files of `crates/tui/tests/data`. Nothing
here has run on the phone or been wired to a microphone, a speaker, the server or a model.

```text
frames -> frame::Reader -> stream::Receiver -> ring::Ring (stream rate, mono f32)
                                                   |
                         resample::Resampler to 16 kHz -> vad::Vad -> recording -> model (16 kHz)
model speech (24 kHz) -> [resample to 48 kHz] -> Ring -> playback
reply text -> sentence::Splitter -> speech model
conversation::Conversation decides when each runs
```

No part owns a clock, thread, socket or device. The caller passes bytes, samples and milliseconds.

## Parts

| Part | What it does | Limits |
| --- | --- | --- |
| `Ring` | mono samples, allocated once; positions, arrival times, overrun, underrun and gap counts | 1 to 2 880 000 samples (60 s at 48 kHz), 8 remembered gap marks |
| `frame` | the wire format, see [MICROPHONE-BRIDGE.md](MICROPHONE-BRIDGE.md) | 4800 samples a frame, 2 channels, 19 200 bytes of payload |
| `stream::Receiver` | drops frames of other streams and repeats, marks gaps, mixes to mono, pause and stop | one stream at a time |
| `convert` | i16 and f32, stereo to mono, gain up to 24 dB | |
| `resample` | [AUDIO-RESAMPLING.md](AUDIO-RESAMPLING.md) | |
| `vad` | [VOICE-ACTIVITY.md](VOICE-ACTIVITY.md) | |
| `conversation` | [VOICE-CONVERSATION.md](VOICE-CONVERSATION.md) | |
| `sentence` | pieces to speak from growing text | 16 to 1000 characters a piece, 200 by default |

## Rules

- A ring is `DropOldest` for live sound and `Refuse` for a recording. Either way the loss is counted.
- Time: `Ring::time_ms` goes from the arrival of the last push at the nominal rate. `Receiver::drift_ms` compares the
  sender's sample count with the caller's clock. Drift is reported, not corrected.
- Two streams are not joined by the receiver; the caller empties the ring (`clear`) or uses another for a new stream.
- A lost frame is not filled with silence. The ring carries a mark where it was.
- Nothing is stored beyond the ring. `clear` overwrites the samples with zeros.
- `Ring`, `Receiver`, `Vad` and `Resampler::process` do not allocate after they are made. `Splitter` grows one string up
  to the longest piece.

## Not done

DC removal, level normalisation, noise estimation as a filter, NEON or HVX, clock-drift correction, WAV writing.
