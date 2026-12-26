# Speech detection

`vad::Vad` compares the energy of each frame with a noise floor that adapts. It does not know what speech is: any other
sound that is loud enough and lasts long enough counts.

## Configuration (`VadConfig`, with defaults)

| Field | Default | Meaning and limit |
| --- | --- | --- |
| `frame_ms` | 20 | 10, 20 or 40 |
| `start_ratio` | 8.0 (9 dB) | power over the floor that begins speech (the sensitivity) |
| `stop_ratio` | 3.0 (5 dB) | speech goes on above this; 1 to `start_ratio` |
| `min_power` | 1e-5 (-50 dBFS) | nothing quieter is speech; at most 1e-3 |
| `min_speech_ms` | 100 | shorter is nothing |
| `end_delay_ms` | 700 | quiet that ends an utterance |
| `pre_roll_ms`, `post_roll_ms` | 300, 200 | sound kept around it; post-roll at most the end delay |
| `max_utterance_ms` | 30 000 | at most 60 000 |
| `silence_timeout_ms` | 8 000 | 0 never; at most 600 000 |

Events carry sample positions counted from `new` or `reset`: `SpeechStart` (with the pre-roll, never before the last
utterance's end), `SpeechEnd` (with the post-roll), `TooLong`, `Silence` (once per quiet spell). The detector keeps no
sound: the caller's ring must hold at least the pre-roll plus the utterance, and `Ring::skip_to` drops what is earlier.

The floor starts at the first frame, at most -30 dBFS. It follows quieter frames fast, louder ones slowly in silence and
very slowly in speech. After `TooLong` it takes the current level as noise, so a new steady noise is reported once.
After speech, 40 ms of loud sound are needed to put the end off again, so that a key press does not.

## Tested on synthetic signals

These are not speech: tone bursts of 440 Hz in even noise, at 10, 20 and 40 ms frames.

- Found, within 80 ms of the expected edges: bursts at -40 dBFS in noise at -70, -20 in -60, -30 in -50, -25 in -40,
  -15 in -30.
- Not found, as meant: -55 dBFS in -90 (under `min_power`); -27 in -30 (too close to the noise).
- Nothing from 5 ms clicks at -10 dBFS five times a second (standing in for a keyboard) or one 40 ms burst.
- A 300 ms pause stays in one utterance; clicks after speech do not hold it open; long silence is told once.

Also the two sounds of `crates/tui/tests/data` (`france.pcm`, `platform.pcm`) between stretches of noise at -70 dBFS:
speech from sample 16 000 to 42 112 was reported as 14 720 to 44 480, and 16 000 to 75 819 as 13 440 to 77 120. Start
and end include the pre-roll, post-roll and whatever quiet the files have at their edges.

## Not tested

Real microphones, quiet or distant speech, real keyboard or room noise, music, leakage from the phone's speaker. The
defaults are starting values and are not tuned on recordings. No neural detector was compared.

Against leakage the conversation does not rely on this: it drops the microphone's sound while speaking
([VOICE-CONVERSATION.md](VOICE-CONVERSATION.md)).
