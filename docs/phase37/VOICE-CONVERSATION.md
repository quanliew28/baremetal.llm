# The voice conversation

`conversation::Conversation` is a state machine with no side effects. The caller gives it `handle(event, now_ms)` and
`tick(now_ms)` and does what the returned `Actions` say, in the order of its fields: stop playback, stop the model,
discard the recording, open or close the microphone, submit the recording, ask for permission.

## A turn

`Idle` -> `TalkPressed` -> (`RequestingPermission` ->) `Listening` -> `TalkReleased` (hands-free: `SpeechEnd`) ->
`EndpointDetected` -> `Submitted` -> `Transcribing` -> `Transcribed` -> `Thinking` -> `TextStarted` -> `GeneratingText`
-> `SpeechQueued` -> `GeneratingAudio` -> `PlaybackStarted` -> `Speaking` -> ... -> `Idle` (hands-free: `Listening`).

- `SpeechQueued`: sound was put in the playback queue. `PlaybackDone`: the queue has played out; if the reply is not
  complete the state goes back to `GeneratingAudio`.
- `ReplyDone`: nothing more will be made. The turn ends once what is queued has played.
- With the LFM3 model, which hears and answers at once, send `Submitted`, `Transcribed` and `TextStarted` as the engine
  starts.
- `Progress` (a token, a block played) restarts the time limit.

## Modes and the microphone

- Push-to-talk is the default. `HandsFreeOn` turns hands-free on; the machine turns it off on `Cancel`, `Failed`,
  `MicLost`, `PermissionDenied`, `Silence` and every return to `Idle`. A long silence never leaves the microphone on.
- Half-duplex: `accepts_sound(now)` is true only in `Listening`, and not within the tail (500 ms) after `Speaking`.
- `capture_active()` is what an indicator shows. It is true whenever `accepts_sound` can be, and in hands-free mode also
  while the sound is being dropped, because the microphone is still on.
- Only the talk button interrupts a reply (`Interrupted`, then `Listening` after `CancelDone`). The tail applies there
  too, so up to 500 ms after the press can be lost; show "listening" from `accepts_sound`.
- `turn()` goes up with each recording. The caller drops reports that belong to an earlier one, and calls `Vad::reset`
  when a new one begins.

## Time limits

| State | Limit | Then |
| --- | --- | --- |
| RequestingPermission | 30 s | Idle |
| Listening | 70 s | Idle, recording discarded |
| EndpointDetected | 5 s | Error |
| Transcribing | 60 s | Error |
| Thinking, GeneratingText, GeneratingAudio | 120 s without progress | Error |
| Speaking | 70 s without progress | Error, playback stopped |
| Interrupted, Cancelling | 10 s | Idle |
| Error | 10 s | Recovering |
| Recovering | 10 s | Idle |

`PlaybackFailed` goes to `Error` at once. `Reset` goes to `Idle` from anywhere.

## Tested

All 13 states against all 26 events in a table; every state reaches `Idle` by time alone; 400 000 random events keep
the indicator in step with the microphone actions and never accept sound while speaking. Host only; no real playback.

## Wired up: the phone and the companion page

The phone speaks a reply a sentence at a time ([SPEECH-SYNTHESIS.md](SPEECH-SYNTHESIS.md)). The companion page
(`tools/companion`) has its own copy of these states in JavaScript; it does not use this crate. It asks for speech as
soon as the question is sent, schedules the pieces back to back, stops them at once on Talk or Stop, goes from
`speaking` back to `generatingAudio` when it has run out before the next piece is there, and shows capture, upload,
first word, first sound and the pauses.

Tested: the page's functions in node, and the page in headless Chromium against a fake phone with a tone for a
microphone. Not tested: a real microphone, loudspeaker or browser permission, and not with the phone.

## With the phone alone: `bmllm.voice=on`

Whole turns have run on the phone (2026-12-25), but **no spoken question has been answered rightly yet**: tried only with a
clip from a computer's loudspeaker, weaker than the room ([`HARDWARE-VALIDATION.md`](HARDWARE-VALIDATION.md)). Default off.

`phone_audio::voice` (`drivers/audio/src/voice.rs`) holds the turn; `kernel/src/voice.rs` gives it the audio DSP, the
chat and the screen, and is called once a turn of the main loop. It uses `Conversation`, `Vad` and `Resampler` of `pcm`.

| | Buttons | Serial console |
| --- | --- | --- |
| Start listening; send what was said | volume up | `talk` |
| Stop: the listening, or the reply and its sound | volume down | `hush` |
| Stop the reply (no new recording) | volume up while it answers | `talk` while it answers |

`bmllm.voice=on` also turns the buttons on. Nothing listens without a press; there is no hands-free mode.

A turn: press, the DSP is started if it is not up, the microphone opens, speech ends by the detector or a second press
(at most 30 s; 8 s of nothing sends nothing), the recording goes to LFM3 as the companion page's does (`web_send` with
"Answer what is said.", then `web_speak`), and the reply's sound is played as it grows. The text is on the chat screen.

- **Shown:** a line above the composer and, while the microphone is on, a red bar at the top, drawn again every turn.
  The console says `MICROPHONE ON` and `OFF`.
- **One at a time:** the microphone is closed before the loudspeaker opens; the type that holds them allows only one.
- **Protection:** that of [INTERNAL-AUDIO.md](INTERNAL-AUDIO.md): loudspeaker only, boost off, gain 0, -40 dB, the
  limiter, the protection bits before every block, the level read back ten times a second, reset on every way out. One
  reply plays at most 120 s. Fed nothing for 30 s, the loudspeaker closes, and opens again if more comes.
- **Failure:** the DSP, the microphone or the loudspeaker failing says `Voice is off: ...` once and turns voice off until
  the next boot. A model that will not (none loaded, busy) ends the turn only.
- **The DSP** is started at the first use and stopped before a restart, not when idle: it cannot be started twice in one boot.
- **Sound** stays in memory and is dropped when the turn ends; none is logged or stored.

### What holds the main loop

| | How long (estimates from the waits in the code, not measured) |
| --- | --- |
| starting the DSP, first use | seconds |
| opening the microphone | about 0.1 s |
| opening the loudspeaker | under 1 s |
| closing either | some ms; up to 3 s if the DSP does not answer |
| a turn while listening or speaking | under 20 ms |

The microphone's first 0.3 s is dropped while its filter settles.

### Long steps of the model

While the model computes, the loop does not turn. The hook between layers feeds the loudspeaker from 0.5 s of sound kept
ready, checks it and reads the buttons. The DSP holds at most 160 ms, so a step of the model that neither turns the loop
nor reaches the hook for about 100 ms leaves a gap (silence; the protection is not affected). Whether the speech steps
reach the hook, and how often, is **not measured**: expect gaps in the first try.

### Not verified

Everything on the phone: that the DSP stays up between turns, that capture and playback open again and again, the bar and
the line on the screen, the detector with a real microphone (ADC gain 20), whether the reply can be heard at all at
-40 dB, gaps, the buttons during a step, and how long a turn takes.

## The owner's own voice, 2026-12-25 (VERIFIED ON BARE-METAL DEVICE)

Image of commit `d56a4544`, LFM3-Omni-2B, started and sent with the volume buttons by the owner: four rounds, four written
replies (226, 31, 44 and 31 letters), which the owner says fit the questions. No words were kept. Speech reached -27 to -33 dBFS
in half a second against -45 dBFS of quiet. The replies were also sent to the loudspeaker without an error, and the owner heard
nothing: **the spoken reply is not verified.**
