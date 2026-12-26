# The microphone bridge: what travels

Sound captured by a computer's browser is HOST-ASSISTED capture, not the phone's microphone.

Two ways, of which only the first is in use:

1. **A whole recording**, sent through the companion page to the phone's `/api/sound` as it is today (below). No
   streaming speech recognition: the phone gets the sound when the person stops.
2. **Frames** (from "A frame" on). The receiving side is in `crates/pcm` (`frame`, `stream`), VERIFIED ON HOST. No page or
   server route sends or takes them yet.

## The page on the computer

Browsers give a microphone only to a secure page. The phone's page is plain HTTP, so it gets none;
`http://127.0.0.1` counts as secure. No browser protection is switched off.

```sh
python3 tools/companion/companion.py            # or: ... companion.py 10.0.0.7 --port 9000
# then open http://127.0.0.1:8737/ and type the code from the phone
```

```text
microphone -> AudioWorklet -> 16 kHz mono i16 -> page -> 127.0.0.1 (companion.py) -> USB network -> phone
```

### What the companion does

- Listens on 127.0.0.1 only. The phone's address is an IPv4 literal; nothing is looked up.
- Serves the page and `/worklet.js`, and forwards only: `GET /api/chat`, `/api/said`; `POST /api/send`, `/api/stop`,
  `/api/new`, `/api/speak`, `/api/picture`, `/api/sound`, each with its known number parameters.
- `Host` must be `127.0.0.1:PORT` or `localhost:PORT` (421), so a name made to point at this computer gets nothing.
  An `Origin` must be its own, a `POST` must have one, and `Sec-Fetch-Site` from another site is refused (403).
- Sends the phone only `Host`, `X-Code`, `Content-Length` and `Connection`. The phone's headers are not passed back.
- Keeps and logs nothing of the code, sound or pictures. It writes no files.
- Limits: 16 connections, 6 of them at the phone; a body of 64 KiB; an answer of 4 MiB (chat) or 8 MiB (sound);
  15 s for one read or write, 90 s for a whole request, 5 s to reach the phone and 30 s of silence from it.

The phone's code is what keeps another user of the same computer out: anyone on it can reach 127.0.0.1. The hop from
the computer to the phone is plain HTTP, as for the phone's own page.

### What the page does

- **Push-to-talk** by default: hold the button or Space, or press once to start and once to stop (also what a screen
  reader's activation does). **Hands-free** only after its own switch; a pause of 0.8 s sends, and 30 s without speech
  turn it off. Speech is found by loudness above the room's noise, which a noisy room can fool.
- The tracks are open only in `requestingPermission` and `listening`, and are stopped, not muted, otherwise: after a
  recording, on Cancel, on an error, when the page is hidden or left. The red lamp is read from the tracks themselves.
  This differs from `crates/pcm`'s machine, which keeps the microphone on between hands-free turns: here each turn
  opens it again, 500 ms after speech from the reply.
- The AudioWorklet collects blocks of 512 samples; the page resamples the whole recording with a windowed-sinc low-pass.
  Tested with tones from 48, 44.1, 96 and 22.05 kHz: up to 6.5 kHz within 0.2 dB, from 8.5 kHz below -60 dB.
  At most 60 s; then it is sent.
- The reply appears as it grows. The page asks `/api/speak` as soon as the question is sent, fetches `/api/said` each
  time there is more sound and plays the new samples right after the ones before
  ([SPEECH-SYNTHESIS.md](SPEECH-SYNTHESIS.md)). Pressing Talk stops the playing and the phone's work.
- **Write down what I say** and **Translate what I say into English** send the next recording with that question
  ([SPEECH-RECOGNITION.md](SPEECH-RECOGNITION.md)).
- One function, `deliverSound`, knows how sound travels. Frames can replace it.
- Times shown: capture (the recording's length), upload (until the phone took the message), then first word and first
  sound, counted from then, and the pauses between pieces.

### Tested, and not

VERIFIED ON HOST, against a fake phone: `python3 -m unittest test_companion` in `tools/companion` (23 tests, one of
which runs 29 tests of the page's functions in node).

In a headless Chromium: `node tools/companion/drive_chromium.mjs <chromium>`. There `getUserMedia` is **replaced by a
synthetic tone and picture**, because the real call never returned in headless Chromium on the Mac used, fake devices
included. It covers the worklet under the page's policy, what is sent, the states, stopping of tracks and lamps.

Not run: on the phone. Not tried by any person: a real microphone or camera, the browser's permission question, the
choice of device, unplugging one, Safari or Firefox, a screen reader, hands-free in a real room.

## A frame

A header of 36 bytes, then the payload. All numbers are unsigned and little-endian.

| Offset | Bytes | Field | Value |
| --- | --- | --- | --- |
| 0 | 4 | magic | `PCM1` (50 43 4D 31) |
| 4 | 1 | version | 1 |
| 5 | 1 | flags | bit 0: end of stream; the other bits 0 |
| 6 | 1 | encoding | 1: signed 16-bit little-endian |
| 7 | 1 | channels | 1 or 2, interleaved |
| 8 | 4 | stream id | given by the phone for this recording |
| 12 | 4 | sequence | 0 for the first frame, then one more each frame |
| 16 | 8 | sample time | samples of one channel before this frame, from 0 |
| 24 | 4 | rate | 8000, 16000, 22050, 24000, 44100 or 48000 |
| 28 | 4 | sample count | of one channel: 1 to 4800; 0 only with the end flag |
| 32 | 4 | payload length | sample count × channels × 2 |

The end mark is flag bit 0 on the last frame, which may be empty.

## Sending from an AudioWorklet

```js
function frame(stream, sequence, time, rate, samples /* Float32Array, mono */, end) {
  const out = new DataView(new ArrayBuffer(36 + samples.length * 2));
  [0x50, 0x43, 0x4d, 0x31, 1, end ? 1 : 0, 1, 1].forEach((b, i) => out.setUint8(i, b));
  out.setUint32(8, stream, true);
  out.setUint32(12, sequence, true);
  out.setBigUint64(16, BigInt(time), true);
  out.setUint32(24, rate, true);
  out.setUint32(28, samples.length, true);
  out.setUint32(32, samples.length * 2, true);
  samples.forEach((s, i) => {
    const v = Math.round(Math.max(-1, Math.min(1, s)) * 32768);
    out.setInt16(36 + i * 2, Math.min(32767, v), true);
  });
  return out.buffer;
}
```

A worklet gives 128 samples at a time: collect 20 ms (960 at 48 kHz) before a frame. Send the context's `sampleRate`
as it is, the phone converts. If the sender drops sound, it still advances `sequence` and `time`, so the phone sees the
gap.

## What the phone does with them

| Frame | Result |
| --- | --- |
| no stream open, or after the end | `Closed`, dropped |
| another stream id | `Stale`, dropped |
| another rate or channel count | `Format`, dropped |
| a sequence or sample time already passed | `Repeated`, dropped |
| a sequence or sample time skipped | taken; the gap is counted and marked in the ring |
| a bad header | the reader stays in error: close the connection, start a new stream |

The reader takes the bytes in pieces of any size, so frames may be in one long request body or one request each. The
transport is not chosen or measured. It needs the pairing code and the `Host` and `Origin` checks the web page has; the
frame itself carries no authentication. Stream ids must not be reused while the phone runs.
