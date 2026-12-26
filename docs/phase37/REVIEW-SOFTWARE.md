# Phases 36 and 37: independent review of the software

Date: 2026-12-25. Reviewed `integration/phase36-37` at `1edc63a8`. No code was changed. VERIFIED ON HOST or read in
the code; the phone was not touched. Scratch tests were run on a copy of the tree outside the repository.

## Findings, most severe first

### 1. critical: the spoken conversation never says the end of a reply; a one-sentence reply is silent

`drivers/audio/src/voice.rs:500` and `:519`, `kernel/src/voice.rs:120`, `crates/tui/src/app/web.rs:273`.
When a reply ends, the sentences that are complete only then (at least the last one) stay queued in the engine until
`web_speak` is called again (`SPEECH-SYNTHESIS.md` says so; the page does it). The voice turn calls `speak` once, at
submit. `busy()` is `web_busy()`, which is false with sentences still queued, so `play` takes the sound as whole, ends
the loudspeaker and the turn.

**CONFIRMED** with the real LFM3 model, calling what `Model` calls (`web_send`, `web_speak` once, tick until
`!web_busy`):

- "The capital of France is Paris.": 0 samples of sound, `more: true`.
- A three-sentence reply about the Moon: 312,960 samples, `more: true`.

`crates/tui/tests/lfm3_web.rs` hides this by calling `web_speak` a second time; `voice/tests.rs` uses a made-up model.
Fix: give `Assistant` an `unsaid()` (the engine's `spoken().more`) and have `play` call `speak()` again while
`!busy && unsaid`, before it may set `all`.

### 2. important: a question asked in the pause after a reply gets the previous reply's sound, and may then be cancelled

`crates/tui/src/app/web.rs:195-202`, `:225`, `:288`. While the question waits to cool, the engine is not touched, so the
previous `Talk` is still there and `web_said()` returns it. `voice.rs` then plays it as the answer. When the question is
sent, the talk is dropped, the sample count falls, and `voice.rs:514` (`samples < reply.used`) calls `stop`, which
cancels the new turn.

**CONFIRMED** for the App: with a cool-down set, after `web_send` and `web_speak`, `web_said()` had the old 312,960
samples and later fell to 0. The playing and the cancel are read from `voice.rs`, not run. It needs an old talk left in
the engine, which finding 1 leaves after most spoken turns. Fix: `web_send` drops the engine's talk, also when the
question is queued.

### 3. important: a revoked or replaced API key still gets an answer for a request already on its way

`crates/web-chat/src/server.rs:411` (`end_api`) aborts `State::Call` and `State::Answer` only. A request whose head was
admitted and whose body is still coming (`State::Body` with `Taker::Api`) goes on. Only silence for 10 s ends a body, so
a holder of the old key can send one byte every 9 s and hand over the request long after the revocation (256 KiB at
that pace is weeks). Ten such connections also keep the page and file transfers out.

**CONFIRMED** (test over the simulated wire): head and part of the body, `revoke` (200), the rest a byte each 9 s; 54 s
later the request reached `Model::post`.
Fix: abort `State::Body` with `Taker::Api` in `end_api`; give an API body a total time limit.

### 4. important: in the `client` role a lease without a usable router answers everyone on the network

`crates/web-chat/src/server.rs:470-474`: `only = self.net.gateway()`, and `None` means "answer all". A DHCP answer with
no router, or one outside the subnet (`Fault::BadGateway`), gives `None`. `NETWORK-SECURITY.md` says only the gateway is
answered (it documents the whole-subnet case for `static` alone). The access code is still needed; the page is plain
HTTP.

**CONFIRMED** (test): role `client`, lease `10.0.0.50/24` without a router; a host `10.0.0.99` got `200` for `/`.
Fix: outside the phone's own network, no gateway means nobody (unless `answer_all`).

### 5. minor: a question that fails to start makes voice read the previous reply as the answer

`crates/tui/src/app.rs:3186-3200`: when `start` fails (the context is full, for one), `submit_prompt` puts an error line
and `web_send` still returns `Ok`. `voice.rs:500` then calls `speak`, and `web_speak`, with nothing being written, says
the last reply that stands. **CONFIRMED** by trace, not run. Fix: `web_send` returns a refusal when nothing was started
or queued.

### 6. minor: the early check stops the download of the model's own encoder file

`crates/model-store/src/early.rs:85`. An `mmproj-*.gguf` has architecture `clip`, so it is judged `Cannot` and the
download pauses with "This phone cannot run a clip model", although pictures and speech need that file.

**CONFIRMED** (test on the real files): both `mmproj-LFM3-Omni-2B-Q4_0.gguf` and `-F16.gguf` give
`Cannot("... clip model ... unsupported architecture.")`. "Load it anyway" goes on; the file then still has to be moved
to `encoders/` under the expected name. Fix: judge `clip` as `Unknown`.

### 7. minor: other input takes away a picture or sound that waits for its question

- `crates/tui/src/app/web.rs:195`: `self.media = media` with `None` drops a picture taken with the phone's camera
  ("it goes with your next question") when a text question comes from the web page first.
- `crates/tui/src/app/camera.rs:78`: opening the camera while a page's question with a picture waits to cool drops that
  picture (`camera_drop`), and the question is then sent without it.

**CONFIRMED** by trace. Fix: refuse, or keep the media with the queued question.

### 8. minor: speech scheduled in the page cannot be stopped once the phone is done

`crates/web-chat/src/page.html:194`, `:293`. The pieces play through `AudioContext`; the button reads "Send" as soon as
the phone is no longer busy, and `hush()` runs only when `talk` goes to 0 or changes. Up to 120 s then play with no way
to stop them but leaving the page or sending something. **CONFIRMED** by reading. Fix: show Stop while `playing` is not
empty and call `hush()` from it.

### 9. minor: a long cooling pause turns voice off until the next boot

`drivers/audio/src/voice.rs:527`, `crates/pcm/src/conversation.rs:15`. A queued voice question is in `GeneratingText`
(120 s without progress). While it cools, `web_version` does not change: the note it hashes is the voice line, not the
countdown. A pause over 120 s therefore reaches `fail("a turn took too long")`, which sets `on = false`.
**PLAUSIBLE**: traced; I do not know how long the pause lasts on the phone after a hot reply. Fix: count a queued
question as progress, or make this a `refused`, not a `fail`.

## Checked and found right

- **Keys**: 24 bytes from the hardware generator; only the SHA-256 is kept; comparison looks at every byte; `Secret`,
  `ApiKey`, request and message types print no text; a new key needs the page's code; no key exists after boot.
- **API access**: off unless `bmllm.api=on` (else 404); key checked before body memory is reserved; `/health` alone is
  open; `Host` must be the phone's address and a foreign `Origin` is refused, so rebinding and cross-site requests fail;
  error bodies are fixed text.
- **Limits**: body, JSON depth, values and members, stops, answer size and queue are bounded. 250 KiB prompts (one word,
  text, special markers, CJK) were refused for the context in 4 to 71 ms, and one of spaces was taken in 129 ms (host).
- **One job, one chat**: a job parks the chat, resets the engine, and on every end cancels, resets, restores settings and
  chat; `sync_chat_tokens` does nothing meanwhile; send, open, delete, new, settings, benchmark, model load and stop end
  the job first. Parked states are used only by `restore_chat`, so a job cannot read another chat's state. I found no
  path that leaks text between a job and a chat.
- **Stop**: in the engine, cancel and reset drop the talk; a stop during a talk step ends the reply too. Talk queue (64),
  WAV (120 s), voice capture and resampled look-ahead are bounded and freed with the turn.
- **Q4_1**: the NEON kernel and the scalar reference gave the same bits in 3000 random cases (1 to 13 rows, 32 to 160
  columns, 1 to 3 tokens, any row start). Load offsets stay inside the 20-byte block; rows not divisible by 32 are
  refused by `WeightMatrix`; expert stacks in Q4_1 are refused in both the inspector and `moe.rs`.
- **Early check**: the real LFM3 text model is `Runs`; later parts of a split model are not refused for what only the
  first part knows.
- **`helper` role**: the gateway and name server are the computer on the cable, and only it is answered.
- **Existing behaviour**: `cargo test -j 3 --no-fail-fast -p openai-api -p web-chat -p pcm -p model-store -p net-fetch
  -p phone-audio -p tui -p backend-aarch64 -p backend-scalar`: 821 passed, 0 failed, 19 ignored. That is a debug
  build, in which the tests that need the LFM3 model skip themselves.

## Not checked

- Anything on the phone, timing against the watchdog there, or a real loudspeaker, microphone or browser.
- The page's piece-wise playback was read, not run.
- Chat history, files, WebDAV, USB disk and downloads beyond their existing tests; the phase 36 findings' fixes beyond
  what those tests and a reading of the server cover (finding 4 is a gap left in the fix of its finding 2).
- The camera's hardware side (`kernel/src/camera.rs`, drivers); `openai-api::client`.
- Two API clients at once was read (queue of one running and two waiting), not run.

## What was done about the findings (2026-12-25, by the integrator)

All in commit `06abcc98`, with tests on a computer.

| Finding | Done |
| --- | --- |
| 1 | Fixed: speech goes on until the reply's text is all said. Checked with the real model and a one-sentence reply. |
| 2 | Fixed: a new question forgets the speech before it. |
| 3 | Fixed: a revoked key ends the requests whose body is still coming, and a body has 60 s. |
| 4 | Fixed: a lease without a router answers nobody. |
| 5 | Fixed: an error when nothing was started. |
| 6 | Fixed: an encoder file is left to be downloaded. |
| 7 | Fixed: what waits is put aside and put back; the camera is refused while a question waits. |
| 8 | Fixed: Stop stays while sound plays. Not tried in a browser against the phone. |
| 9 | Fixed: a pause for cooling is not counted as silence. |
