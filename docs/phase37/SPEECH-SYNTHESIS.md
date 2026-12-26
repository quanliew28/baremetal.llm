# Spoken replies, a sentence at a time

Date: 2026-12-25. The voice is LFM3-Omni-2B's own (`crates/inference-core/src/speech.rs`): English, one female voice,
24 kHz. HOST TESTED with the real files. Not run on the phone since this change.

## How it works

`Engine::speak_along` is asked while a reply is written. The engine cuts the tokens into sentences
(`pcm::sentence`, at most 200 characters) and, as soon as one is complete, says it before writing more; then it writes
on. Each sentence has a speech session of its own. There is one engine, so writing and speaking take turns.

Saying a complete sentence first is the order that has every piece ready soonest: piece *k* needs the text up to its
end and the speech of pieces 1 to *k*, and this order does nothing else before it. The cost is that the text on screen
waits while a sentence is made.

The sound of one reply is one WAV file that only grows. The routes are those there were:

- `POST /api/speak` while a reply is written: say it as it comes. When nothing is being written: say what is left of the
  reply just written, else say the last reply.
- `GET /api/said`: the whole file made so far. A reader keeps count of the samples it has and takes the rest, so no
  piece is played twice and none is lost, also when an answer does not arrive.
- `GET /api/chat`: `talk` (goes up with each reply spoken), `samples` made, `more` to come, `cut` (something was left
  unsaid), `speaking`, and `said` as before (set only when the sound is whole, so the phone's own page behaves as it
  did).

When the reply is whole and sentences are still to be said, the phone waits for `POST /api/speak`, which the
companion page sends at once. No change to the kernel or the routes was needed.

Fetching the whole file each time sends the early sentences again: for *n* sentences about *n*/2 times the file, over
USB.

## Limits and ways out

| What | Limit |
| --- | --- |
| a sentence | 200 characters, 400 prompt tokens, 60 s of sound |
| sentences waiting | 64 |
| sound of one reply | 120 s (5.5 MiB); then the rest is left out and `cut` is true |
| one step | a sentence's prompt, or 80 ms of sound, or turning a sentence's codes into sound |

Stop, a new question, a new or another chat and a reset take the sound away. A stop while a reply is written and spoken
ends both. A sentence the model says nothing for is passed over; another error ends the speech and the reply goes on.
A job of the chat API that begins between the end of a reply and the next `/api/speak` drops what was not yet said.

## Same as the whole speech?

Sentence by sentence, said while writing or after it, gives the same bytes (tested with a clock that stands still, so
that the random choices repeat). It is **not** the sound of saying the whole reply as one text, which the engine no
longer does: each sentence starts afresh, so intonation does not carry over. Heard back by the model, a three-sentence
reply of 19.6 s was written down right but for "27.3" heard as "12.3".

## What the first sound waits for (HOST, Apple M5, 4 threads; other work was running)

`cargo test -p tui --release --test lfm3_voice what_the -- --ignored --nocapture`

| | time |
| --- | --- |
| encoding a sound of 1.6 s / 3.7 s | 41 to 63 ms / 163 to 204 ms |
| first token after that sound | 0.38 to 0.56 s / 1.0 to 1.4 s |
| whole reply of three sentences, text only | 2.7 to 5.5 s |
| a sentence's prompt | 0.35 to 0.8 s |
| speech per second of sound | 0.71 to 1.25 s for sentences (two runs) |

In pieces, one run:

| Reply | first sound | sentences ready at | pauses |
| --- | --- | --- | --- |
| Moon, three sentences (19 s) | 5.5 s | 5.5, 12.1, 16.5 s | 0.45 s |
| sleep tips, five sentences (21 s) | 4.4 s | 4.4, 6.8, 10.6, 14.1, 17.7 s | none |

In the same run the whole Moon reply took 2.7 s to write and 13.8 s to say as one text, so waiting for all of it would
have given the first sound at about 16.5 s.

## On the phone: an estimate, not a measurement

The phone writes about 14 tokens/s and took 3.6 s for 2.5 s of speech (`docs/lfm3/REPORT.md`): **slower than the sound
plays**. Then pauses between sentences cannot be avoided, whatever the order: a sentence of 5 s takes about 7 s to
make while the 5 s before it play. The only way without pauses is to hold the sound back until nearly all is made.
The choice here is the early first sound: for a reply of 20 s with a first sentence of 6 s, about 10 s instead of
about 33 s. The page shows the pauses it had. To be measured on the phone.

## Text normalisation

Only the marks `* # ` |` are removed. Numbers, abbreviations, Chinese and Malay are left to the model; the voice is
asked for American English and nothing else was tried. No other voice or speech model was evaluated.
