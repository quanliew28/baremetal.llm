# Writing down and translating speech

Date: 2026-12-25. There is no separate recogniser: LFM3-Omni-2B hears the recording and answers a prompt about it.
HOST TESTED. This is **recognition of a whole recording**, not streaming: there are no partial results, and at most
60 s. No `start_session`/`accept_audio`/`partial_result` interface was built.

## The prompts

The companion page's buttons send, with the next recording: "Write down exactly what is said." and "Translate what is
said into English."

## What the model gave (greedy, one run)

`BMLLM_SAY_DIR=<dir> cargo test -p tui --release --features cjk --test lfm3_tasks -- --ignored --nocapture`. The clips:
two of the repository (`crates/tui/tests/data`), and four made with macOS `say` (Samantha, Tingting, Amira) and not
kept. **Synthetic, clean voices; no person, no noise.** Real speech will be worse.

| Clip | Write down | Translate into English | Other targets |
| --- | --- | --- | --- |
| platform (English) | right | (same, right) | Malay good; Chinese cut off after "火车到机场的" |
| France (English) | right | (same) | Malay fair; Chinese gave English back |
| English, `say` | right | (same) | Malay fair; Chinese cut off after "请在周五下午之前" |
| Chinese, `say` | right (no final stop) | **wrong day and time**: "before 5 PM on Sunday" for before Friday afternoon | Malay garbage |
| Malay, `say` | **garbage** (mostly Japanese script) | **unrelated** | **wrong** |
| English with Malay words | nearly: "Lep is too" for "lepas tu", "Ahmed" | cut off | Malay fair, the time wrong |

Asked a second time in the same chat ("follow-up"), translating the platform, France and English clips into Chinese
worked where the first-turn prompt did not. The follow-up "write down" after an answer repeats the answer when the
answer was not the words.

So: English writing down is usable; Chinese writing down worked on one clean clip; **Malay is not understood** from
this voice; translation is unreliable and can be confidently wrong. Word and character error rates were not measured:
six clips are too few.

## Other recognisers

Not implemented and not measured. Whisper (MIT licence, multilingual including Malay and Chinese) is the obvious
candidate where LFM3 fails; it needs its own encoder, decoder, mel front end and tokenizer here, and its accuracy,
size in memory and speed on the phone are unknown. Android's recogniser and Vosk rely on Android or Linux and are not
reusable on bare metal as they are.
