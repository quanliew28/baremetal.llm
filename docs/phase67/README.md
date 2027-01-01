# Phase 67: bounded factual memory

`context_memory::orbital::OrbitalMemory` keeps statements as text in an allocation made once at construction. The idea is from arXiv 2612.17084, sections 3.3 and 3.4. The paper does not publish its gates or scoring, so those here are our own.

## Deviations from the paper

- Recalled records go back into the prompt as quoted text. The paper re-prefills each record into keys and values in its original context. We do not rebuild K/V.
- A record holds only its statement, not the whole user turn or the text before it.
- RAM only. Records are not paged to disk.
- Selection does not use the model's attention.

## Behaviour

- **Splitting.** Newlines, `.!?` before a space, and Chinese stops end a statement. Nothing splits inside backticks or double quotes. Code lines (fenced, indented, or ending in `; { }`) are kept whole.
- **Gates.** Numbers, keys, UUIDs, paths, code symbols, dates, money, names, preferences, decisions and corrections, with English, Malay and Chinese cue words. Questions are not stored. Model statements are stored only with `store_model`.
- **Surprisal.** The slice is in token order and the memory has no token offsets, so a statement takes the share of the slice that matches its byte span. This is approximate.
- **Updates.** A statement shaped `subject is value` supersedes an older one with the same subject words, another value and the same or lower trust (system, user, tool, document, model). A one-word subject needs a possessive, a correction cue or a short figure or name on both sides. Superseded records are returned only for history questions.
- **Recall.** IDF over hashed terms. A match must reach a quarter of the question's weight, and hits must reach three quarters of the best score. One hop follows a rare term of a hit. At most 32 records.
- **Eviction.** Superseded first, then lowest gate score, then longest unused.
- **Rendering.** Records stand between `RECALL_OPEN` and `RECALL_CLOSE`. A zero-width space after `<` and `[` breaks marker and control-token spellings. This changes the bytes of such text, for example `Vec<u8>`, as the model sees it. It has not been checked against a real tokenizer.

## Measured

These are our own synthetic tests on the development Mac, not a benchmark, and no model was involved. Keys are "adjective noun code", all facts have the same form, and questions use the same words as the facts.

| Test | Budget | Records held | Right record first | Records returned |
|---|---|---|---|---|
| 500 facts | 1 MiB | 500 | 500 of 500 | 500 |
| 500 facts, over budget | 48 KiB, 200 records | 200 | 200 of 500 | 2775 |
| 200 facts, each corrected: current value | 1 MiB | 400 | 200 of 200 | not counted |
| 200 facts, each corrected: previous value | 1 MiB | 400 | 200 of 200 | not counted |

- Within budget, recall and precision were both 100%.
- Over budget, the 300 evicted facts were lost. Recall was 40% and precision 7% (200 right of 2775 returned), because a question about an evicted key returns records that share some of its words.
- Questions made of the word "code" and two unseen words: 0 of 100 answered.
- Questions with one known adjective, "code" and one unseen word: 100 of 100 answered with unrelated records. A higher match threshold would reject these, and would also reject real questions that carry extra words.

Reproduce:

```sh
cargo test -p context-memory --test orbital -j 3 -- --nocapture measure_
```

The other tests in the same file check Chinese, Malay, multi-hop, UUID and path cases as single examples. They give no rates.

## Limits

- Paraphrases and questions in another language than the fact do not match.
- A statement without a subject ("it is 5 now") supersedes nothing.
- Subjects must use the same words. "my phone" and "my phone number" are two subjects.
- A statement over `max_text` bytes is not stored.
- Only 20 distinct terms of a record are indexed, identifier-like ones first.
- `forget(id)` removes one record. Older values it replaced stay; `forget_matching` removes by content.
- Each observation and recall scans all records.
- `new` refuses a budget too small for `max_records` instead of shrinking it.
