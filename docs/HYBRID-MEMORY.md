# Hybrid memory

Experimental. `hybrid` is [`horizon`](HORIZON-KV.md) with [factual memory](phase67/README.md) beside it. **Only the Android app stores and recalls the records.** On the command line, in the terminal screen and on bare metal the mode is accepted and behaves as `horizon`. The parts are tested on their own. No model was measured with both, so whether the combination helps is open.

## One place per token

```
0 ........ sinks | pages ............................ | window ...... now
kept exactly     | quantized, retrievable, or dropped | exact
```

A token leaves the window into a page. When the pages reach their budget the oldest page is deleted and its tokens are counted as dropped. At any time a token is in the sinks, one page or the window, never in two.

| Question | Answer |
|---|---|
| How do exact facts override old ones? | Factual records are text. A correction replaces the record; the text is put into the prompt and read exactly, in the window. KV rows of the old statement are not changed, so the model can still see traces of it. |
| How does retrieval compete for slots? | `--top-k-pages` is a fixed number per layer. Pages that are not chosen are not read. |
| When is text better than KV? | For names, numbers and corrections, and after the page that held them was dropped. |
| How is the controller kept cheap? | Choices last for a refresh interval and the index has a fixed size. |

Pages keep their true distance to the query.

Factual records overlap with the KV of the sentence they came from. That is intended, since they are a quotation in the prompt.
