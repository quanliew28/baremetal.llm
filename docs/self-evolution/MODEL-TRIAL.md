# Can a local model make and change apps?

VERIFIED_HOST only: run on a Mac, greedy. The builder's design was frozen at commit
`56a846f2` before the unseen requests were run. The times were taken on a loaded computer and are not results.

    bmllm app-trial MODEL tools/self-evolution/requests-2.txt

Two sets of 30 requests: 10 new apps and 20 changes (7 with a ready part, 5 to the look, 8 that need the model's own
words or code). Each result is judged by a trusted test that neither the model nor the builder sees.

- `requests.txt` was used while the builder was designed. Its numbers are flattering.
- `requests-2.txt` was written by another worker and was not looked at before the freeze. **Its numbers are the ones to quote.**

| Unseen requests | Passed | Worked, with more changes than needed | Failed |
|---|---|---|---|
| LFM3-Omni-2B Q4_0 | 16 of 30 | 1 | 13 |
| Qwen3.5-0.8B Q4_0 | 8 of 30 | 1 | 21 |

On `requests.txt`, which the design was tuned on: LFM3 24 of 30 and 3 with more changes than needed; Qwen3.5 12 of 30
and 3. With no model at all, all 20 change requests fail.

Repeated with LFM3 on the unseen set at the code of 2026-12-26 08:15: greedy gave the same result for each of the 30
requests. Sampled at temperature 0.7 (top 40, 0.95), which the launcher does not do, two runs passed 16 and 14, with 1 more
each that changed more than needed.

By kind, on the unseen set LFM3 passed 8 of 10 new apps, 4 of 7 ready parts, 1 of 5 looks and 3 of 8 of its own.

## What this means

- LFM3-Omni-2B is the model for app making. It is right about half of the time on requests it was not prepared for.
- A new app is a template that comes along, chosen by the model, sometimes with ready parts. The model does not write
  whole programs.
- A wrong result still compiles and passes the app's own tests. Only the user can see that it is not what was asked,
  which is why a preview comes before anything is kept.
- Common failures: a name or a second wish in the request is passed over, colour is mistaken for size, and a number
  in the request does not become a start value.

The failures of the unseen set have been read since. After any change to the builder it no longer counts as unseen,
and a new set is needed.

Not done: Qwen3.5 repeated; Loyal 27B, whose whole file is not on this Mac and which wrote 0.51 tokens per second when
it ran on the phone (2026-12-22); and the same trial on the phone, where only four requests were tried
([`STATUS.md`](STATUS.md)).
