# Splitting Q8_0 prompts by weight rows: rejected

VERIFIED ON ANDROID, 2026-12-25, POCO F3, normal clocks, SmolLM2 135M Instruct Q8_0, 16-bit K/V in both programs,
llama.cpp `5f5aa6d`, ours `1fa8a92c`. Median of three rounds; every program wrote the same tokens.
Raw record: [2026-12-25-row-split](../../benchmarks/results/android/2026-12-25-row-split/summary.md) (`base` is ours,
`rs2` and `rs4` the splits, `off` the same build without a split, `ns` without pool statistics).

| Prompt | Phase | llama.cpp | Ours | Row split, 2 tasks a core | Row split, 4 |
| --- | --- | --- | --- | --- | --- |
| 32 | reading, tok/s | 430 | 639 | 759 | 774 |
| 512 | reading | 859 | 842 | 805 | 797 |
| 2,048 | reading | 522 | 469 | 463 | 460 |
| 32 | writing, tok/s | 108.3 | 144.1 | 147.9 | 146.6 |
| 512 | writing | 95.8 | 122.8 | 124.4 | 125.3 |
| 2,048 | writing | 56.4 | 79.5 | 79.7 | 79.9 |

- The split llama.cpp uses costs 1 to 5 % on long prompts here, so waiting for the slowest share was not the cause of the gap.
- The gap grows with the prompt: 2 % at 512 tokens, 10 % at 2,048. The work that grows that way is attention over
  the earlier tokens, not the weight matrices. That is an inference; the profile must show it.
- At 32 tokens the rounds of one program differ by up to a quarter. No gain is claimed there.
- Turning off the pool's own statistics changed nothing beyond the noise.

The switch stays on the branch `quanliew28/p29-prefill` (`6c3b10c8`) and is not merged.
