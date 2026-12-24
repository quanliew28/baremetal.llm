# SmolLM2 135M Q8_0: the last Llama-path round at held low clocks (2026-12-25)

VERIFIED ON DEVICE: POCO F3, 614/1056/1190 MHz, f16 K/V, three rounds, medians. `before` = `62dd89f4`, `after` = `c97cbc9f` (trial merges; the engine code of `after` is identical to `509f660c`). Replies equal llama.cpp's.

| Prompt | Read: before / after / llama.cpp | Write: before / after / llama.cpp |
|---:|---|---|
| 32 | 398 / 427 / 399 | 97 / 102 / 91 |
| 512 | 378 / 393 / 422 | 79 / 79 / 58 |

Reading 512 tokens is still 7 % behind llama.cpp.
