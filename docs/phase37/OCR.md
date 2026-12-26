# Reading text in pictures

Date: 2026-12-25. LFM3-Omni-2B answers a prompt about the picture ("Read the text in this picture."); there is no
separate OCR. HOST TESTED with signs drawn by the test in the interface's own font: black, straight, on white, no
photograph. `crates/tui/tests/lfm3_tasks.rs`.

| Sign | Read | Translated into English |
| --- | --- | --- |
| "PLATFORM 4 / Trains to the airport" | right | (returned as is, right) |
| invoice number, "RM 1,284.50", a date | right | (as is) |
| three lines of English | right | (joined, right) |
| two lines of Malay | right | **invented**: "The flowers are very delicate in their color..." |
| 请勿吸烟 / 出口在左边 | right | "Do not smoke / Exit at the left side", right |

Reading clean print works. **Translation from Malay makes things up** without saying so. Photographs, small or slanted
text, handwriting and pages with layout were not tested here; `docs/lfm3/REPORT.md` has one photographed newspaper
headline read on the phone. The picture is encoded at most at 256 tokens, so small text on a large page will be lost.
