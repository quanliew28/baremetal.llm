# Phase 29 on the phone

VERIFIED ON DEVICE, 2026-12-25, POCO F3 started from memory only, kernel at `50092efe` (USB branch, speed work and
stability fixes together), image `a1`, small built-in model, model idle.

| Test | Result |
| --- | --- |
| Start to a web page that answers | 20 s |
| 1 GB of random bytes there and back over WebDAV, SHA-256 compared | 10 of 10 equal |
| Upload speed | 17.2 to 17.5 MB/s (61.4 to 62.3 s) |
| Web page during the first upload | 3.5 to 3.9 ms, three requests |
| Temperature, hottest sensor | 40.3 to 41.8 C |
| Panics, faults, resets in 18 minutes | none |

Longest gaps after the **first** round trip (recorder): USB service 10 ms, watchdog 10 ms, main loop 26 ms, display 22 ms.
They were not read again after round 10. Rounds 2 to 10 replaced the same file.

## Twenty starts

Image `a2`, kernel at `74ee71ea`, one after the other, each back to Android with `reboot` over the serial line.

- The web page answered in 20 of 20, 38 to 39 s after the command on the computer. Android came back 20 of 20 times.
- 19 of 19 kept logs hold no panic or fault. The log of start 1 was lost: the serial port was busy on the computer.
- Longest gaps in each of the 19: USB service, tick and watchdog 10 ms, main loop 26 ms, display 22 ms.
- Hottest sensor 41.5 to 44.9 C.

## A freeze, found and changed

Image `c1` (`21bf4b83`, `bmllm.idle=wfi`) stopped its main loop on 2026-12-25 at the first idle wait. The cause and
the change are in [IDLE-SCREEN-PROFILES.md](../phase35/IDLE-SCREEN-PROFILES.md). The option was off by default, so
no other image was affected. The new wait ran on the phone
the same day without a freeze, and the stall watch ended a run with the old one.

## A transfer while a model writes

Image `f1` (`dc47dae1`), SmolLM2 135M Instruct Q4_0, `tools/phase29/combined.sh 1024`, 2026-12-25.

| Part | Writing, tok/s | Transfer, MiB/s | Longest main loop turn | Hottest |
| --- | ---: | ---: | ---: | ---: |
| Writing alone | 42.5 | | 75 ms | 51.5 C |
| 1 GiB to the phone | 41.2 | 3.3 | 76 ms | 52.7 C |
| The same file back | 41.6 | 7.2 | 79 ms | 52.7 C |

The file came back with the same SHA-256. The script ended with FAIL: it wants the model to write for half of each part,
and counted readings, which are five times as frequent while the model is idle (27, 31 and 45 %). It now counts time.
Repeated with 256 MiB on the image below: PASS, writing 51 to 54 % of the time, 43.7 tok/s alone, 41.2 beside the upload
(3.9 MiB/s) and 42.7 beside the download (10.6 MiB/s), loop 76 ms at most, 52.3 C.
Transfers alone run at about 17 MB/s; a writing model has priority.

## A hundred reconnects

Image `rp1` (code of `a3ddd871`, `bmllm.usbtest=replug:112`), `tools/phase29/replug.sh 100`: the phone left USB for a
second every 8 s, as if the cable was pulled. 100 of 100 times the page came back after 3.3 to 3.9 s with the same access
code, and a 1 MiB file went there and back with the same SHA-256. Hottest 45.7 C; longest gaps after it USB service
13 ms, watchdog 10 ms. The cable stayed in: a real pull also cuts the power, and is still to be done.

## One hour of writing

Image `soak.img` (working tree of `2e496a65`, later committed as `a3ddd871`; 32-bit K/V, the default then), SmolLM2 135M
Instruct Q4_0, replies of 64 tokens one after the other for 3,600 s, 2026-12-25. PASS.

- 6,818 replies, about 436,000 tokens; every reply had the tokens of the first.
- Hottest 63.2 C, 62 C at the end. The heat guard braked once and then held the clocks at 614/1056/1190 MHz.
- 170.9 tok/s in the fastest reply, 84.2 in the slowest. In the last 17 minutes 115.3 to 119.7, median 118.5.
- No panic, no fault, no sensor reading lost in 3,601.

The computer's log of the first 43 minutes was lost with its recorder; the totals are the phone's own, over the whole
hour ([evidence](evidence/writing-one-hour.txt)).

## Loading a model in steps, and Cancel

Image of `35727a39`, SmolLM2 135M Instruct running, Qwen3.5 0.8B Q4_K_M (547 MB) uploaded at 16.8 MB/s, 2026-12-25. PASS.

- Cancelled once by the serial word and once by the button on the screen: the new model was not taken, and the one
  before wrote again.
- The third load ran to the end in 2,382 ms and 134 steps, 8 ms at most. After the last one the main loop had a gap of 927 ms;
  the thermal readings went on. The new model then wrote about 20 tok/s.

## Power profiles

The same run chose all five profiles. The model wrote in each, but the interface refused two of them whole: they asked for
eight workers, one per core, and the phone's pool has four. For the same reason "battery saver" kept all four.
Corrected in `8059d9ad` and run again: five of five taken, 64 tokens written in each, 48.4 C at most.

## Going back to a chat

Image of `8059d9ad`, SmolLM2 135M Instruct Q4_0, a first message of about 590 characters and replies of 64 tokens, one run ([evidence](evidence/profiles-and-chats.txt)).

| | First word after |
| --- | ---: |
| The chat's first message, read from the start | 571 ms |
| Back to it after one other chat (still in memory) | 47 ms |
| Back to it after three others (read again) | 896 ms |

Not done yet: cable pulls by hand, lid closing.

Evidence: `evidence/usb-1gb-rounds.txt`, `evidence/recorder-after-round1.txt`, `evidence/starts-20.txt`.
