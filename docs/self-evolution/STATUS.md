# Self-evolution: status

Work of the owner's brief of 2026-12-26 (SE01 to SE23), on branch `integration/self-evolution`.

## Phase numbers

Phase 37 is the last finished phase. After it, without a number: Wi-Fi (merged), the browser guest (merged into this branch),
a louder loudspeaker (`work/speaker-level`, not part of this work). Phases 39 to 47 had no text in the repository. Phase 38
was a proposal in [`phase36/FINAL-REPORT.md`](../phase36/FINAL-REPORT.md), section 27: its Wi-Fi item is done, "one owner for
each device" is part of SE05; speech by a person and a place for files on the phone stay open there.
So SE01 to SE23 are phases 38 to 60, in order.

| Phase | Milestone | State |
|---|---|---|
| 38 / SE01 | architecture and contracts | VERIFIED_HOST; the crates are in the QEMU and phone images |
| 39 / SE02 | structured output | VERIFIED_HOST, constrained decoding with LFM3 and Qwen3.5 too |
| 40 / SE03 | agent loop | VERIFIED_HOST with LFM3-Omni-2B and Qwen3.5-0.8B; a task with two tools VERIFIED_ALIOTH, see below |
| 41 / SE04 | tools | 25 tools VERIFIED_HOST; tool calls over HTTP VERIFIED_HOST with both models |
| 42 / SE05 | capabilities and limits | VERIFIED_HOST |
| 43 / SE06 | lifecycle | VERIFIED_QEMU by touch |
| 44, 45 / SE07, SE08 | language and machine | VERIFIED_QEMU (the five apps that come along) |
| 46 / SE09 | app screens | VERIFIED_QEMU by touch and from a console |
| 47 / SE10 | app builder | VERIFIED_HOST with real models ([`MODEL-TRIAL.md`](MODEL-TRIAL.md)); on the phone VERIFIED_ALIOTH for two new apps and one of two changes, see below |
| 48 / SE11 | app store | VERIFIED_QEMU: a note is there again after a restart, on a disposable disk |
| 49 / SE12 | hot replacement | VERIFIED_HOST; state kept over a replacement VERIFIED_ALIOTH |
| 50, 51 / SE13, SE14 | evaluation, evolution | VERIFIED_HOST; proposals come from fixed rewrites, not from the model |
| 52 / SE15 | experience | VERIFIED_HOST |
| 53, 54 / SE16, SE17 | tuning, tuning while the phone is idle | on a Mac VERIFIED_HOST; idle tuning of the writing workers VERIFIED_ALIOTH; the other settings and goals are not tuned in the kernel |
| 55 / SE18 | failures at every activation step | VERIFIED_HOST: every store change failed in six ways, 100 reloads, 1,000 openings ([`RELIABILITY.md`](RELIABILITY.md)) |
| 56 / SE19 | offline work | nothing here uses a network |
| 57 / SE20 | saved workflows | VERIFIED_HOST, with its page in the launcher, by touch |
| 58 / SE21 | dashboard | VERIFIED_HOST by touch |
| 59 / SE22 | proposals for the system itself | VERIFIED_HOST: `bmllm propose` writes a page with figures, tests and a plan ([`PROPOSALS.md`](PROPOSALS.md)); the example's gain did not show again in a second run. NOT_IMPLEMENTED: a source patch by the model, and a page on the phone |
| 60 / SE23 | the six scenarios | all but tuning VERIFIED_HOST with LFM3 ([`DEMO.md`](DEMO.md)); 1, 2 and the tuning of 5 VERIFIED_ALIOTH; 3 on the phone found nothing better, 4 and 6 did not run there |

Three independent reviews: [`reviews/`](reviews). Of the 17 findings of the second, all are fixed, as are the 7 of the third.

## Checks

| Commit | Check | Result |
|---|---|---|
| work branch | `tools/qemu-apps.sh` | PASS: three boots, free heap the same after each closing |
| `f7485594`, the start | `tools/verify-public.sh` in three groups side by side | 33 stages passed, 0 failed or blocked |
| `6bba2c81`, all code | the same | 33 of 35 passed, the two others corrected after it: [`FINAL-REPORT.md`](FINAL-REPORT.md), section 7 |

## On the phone

POCO F3, started from RAM, LFM3-Omni-2B Q4_0, 2026-12-26. Keys and commands came over the USB console, not from a finger.

| Asked | Run 1 (07:30) | Run 2 (07:47, later code) |
|---|---|---|
| a new calculator | "with a history": 10.6 s, 6*7 gives 42 with its history | "Create a scientific calculator.": 9.6 s, sqrt(81) gives 9 |
| a change | "add a square root button": **wrong**, 18.8 s, a button that calculates nothing | "Make the buttons bigger and add calculation history.": 18.3 s, right |
| its state over the replacement | kept | kept |
| memory of the weights, and three times that | **wrong**: free context tokens told as MB, and marked as checked | right: 1,041 and 3,123 MB, 18.2 s, two tools |
| a faster stopwatch | nothing better found, nothing changed | the same |
| the chat afterwards | answers | answers |
| tuning while idle | not in the image | **did not begin**: the console's battery lines counted as use. Corrected, see below |

A third start, for tuning alone (08:04, kernel of `9cedc7be`, `bmllm.battery=on bmllm.tune=idle`): tuning began by itself two
minutes after the last key, a key stopped it 0.21 s later, and after two more quiet minutes it went on. Seven rounds each,
one token a turn, the same tokens as the start plan:

| Writing workers | Tokens per second, median and spread | Against 4 |
|---|---|---|
| 4 (in use) | 9.68, 0.00 | |
| 3 | 9.45, 0.73 | undecided |
| 2 | 9.37, 0.00 | slower |
| 1 | 5.59, 0.00 | slower |

Nothing was better, so nothing changed; the chat answered afterwards, 52.3 °C at most. These are speeds at the clocks of an
idle phone, not of a reply. The kernel tunes for speed only: it does not weigh heat ("sustained performance") or energy.

No panic; 55.4 °C at most in all three. In run 1 free heap fell by about 1 MB from the first opening of the launcher to its
first closing, and by 17 kB over the three closings after that; whether it keeps falling has not been tested there. While
a prompt is computed, a touch is seen and marked at once but acted on only up to 1.35 s later.

Labels: VERIFIED_HOST, VERIFIED_QEMU, VERIFIED_ANDROID, VERIFIED_ALIOTH, BUILD_ONLY, SIMULATED, BLOCKED, NOT_IMPLEMENTED.
