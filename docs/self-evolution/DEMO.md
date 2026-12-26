# Demonstration

    cargo run --release -p platform-hosted --features apps -- app-demo MODEL.gguf --out DIR

It uses the launcher as on the phone, by touches on a picture 1080 x 2400, with a real model and files in memory. The
pictures go to `DIR`. It ends with an error if a check fails.

Run of 2026-12-26 with LFM3-Omni-2B Q4_0, greedy, on a Mac, no network used: all checks passed (VERIFIED_HOST).

| Scenario | What happened | Who did it |
|---|---|---|
| 1. "Create a scientific calculator." | 5.5 s; sqrt(81) gives 9 | the model chose a template and a ready part, 4 tokens in 2 replies; the code is the project's |
| 2. "Make the buttons bigger and add calculation history." | 11.2 s; what was on the display stayed, 6*7 is in the history, the version before is kept | the model chose two changes, 4 tokens in 3 replies |
| 3. "Make the application faster." | a slow example app needs 97 % fewer instructions; used only after the yes. Nothing better was found for the calculator, so nothing changed | fixed rewrites, tests and measurements; not the model. The slow app was written for this |
| 4. A faulty version | one that fails its test is refused. One that stops while in use gives way to the version before after three times, with its count of before (2), and goes on | the program. The faults were put in by hand |
| 5. Tuning | not part of this command: [`AUTOTUNING.md`](AUTOTUNING.md) | |
| 6. A restart, damaged files | apps, versions and history are there; with one app's files damaged the others are whole and the damaged one is not run | the program |
| A task with tools | 1,041 MB of weights, times three 3,123 MB; the first answer without a tool was sent back once | the model, checked by the program |

What it does not show: that the model writes programs by itself, or that it gets any request right. It passes about half
of the requests it was not prepared for ([`MODEL-TRIAL.md`](MODEL-TRIAL.md)). What ran on the phone is in
[`STATUS.md`](STATUS.md).
