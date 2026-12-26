# Self-evolving apps, SE01 to SE23: final report

2026-12-26. Not merged into `main`, not pushed. The numbers follow the brief's list. Evidence labels as in
[`STATUS.md`](STATUS.md).

## In short

The phone, started without Android and without a network, makes a small app from a sentence, compiles it, tests it, runs it,
changes it while its state stays, and goes on when a change turns out bad. The part a 2-billion-weight model plays is small:
**it chooses among checked parts; it does not write programs.** On 30 requests it was not prepared for, 16 came out right.

| | |
|---|---|
| **Implemented and verified** | agent with tools and limits; Tap language, compiler and machine; launcher and app screens; app store, versions, replacement, going back; making and changing apps by request; evaluation and evolution by fixed rewrites; experience; saved steps; dashboard; tool calls over HTTP; idle tuning of the writing workers |
| **Implemented, not verified on the phone** | going back from a faulty version, damaged files, saved steps, the promotion of a better version, tool calls over HTTP, use by a finger |
| **In part** | "make it faster": candidates come from the program's rules, not from the model. Tuning in the kernel: one setting, for speed only, not for sustained performance. Proposals for the system: on a computer only, without source patches |
| **Blocked** | apps that outlive a restart of the phone: this project never writes to its storage. Loyal 27B for app making: 0.51 tokens a second there, and not tried |
| **Proposed** | section 20 |

## 1. Start

Private `main` `f7485594`, clean, the same as `origin/main`.

## 2. Phase numbers

37 was the last finished phase; 38 was only a proposal and 39 to 47 had no text. SE01 to SE23 are phases 38 to 60.

## 3. What was there

A chat with its engine, sampler and server API without tools; the crash-safe `persist` store; the planner for inference
settings; the browser as a guest of the screen, on a branch of its own. No tools, agent, language or apps.

## 4. What is new

By milestone in [`STATUS.md`](STATUS.md). Use: build the kernel with `--features apps` (and `tune`), start with
`bmllm.apps=on` (and `bmllm.tune=idle bmllm.battery=on`), then `/apps`. Without them nothing changes for the user.

## 5. Architecture and dependencies

[`ARCHITECTURE.md`](ARCHITECTURE.md). Three new crates, `no_std`, without unsafe code and without a new outside
dependency. No generated native code. The branch `browser-integration` is merged into this one, since the launcher uses its guest
interface; it brings `integrations/browser-kernel`, with a lock file of its own.

## 6. Files

New: `crates/agent`, `crates/applang`, `crates/app-host`, `crates/tui/src/apps`, `crates/tui/src/app/{job,tune}.rs`,
`kernel/src/{apps,guest,tune}.rs`, `platform/hosted/src/{apps_cli,demo_cli,propose_cli}.rs` and the `agent` command,
`tools/qemu-{apps,tune,browser}.sh`, `tools/self-evolution`, four fuzz targets, `docs/self-evolution`.
Changed: sampler and conversation (`inference-core`), `tokenizer`, `openai-api`, `exec-planner`, `tui`, the kernel's main loop,
the battery reader (`platform/alioth/src/spmi.rs`, which now gives out its last sample), the gate.
`git diff --stat f7485594..HEAD` lists all.

## 7. Tests

The whole check, `tools/verify-public.sh`, in three groups side by side on a Mac:

| Commit | Result |
|---|---|
| `f7485594`, the start | 33 of 33 stages |
| `6bba2c81`, all code of this work | 33 of 35. The security scan objected to an invented path in a test, the unsafe inventory to the browser branch's two unlisted lines |
| `875169a1`: that path, the inventory, documents | both stages pass, with the 8 other guards run beside them; the build, test and QEMU stages were not repeated |

All commands: [`TESTING.md`](TESTING.md). Without a constraint the chat's tokens are the same as before
(`without_a_constraint_the_tokens_are_the_same`).

## 8. Mac and QEMU

- `bmllm app-demo` with LFM3: every check passed ([`DEMO.md`](DEMO.md)).
- `tools/qemu-apps.sh`: apps by touch, a note still there after a restart on a disposable disk, no `/apps` when switched
  off, the same free heap after each of four closings.
- `tools/qemu-tune.sh`: idle tuning with a simulated temperature. Its speeds mean nothing.
- [`RELIABILITY.md`](RELIABILITY.md): 100 evolution sessions, over 100 reloads, 1,000 openings, every change of the store
  failed in six ways, two minutes of fuzzing for each of four targets.

## 9. The phone

Three starts from RAM, driven over the console, in [`STATUS.md`](STATUS.md#on-the-phone). Right: two new calculators,
a change with bigger buttons and a history, the state kept over both changes, a question answered with two tools, idle
tuning that stops at a key. **Wrong in the first run:** a "square root" button that calculated nothing, and an answer that
told tokens as MB and was marked as checked. The second is corrected; the first is what this model does.

## 10. Memory

Heap at most, on a Mac (`cargo test -p app-host --test memory -- --nocapture`), without the model's own memory:

| Part | Measured | Target of the brief |
|---|---|---|
| agent, six calls | 0.02 MiB | 2 to 8 MB |
| compiler, longest app that comes along | 0.07 MiB | 4 to 16 MB |
| app manager | 0.01 MiB | 2 to 8 MB |
| an app, open, with its machine | 0.01 MiB | 4 to 32 MB |
| one evolution session on a small app | 0.06 MiB | 4 to 16 MB |

These are small apps. On the phone free heap was 6.92 GB with LFM3 loaded, and fell by 1.1 MB over four openings with an app
made, changed and kept in memory; which part of that is the app's files was not separated.

## 11. Performance

| What | Result |
|---|---|
| a new app from a sentence, phone | 8.9 to 10.6 s |
| a change, phone | 18.3 and 18.8 s |
| a task with two tools, phone | 15.9 and 18.2 s |
| a slow example app after evolution, Mac | 97 % fewer instructions. It was written to be slow |
| writing workers 4, 3, 2, 1, idle phone | 9.68, 9.45, 9.37, 5.59 tokens a second: 4 stays |

Generation speed in the chat was not compared with the start on the phone.

## 12. Making apps

[`MODEL-TRIAL.md`](MODEL-TRIAL.md), unseen requests: LFM3 16 of 30, the same again in a second greedy run, 16 and 14
when sampled; Qwen3.5-0.8B 8 of 30. LFM3 is good at new apps (8 of 10) and poor at changes to the look (1 of 5). A wrong app
still compiles and passes its own tests, so the user sees it before it is kept.

## 13. Evolution

Observe, propose, compile, test, measure in turns against the version in use, wait for the user, promote, watch, record
([`EVOLUTION.md`](EVOLUTION.md)). 100 sessions left nothing behind. For the calculator and the stopwatch nothing better was
found, and nothing changed. No energy was measured.

## 14. Rejected candidates

Each is a test in `crates/app-host/tests/evolve.rs` or `review2.rs`: a faster one that a hidden test catches; a faster one
that only the comparison of the screens catches; one with its tests weakened or removed; one that knows the tests' inputs; one
that starts many times slower; one that asks for a new permission; one that failed before, not run again. In the
demonstration a counter that counts down is refused by its test.

## 15. Going back

A version that stops three times gives way to the last one that held, with that one's state, and is remembered as failed. In the
demonstration: count 2 before the change, 2 after going back, then 3. Also with the power cut, or one write refused, at
every step. Not run on the phone.

## 16. Independent reviews

| Review | Findings | State |
|---|---|---|
| [1](reviews/REVIEW-1.md), agent and language | 19, 3 of them serious | fixed |
| [2](reviews/REVIEW-2.md), evolution, manager, screens, held decoding | 17 | fixed |
| [3](reviews/REVIEW-3.md), jobs, saved steps, HTTP, number check | 7, none serious | fixed |

The reviewers were models as well, given only the code and the documents.

## 17. Limits

- The model misunderstands about half of new requests, and "checked" means only that a number came from a tool.
- On the phone all apps are gone after a restart.
- While a prompt is computed, a touch is acted on up to 1.35 s later.
- A turn of the search for a better version took up to 85 ms on a Mac with 32 apps; it was not measured on the phone.
- An answer over HTTP without tools still turns the text of special tokens in a client's message into those tokens, as
  before this work.
- The example of a proposal for the system showed a gain that did not appear again.

## 18. Still to be shown on the phone

Use by a finger; going back, damaged files and saved steps; an hour of use with heat and memory; the chat's speed
against the start; the 30 requests; tool calls over HTTP by the cable.

## 19. To repeat it

[`TESTING.md`](TESTING.md) and [`DEMO.md`](DEMO.md). For the phone: features `alioth,apps,tune`, a start from RAM as
in the project's other phone tests, with `bmllm.apps=on bmllm.apps_trace=on bmllm.battery=on bmllm.tune=idle`.

## 20. Next

1. The open checks of section 18, with the owner at the phone.
2. More ready parts and looks, where the model fails most, with a new set of unseen requests to measure it.
3. A place on the phone for apps, if the owner allows one; the store is ready for it.
4. Tuning for sustained speed, with heat in the comparison.
