# Phases 61–76: final report

28 December 2026. Commits named here are of the development repository. Written at `7ab413f6`; phone runs and the faster int8 cache added at `9b70f17b`. On 29 December the leaner window, recall to 32K, energy and heat were added at `3481b56c`; later that day RULER, heat of three modes, 32K on the phone, the agent and the bare-metal screen.

## 1. Summary

The runtime can now hold a conversation in less memory than its full cache, in five selectable modes, with saved sessions and a Context Manager on every front end. All of it works on the host, and `full`, `quantized`, `horizon` and `sliding` also on a POCO F3 (section 12). **Nothing is on by default.**

- `quantized` is the mode to use: half the memory, no recall lost in our tests, slower: 73% of the full cache's prefill speed at 8192 tokens on the host, 63% on the phone.
- `horizon` trades recall for speed at long lengths, and how much depends on the model. It has since improved ([section 11](#11-recall)). In a short RULER run at 8K Granite 3.1 1B scored 39 with it and 68 with the full cache; Qwen3.5-0.8B 68 and 74, within the error. With Qwen3.5-0.8B at 32,768 tokens it found 12 of 12 pass codes (full cache 11), in 42% less memory, reading twice and writing three times as fast. With SmolLM2-135M it misses the 95% recall target.
- `hybrid` is `horizon` with factual memory beside it, which only the Android app uses so far. No model was measured with it.
- No mode answered anything past the trained length of a model (SmolLM2, 8192 tokens). These modes do not extend what a model understands.

## 2. Baseline

`main` at `28cf1994`. Sessions had one full cache in F32, F16 or Q8_0. Records: [baseline.json](../phase61/baseline.json) (Apple M5, 24 GB).

## 3. Phases

| Phase | Subject | Class |
|---|---|---|
| 61 | Context manager and contracts | Verified on host |
| 62 | F16 and int8 rows | Verified on host |
| 62 | int4 rows | Experimental |
| 63 | Paged history in RAM and files | Verified on host |
| 63 | Pages on native phone storage | Blocked: no verified write path |
| 64 | Page selection | Verified on host; recall target missed |
| 65 | Read-ahead, write budgets | Verified on host; cooperative, no threads |
| 67 | Factual memory | Experimental; used by the Android app only |
| 68 | Hybrid, memory budgets | Experimental |
| 69 | Saved sessions | Verified on host, bit for bit; on the phone the same tokens after a restart (`horizon`, `sliding`) |
| 69 | Encryption of saved sessions | Not planned |
| 70 | NEON kernels | Verified on physical hardware (Android) |
| 71 | Benchmarks | Verified on host, partial (see 14) |
| 72, 74 | Kernel chat with `bmllm.ctxmem=` | Verified on physical hardware, two turns: full, quantized. In QEMU, one turn: horizon, sliding |
| 72, 74 | Terminal screen, kernel web panel | Verified on physical hardware: `horizon` past its window, and changes between four modes in a running chat |
| 72, 74 | Android app | Verified on physical hardware: chat, switching full to quantized to horizon, save, force-stop, restore. Other controls: host tests only |
| 72 | Agent runtime | Verified on host: `bmllm agent --context-mode`, and the agent of the terminal screen follows the chosen mode. No factual memory, no page files. See [the agent's loop](../self-evolution/AGENT.md#context-memory) |
| 73 | Configuration, capability checks, profiles | Verified on host |
| 75 | Switching with rollback, Auto | Verified on host |
| 76 | `bmllm context-lab` | Verified on host |
| 76 | Comparison inside the terminal and Android screens | Proposed: the screen says it is not available |

Physical hardware here means one POCO F3 on 28 and 29 December 2026.

## 4. Files

New crates `context-memory` and `context-lab`. Changed: `compute`, `backends/aarch64`, `inference-core`, `tui`, `web-chat`, `gpu-offload`, `platform/hosted`, `platform/android`, `apps/android`, `kernel`.

## 5. Architecture

`KvStorage` has a new `Managed` variant. Every kind of memory gives rows to one softmax, and each token is in one place only. The full cache keeps its old path. See [Context memory](../CONTEXT-MEMORY.md).

## 6. Algorithms

Block-quantized rows, online softmax over all tiers, page choice by estimated share of attention, a bounded page index, a ring for read-ahead, text records with corrections, two-generation commits.

## 7. Differences from HorizonKV

Studied at `894388b9` (MIT, notice kept). The index has a fixed size. The default page choice reads the pages' own keys and adds up shares over queries. Neighbour expansion and the moment residual are missing. [Full list](../HORIZON-KV.md).

## 8. Factual memory

The idea is from arXiv 2612.17084, sections 3.3 and 3.4; the gates and the scoring are ours. [Deviations](../phase67/README.md).

## 9. Memory

SmolLM2-135M, resident context in MiB, without weights:

| Tokens | full | quantized | horizon | sliding |
|---|---|---|---|---|
| 512 | 11 | 6 | 34 | 26 |
| 2048 | 45 | 24 | 45 | 26 |
| 4096 | 90 | 48 | 69 | 26 |
| 8192 | 180 | 96 | 117 | 26 |

Except for `quantized`, the modes cost more than the full cache in short sessions. Over 1,048,576 random tokens on a tiny model `sliding` stayed constant and `horizon` stopped at its 256 MiB budget by dropping its oldest pages.

## 10. Speed

Host, four threads, tokens/s, prefill / decode:

| Tokens | full | quantized | horizon | sliding |
|---|---|---|---|---|
| 512 | 1944 / 334 | 1182 / 216 | 1604 / 270 | 1560 / 258 |
| 8192 | 375 / 98 | 136 / 54 | 498 / 131 | 903 / 279 |

Full cache, `main` against this branch, six alternating rounds, 512 prompt tokens: 3073 / 394 against 3065 / 393. The 5% limit is met. llama.cpp with the same file and threads: 2931 to 3166 / 479. Its cache type and context length were not matched. These use `bmllm bench --repack`, the table above does not.

The table is from `435de925`. Since `9b70f17b` the int8 cache reads four queries at a time. Old and new build one after the other, one run each, four threads ([before](../phase71/quantized-before.csv), [after](../phase71/quantized-after.csv)):

| Tokens | full | quantized before | quantized after |
|---|---|---|---|
| 512 | 3359 / 389 | 2391 / 299 | 3109 / 330 |
| 2048 | 1898 / 324 | 882 / 231 | 1564 / 268 |
| 4096 | 1188 / 226 | 472 / 143 | 904 / 176 |
| 8192 | 672 / 144 | 239 / 81 | 486 / 104 |

The machine was faster than in the first table for the full cache too, so compare inside one table only. Memory is unchanged and a token's bits do not depend on its chunk. Rounding differs from the old kernel: on four 8192-token documents both found 12 of 16 facts, and in another test one fact found before was missed.

## 11. Recall

Own workloads first, then a short RULER run. Seven tasks, SmolLM2-135M:

| Tokens | full | quantized | paged | horizon | sliding |
|---|---|---|---|---|---|
| 2048 | 31/51 | 32 | 31 | 29 | 21 |
| 4096 | 31/51 | 32 | 32 | 28 | 6 |
| 8192 | 8/17 | 8 | 8 | 6 | 1 |

Two-hop reasoning failed in the full cache too, so it says nothing about the modes. `horizon` found 0 of 7 facts among distractors, the full cache 4. [All tables](../CONTEXT-BENCHMARKS.md).

**A model trained for more**: Qwen3.5-0.8B Q4_0 (262,144 tokens), on the host, F16 cache. Facts found, in three documents of four facts a length; context memory in MB ([data](../phase71/qwen35)):

| Tokens | full | quantized | horizon | sliding |
|---|---|---|---|---|
| 8192 | 12/12, 121 | 12/12, 74 | 12/12, 83 | 3/12, 36 |
| 16384 | 12/12, 222 | 12/12, 127 | 12/12, 137 | 0/12, 36 |
| 32768 | 11/12, 423 | 11/12, 234 | 12/12, 244 | 0/12, 36 |

One fact is no difference between modes. Among distractors `full`, `quantized` and `horizon` found 5 of 5 (two documents at 8192 and 16384, one at 32,768), `sliding` 0 of 4. Speed at 32,768, one document, nothing else running, prefill / decode in tokens/s: `full` 114 / 23 and 112 / 24, `quantized` 84 / 23, `horizon` 231 / 70. Speeds in the other files of that folder are from two runs side by side: do not compare them. Those files name no revision, as they were run outside the work tree; the binary was built at `3481b56c`.

These are pass codes to look up, in one model of a hybrid design: only its attention layers use these caches, and its recurrent state is the same in every mode. Reasoning over long text is not tested. The 32,768 runs had a budget of 1 GiB, which the full cache needs.

**RULER, a short run.** [RULER](https://github.com/NVIDIA/RULER) at `db43f92`: its own generator and metrics, all 13 tasks, prompts of at most 8192 tokens, on the host, greedy. Official runs have 500 prompts a task. This one was cut for time to the few prompts a task shown (n), so the scores cannot be set beside published ones, and one task's score says little. Qwen3.5-0.8B Q4_0 and Granite 3.1 1B A400M Q8_0; every mode got the same prompts ([data](../phase71/ruler), [script](../../tools/context/ruler.py)):

| Task | Qwen n | full | quantized | horizon | Granite n | full | quantized | horizon |
|---|---|---|---|---|---|---|---|---|
| niah_single_1 | 5 | 100 | 100 | 100 | 2 | 100 | 100 | 100 |
| niah_single_2 | 5 | 100 | 100 | 100 | 2 | 100 | 100 | 50 |
| niah_single_3 | 5 | 100 | 100 | 100 | 2 | 100 | 100 | 100 |
| niah_multikey_1 | 10 | 100 | 100 | 100 | 2 | 100 | 100 | 0 |
| niah_multikey_2 | 7 | 100 | 100 | 43 | 2 | 100 | 100 | 50 |
| niah_multikey_3 | 5 | 100 | 100 | 100 | 2 | 0 | 0 | 0 |
| niah_multivalue | 5 | 95 | 95 | 75 | 2 | 100 | 100 | 75 |
| niah_multiquery | 5 | 100 | 100 | 95 | 2 | 88 | 88 | 25 |
| vt | 5 | 92 | 92 | 80 | 2 | 80 | 80 | 0 |
| cwe | 10 | 18 | 20 | 43 | 5 | 4 | 4 | 6 |
| fwe | 10 | 17 | 27 | 23 | 3-4 | 67 | 67 | 56 |
| qa_1 | 5 | 40 | 40 | 0 | 2 | 50 | 50 | 50 |
| qa_2 | 5 | 0 | 0 | 20 | 2 | 0 | 0 | 0 |
| **Mean of tasks** | | **74.0** | **74.9** | **67.6** | | **68.3** | **68.3** | **39.4** |
| Against `full`, by prompt | 82 | | +1.5 ± 1.9 | -4.5 ± 7.3 | 30 | | 0.0 ± 0.0 | -25.3 ± 14.2 |

± is 1.96 standard errors over the paired prompts, which gives tasks with more prompts more weight. Context memory at 8K in MB: Qwen `full` 120, `quantized` 73, `horizon` 83; Granite 400, 212 and 247.

- `quantized` lost nothing with either model.
- `horizon` lost a good part with Granite, 12 prompts worse and 2 better. It gave another key's number where many similar keys compete (niah_multikey), and followed no chain of variables (vt). Of the seven wrong answers of both models in niah_multikey_1 and _2, six were the number of another key.
- RULER counts an answer as right when the number appears anywhere in it. Two of Qwen's ten `horizon` answers in niah_multikey_1 gave a wrong number first and the right one later, so 100 flatters it there.
- With Qwen3.5 the mean difference is within the error, but niah_multikey_2 fell from 100 to 43. Its recurrent layers are the same in every mode and may help it here; that was not tested.
- At 32K, one prompt in each of four tasks with Qwen3.5: `full` 100, 100, 80, 0 and `horizon` 100, 100, 60, 0 (niah_single_2, niah_multikey_2, vt, qa_1). Too few to compare the modes.

**The end of a prompt reads every page.** The table above is from before this change. On three lookups that `horizon` failed with Granite, reading every page only for the end of the prompt found all three, and reading every page only before it found none: the pages held the facts, the choice at the question missed them. Three other rankings of the pages found none, a choice from the last token alone one, four times as many pages one, and `--retrieval top-k` two. `horizon` now reads all pages in memory for blocks that end within 128 tokens of the prompt's end, and goes back to its choice for the reply. Mean RULER score at 8K, the same prompts in every column ([data](../phase71/ruler/prompt-end.json)):

| Prompts | `horizon` before | `horizon` now | Reference |
|---|---|---|---|
| Granite, 10 not used before, five tasks | 49 | 68 | `quantized` 83 |
| Qwen3.5, 20 of the table above, the four tasks where `horizon` lost most | 54 | 68 | `full` 82 |

It does not help where the reply needs other pages at each step (vt with Granite), where the question stands before the text, or with pages in files, where reading all of them would cost too much. The rest of the table was not run again.

On the POCO F3 with Qwen3.5-0.8B at 8109 tokens, a short question took about 0.3 s longer to read (0.45 against 0.17 s, two runs each), and at 32,686 tokens about 1.5 s longer (2.0 against 0.5 s, one run each); the document, the reply and the memory stayed as they were. The pause grows with the question, up to the last 200 tokens or so, and with the history.

## 12. Storage and heat

`horizon` with pages in files at 32,768 tokens: 43 MiB of RAM, 370 MiB of files on the host's disk, nothing dropped, 0 of 12 facts found. 

**POCO F3, Android 17**, SmolLM2-135M Q8_0, four fast cores, one run each: prefill / decode in tokens/s, context memory in MB ([to 4096](../phase71/phone-speed.csv), [8192](../phase71/phone-8k.csv)):

| Tokens | full | quantized | horizon | sliding |
|---|---|---|---|---|
| 512 | 920 / 102, 11.8 | 793 / 82, 6.3 | 798 / 125, 35.9 | 789 / 123, 27.2 |
| 2048 | 543 / 83, 47.2 | 386 / 72, 25.1 | 402 / 70, 46.9 | 492 / 98, 27.2 |
| 4096 | 341 / 56, 94.4 | 228 / 47, 50.1 | 280 / 51, 72.1 | 438 / 95, 27.2 |
| 8192 | 191 / 33, 188.7 | 120 / 25, 100.3 | 171 / 40, 122.3 | - |

Facts found, of four, at 512, 2048 and 4096: full 4, 3, 4; quantized 4, 3, 4; horizon 4, 3, 3; sliding 4, 2, 1. Before the change `quantized` prefilled 235 tokens/s at 2048 (387 after, two rounds each). The `cpu_therm` sensor went from 34 to 45 °C in the runs to 4096 and from 37 to 43 °C at 8192. The CPU clocks were not fixed.

**32,686 tokens on the phone**, Qwen3.5-0.8B Q4_0, F16 cache, one document of four facts, one run each, Android, on battery with charging paused ([data](../phase71/phone-32k)):

| Mode | Facts | prefill / decode, tokens/s | Context memory, MB | Whole run, s | W, whole phone | Battery at the start, °C |
|---|---|---|---|---|---|---|
| full | 4/4 | 48.2 / 9.0 | 423 | 686 | 4.3 | 34.0 |
| quantized | 4/4 | 30.4 / 7.0 | 234 | 1087 | 3.1 | 37.0 |
| horizon | 4/4 | 99.5 / 20.6 | 244 | 335 | 4.2 | 31.5 |

The runs did not start equally warm, `quantized` the warmest, so part of its distance to `full` may be heat.

The 512 to 8192 rows above are from before the window grew with the chat. It is now allocated in blocks of 128 tokens as they come, and pages in memory are read in place instead of from a second copy. Context memory in MB, the same on the host and, up to 2048, on the phone:

| Tokens | full | horizon before | horizon now | sliding before | sliding now |
|---|---|---|---|---|---|
| 512 | 11.8 | 35.9 | 13.4 | 27.2 | 12.5 |
| 2048 | 47.2 | 46.9 | 40.6 | 27.2 | 27.2 |
| 8192 | 188.7 | 122.3 | 116.1 | 27.2 | 27.2 |

Facts found did not change (one document a length). The session's limit is still held against the whole window at the start.

**The same phone on bare metal**, RAM-only boot, Q4_0, room for 2048 tokens, two turns, 211 tokens used: `full` 818 / 192 tokens/s and 47.2 MB; `quantized` 764 / 185 and 25.1 MB. The answers shown were the same.

**Terminal screen and web panel on bare metal**, 29 December 2026, `bmllm.mode=tui bmllm.ctxmem=horizon bmllm.net=usb`, SmolLM2-135M Instruct Q4_0, RAM-only boot. The web panel set a history of 4096 tokens, a window of 256 and two pages a layer, and refused a bad value. In a chat of 1089 tokens a step read 429 to 455 rows once it was past the window. Asked at about 640 tokens, the model gave a name from the first message; one question, not a measure of recall. The Context screen then changed the running chat to `quantized`, `full`, `sliding` and back to `horizon`; every change replayed the chat, and the next turn went on from its length. Context memory after each: 53, 97, 10 and 21 MB. The phone's thermal guard stopped or refused turns above 63 °C; the test waited and went on.

The screen opens chats of this model with 512 tokens. `bmllm.ctxmem=horizon` alone therefore never pages there: the history length has to be raised on the Context screen, in a profile or on the web panel.

In the Android app, switching from `full` (F32 there) to `quantized` replayed 145 tokens, and the native heap fell by 15 MB.

**Energy**, the same phone in Android, on battery with charging paused, screen off, SmolLM2-135M Q8_0, F16 cache, four fast cores, 3800 tokens written a run. Two runs a mode in the order full, quantized, horizon, horizon, quantized, full ([data](../phase71/phone-energy.json)):

| Mode | tokens/s | W | mJ a token |
|---|---|---|---|
| full | 83.5, 69.9 | 6.5, 4.8 | 79, 69 |
| quantized | 73.0, 59.4 | 6.2, 4.5 | 84, 76 |
| horizon | 73.5, 66.1 | 5.7, 4.9 | 80, 76 |
| idle | - | 0.7 | - |

Watts are of the whole phone, from the battery's own current and voltage sensors, read once a second. Two runs of one mode differ about as much as the modes do, so this ranks none of them.

**Heat**, 15 minutes a mode without a pause, one run each, otherwise as in the energy test ([data](../phase71/phone-heat.json)). The last five minutes are the last five runs of `full`, four of `horizon` and four of `quantized`:

| Mode | Battery at the start, °C | tokens/s, first run | tokens/s, last five minutes | W, last five minutes | mJ a token, last five minutes | Highest `cpu_therm` / battery, °C |
|---|---|---|---|---|---|---|
| full | 29.5 | 84 | 56 | 3.9 | 70 | 49.0 / 41.7 |
| quantized | 37.0 | 66 | 45 | 3.2 | 72 | 49.9 / 43.5 |
| horizon | 34.2 | 76 | 50 | 3.5 | 71 | 48.8 / 41.7 |

The modes started at different temperatures, so the first runs do not compare them. Once warm, `horizon` and `quantized` wrote more slowly than `full` at this length (up to 3800 tokens) and drew less power, for about the same energy a token. One run a mode; the room was not controlled.

In the `quantized` run speed fell from 66 to 46 tokens/s in the first five minutes, held 45 to 47 until minute 13, and ended at 43. Power fell from 5.4 to about 3.2 W. `cpu_therm` reached 49.9 °C and the battery 43.5 °C, still rising slowly at the end. Android's own thermal control did the slowing; the test's limits (65 °C and 45 °C) were not reached.

Flash wear is not measured.

## 13. Tests

`tools/release-gate.sh` passes at `7ab413f6`: 3343 tests passed, 0 failed, 56 ignored in its verify stage; QEMU inference, model switching and disk runs; Android builds; NPU integration builds; privacy scan; licences and advisories. The gate at the last commit is recorded in [the gate note](gate.md). One earlier change after `7ab413f6`: the boot argument is now `bmllm.ctxmem=`, as the phone's image builder refuses names without `bmllm.`. For it the kernel lint, the boot option tests and a QEMU chat with `sliding` were run again. A fuzz target was added in `fuzz/`; no long fuzzing run was made.

## 14. Limits

- Three small models past 512 tokens, three seeds at most; RULER with 2 to 10 prompts a task instead of 500.
- The named profile Balanced is `quantized` since the RULER run, with 8192 tokens and 256 MiB. It was `horizon` with 32,768 tokens and 128 MiB. A model trained for fewer than 8192 tokens refuses it until the length is lowered. Low Memory, Long Document, Long Conversation and Persistent Agent still start from `horizon`, which keeps less recall with some models. Auto tries `quantized` before `horizon`.
- Differences of a few answers are noise.
- Not run: `hybrid` and factual recall with a model, 500 facts, cross-file dependencies, RULER at its official size, LongBench, multilingual and negative questions past 512 tokens, 512K for any mode. The lab has no session restoration workload.
- Saved sessions are not encrypted. Saving is off until the user agrees.
- Changing mode replays the history. This blocks the screen and has no thermal check.
- Auto uses fixed rules on memory and history. It ignores measured speed, retrieval time and quality preference, and never picks `paged`.
- Context modes are off with a GPU or NPU backend.
- Sampler state is not saved by `bmllm`, so sampling above temperature 0 restarts from its seed.
- Switching on Android holds both sessions in memory for a moment.

## 15. Needs the phone

Heat over more than 15 minutes; energy of `paged` and `hybrid`, and of any mode on bare metal; `paged` and `hybrid`; `horizon` in the kernel's plain chat past its window; repeated save and restore; flash wear. Native storage stays off until its write path is verified.

## 16. Commands

    tools/release-gate.sh                                  # needs ANDROID_NDK_HOME
    tools/context/bench.sh recall|speed|fidelity|long|stability MODELS_DIR
    tools/context/tables.py
    bmllm chat --model M --context-mode quantized
    bmllm chat --model M --context-mode horizon --session-dir D --session S --save-session

Android, with the phone's serial in `ANDROID_SERIAL`:

    apps/android/build-release.sh --dev                    # signed with a local developer key
    adb -s "$ANDROID_SERIAL" install -r APK                # the path the script prints
    # In the app: Context tab, choose a mode, chat, save, stop the app, restore.
    adb -s "$ANDROID_SERIAL" shell dumpsys meminfo org.baremetal.llm
    adb -s "$ANDROID_SERIAL" shell dumpsys thermalservice

Bare metal, RAM only, never flashed. Build the image as in [deployment](../deployment.md), adding `bmllm.ctxmem=quantized` to its `--cmdline` beside the failsafe arguments listed there:

    tools/alioth-run.sh IMG --serial "$ANDROID_SERIAL" --log run.log

The app was tested as a second copy with its own application id, because the installed one has another signing key.

## 17. Next

1. RULER with more prompts, and at 32K. Pages for each step of a reply: a chain of variables still fails with Granite.
2. `horizon` among distractors with SmolLM2.
3. Factual recall with a model: `horizon` against `hybrid`.
