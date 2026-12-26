# Tuning the inference settings on the device

`crates/exec-planner` (`no_std` + `alloc`). A plan is four settings: workers for reading the prompt, workers for writing,
the prefill chunk and the K-quant prompt kernels. There is no offload setting in a plan. Nothing here can set a clock, a
power rail or a thermal limit: a step carries only a plan, and readings are passed in by value.

Order of precedence: set by hand, then a stored profile of this identity, then the caller's default.

## Two ways to tune

| | `tune` / `bmllm tune` | `Tuner::new` |
|---|---|---|
| Runs per plan | one | a warm-up, then at least 7, in turns with the best so far (A B B A ...) |
| Better means | 3 % over | over 3 %, over both spreads (median absolute deviation), and a win in every round |
| Token check | `bmllm tune`: of the final plan | of each plan before it replaces the best |
| Stored | `bmllm-tune 1` | `encode_goal` (`bmllm-tune 2`) |

`bmllm tune` keeps its old method so that its output, file and choices stay. With one run per plan it can take noise for
a gain: on a busy computer it chose a different plan on most runs. Use `Tuner` where that matters.

`Tuner` is driven by `next` / `measured` / `checked`; `cancel` ends it, `interrupted` drops the step in hand and warms up
again. It is bounded by time spent in steps and by the number of measurements (`Limits`).

## Goals

Each goal is tuned, recorded and stored apart, by identity, goal and context class (short up to 512 tokens, medium up to
2048, long above). A profile of another one is refused with the field that differs.

| Goal | The caller measures (`Probe`) | Better is | May change |
|---|---|---|---|
| low latency | request to first token, µs | lower | prompt workers, chunk, kernels |
| throughput | writing rate | higher | write workers |
| sustained | writing rate of the last quarter of a long reply, with the temperature | higher | write workers |
| energy | µJ per token from a real power reading; without one, refused as not measured | lower | write workers |
| long context | reading rate of a long prompt | higher | prompt workers, chunk, kernels |
| hot device | writing rate; counts only from 50 °C | higher | write workers |

The older `bmllm-tune 1` file is read for throughput and low latency only, with any context class.

## Correctness

The caller keeps the reply of the fixed prompt under `reference()` and answers each `Check` with whether the candidate's
tokens are the same. A plan that differs is refused: keep the list with `encode_refused` (per identity) and pass it to
later tuners. A setting made by hand is in every plan tried and is never changed.

## While the device is idle

`IdleRunner` asks `Policy::gate` before every step and `go_on` during one. Defaults: 2 minutes without a touch or key; no
reply or download; 15 °C or more below the stop temperature and not cooling down; battery 50 % (20 % while charging);
256 MiB free; watchdog on time; 12 comparisons a day of uptime. An unknown reading means wait. A platform with no
battery says `Battery::Absent`.

15 °C: with a 70 °C stop this is the 55 °C the thermal guard asks for before it resumes, and more than the 8 °C rise it
treats as too fast. It does not replace the guard, which must still admit and watch each step.

## Records

`Tuner::records` gives the last 64 comparisons: goal, context, both plans, rounds, median and spread of each, decision and
reason. `Display` makes two lines for a screen; `encode_log` / `decode_log` store them with the identity (at most 16 KiB,
checksummed, strict).

## Measured

Simulated device, seeded noise, 1000 seeds, two equal plans:

| Noise | Equal plan promoted | Start plan left after four comparisons |
|---|---|---|
| 2 % | 0 | 0 |
| 10 % | 9 (0.9 %) | 30 |
| 40 % | 9 (0.9 %) | 32 |

With runs getting 2 % slower each (to 40 % at most) and 5 % noise: 0. With 5 rounds instead of 7 it was 26 to 29, which is
why 7 is the minimum. A 16 % gain with 5 % noise and occasional stalls was found in 98 of 100 tunings.

Real runs, 2026-12-26, a Mac with 10 cores **shared with other work (load average 50 to 80)**, SmolLM2-135M Q4_0:

- `bmllm tune --budget 20`, three runs each before and after this change: the plan varied from run to run in both
  (chunk 16, 64 or 128; 9 or 10 workers). Replies under all six profiles had the same tokens. The old and new `tune`
  functions made the same calls and chose the same plan on 200 000 seeded noisy cases.
- `Tuner`, throughput: 4 write workers against 10 was 178 against 99 tok/s (spreads 25 and 22), 7 of 7 rounds, same
  tokens. One worker was undecided.
- `Tuner`, long context (128 tokens): nothing was promoted. Chunk 128 was 7 % faster, within the spread; 4 prompt
  workers 84 % faster by median but not in every round.

The gain from fewer workers belongs to a busy computer. It says nothing about an idle one or about the phone.

## In the kernel

Feature `tune` with `bmllm.tune=idle`; without the feature the image's code and data are as before. After each turn of the
main loop the kernel asks for at most one token of work (`tui::app::tune::Tuning`): a decode step in a session of the
tuner's own, which the engine holds and which goes with the model. A touch, key, request, reply or download closes it
before the next token; the chat's conversation is never used.

- **Only the writing workers are tuned** (goal throughput, short context). Reading a prompt goes in chunks of 16 tokens
  or more, more work than a decode step, so prompt workers, chunk and kernels are left as they are. The other goals are
  not run.
- A run writes on from a fixed prompt, one token a turn, and only the decode calls are timed. Its tokens must be those
  of the start plan.
- A plan found is used from the chat's next reply, while all workers are asked for. A smaller number set by hand wins; a
  number equal to every worker counts as not set.
- `BMLLM: TUNE` lines say what happens; rates are tokens per second, median and spread. Profile, refused plans and log go
  to `tune/` where there is storage, else they last for the run.
- `/tune` shows the state and the last four comparisons; `/tune off` stops until the restart. `/help` lists it with the
  wording of the other full-screen commands.
- The tuner sets no clock. It measures at whatever clocks the device has while idle, which are not necessarily those of
  a reply; the plans are compared in turns, so under the same conditions.
- Temperature and stop temperature come from the chat's guard. No reading, no tuning.
- On the phone it also needs `bmllm.battery=on`, the read-only battery sample every 5 s; without it the policy answers
  "battery unknown". A sample older than 15 s does not count.
- USB counts as use from 60 events in a second, as a copy makes; the console's own lines, the battery's among them, are
  a few each and do not.

`tools/qemu-tune.sh` runs it on QEMU with a simulated temperature (`bmllm.tune.sim_temp=`, not on the phone). With
stories15M Q4_0 on 2026-12-26 it found no gain from 1, 2 or 3 workers against 4, a key stopped it at the same token it
resumed from, and the chat's reply was the same before, during and after. QEMU's speeds say nothing about the phone.

## Not done

Nothing has run on the phone.
