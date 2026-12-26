# Review 3: the model's jobs, the launcher, saved workflows, tool calls over HTTP, the number check

Independent review, 2026-12-26, of commit `75e7682b`. No source file was changed.

**All seven are fixed** (see the end). Each has a test that failed before:

```
cargo test -p tui --features apps --test review3   # 1 to 4
cargo test -p agent --test review3   # 5 to 7
```

Run on the development computer only; nothing was run in QEMU or on a phone. The findings of reviews 1 and 2 are not
repeated, and `evolve*`, `score` and `experience` were not looked at.

## Findings

| # | Severity | Where | Input | What happens, and what should | Test |
|---|---|---|---|---|---|
| 1 | medium | `tui/src/apps/asking.rs:122`, `desk.rs:811`, `app-host/src/workflow.rs:1292` | Keep the steps of "work out the total price of apples", then of "… of pears"; or of two tasks in Chinese | A workflow's name is the first 24 characters of the task reduced to `a-z 0-9` (any task without them is `app`), and `save` writes the next version over what is there. The first one is lost without a word. Ask, or pick a free name. | `steps_of_another_task_do_not_replace_saved_ones`, `tasks_in_another_script_do_not_share_one_saved_entry` |
| 2 | low | `tui/src/apps/desk.rs:834` (`follow`), `:854` (`serve`) | Keep the steps of a run that called `apps.create`, `apps.edit` or `apps.evolve`; run them | The step says "handed over" and the run "Done, without the model", but only `serve`, which runs for the model, takes a job off the desk. No "Do it" is shown and nothing happens. Offer it as after a run of the model. | `a_replayed_suggestion_still_reaches_the_user` |
| 3 | low | `tui/src/apps/desk.rs:610` | The model calls `apps.evolve` with objective `instructions`; "Do it" | The objective is dropped and the search is for latency. `Job::evolution` keeps it and `TOOLS.md` says to use it. | `taking_up_a_suggestion_keeps_what_it_was_to_be_better_at` |
| 4 | low | `kernel/src/guest.rs:163,173`, `tui/src/apps/desk.rs:1353,1361` | A button `"b\nBMLLM: GUEST HITS 0"`; a state holding `"a\nBMLLM: GUEST closed …"` | Labels and states' texts go to the console as they are, so an app (the model writes them) can add lines that the scripts driving QEMU read as the kernel's. Escape control characters. `HIT` lines are not built for alioth; `AT` needs `bmllm.apps_trace=on`. | `an_app_cannot_write_console_lines_of_its_own` |
| 5 | medium | `agent/src/context.rs:182` | The tool gave 68; the answer is "It is __999__." or "It is _999_." | Digits after `_` are taken for part of a word, so the answer has no numbers at all and is `Verified`. Skip only where a letter or digit comes before the underscores. | `an_invented_number_in_underscores_is_unverified` |
| 6 | medium | `agent/src/context.rs:148` (`numbers`) | The tool gave 68; "68k", "68 million", "68 thousand", "68⁶" | All `Verified`: only the `e` form of a larger number is read. Treat a scale word, suffix or superscript as part of the number. | `a_number_made_larger_by_what_follows_it_is_unverified` |
| 7 | low | `agent/src/context.rs:229` (`in_bytes`) | `context_free_tokens` is 3667; "**3667** MB", "3667-MB", "3667 bytes", "3667 kilobytes", "3667 M", "in MB: 3667" | All `Verified`, though this is the mistake the check is there for: the unit must follow the digits with only white space between, and `bytes`, `kilobytes` and `M` are no units. | `tokens_told_as_memory_in_other_words_are_unverified` |

## Measured

The longest single `Desk::step`, release build, Apple desktop with other work on it
(`the_longest_turn_is_measured`, run with `--release -- --include-ignored --nocapture`):

| What | Longest turn |
|---|---|
| launcher, 32 apps | under 1 ms |
| dashboard made again, 32 apps of up to 6 versions | 8 to 10 ms (2 ms with 7 apps) |
| while an app of 30 lines is improved, 32 apps | 30 to 85 ms |
| the same with 7 apps | 24 ms |

`UI.md` gives 0.2 to 0.9 ms for a turn and measured apps only. A turn of the search for a better version holds one of
`Evolution::step` and the dashboard made again; the phone is slower than the computer measured on. Not measured there.

## Suspected, not shown

- `app/api.rs` `api_restore` (also the end of every job): if `restore_chat` fails, `resume` is set to the tokens that
  were parked, over an opened chat that was not yet read into the engine. That chat would then go on with another's
  tokens. No way was found to make the real engine refuse what `check_chat` accepted.
- `desk.rs`: leaving saved steps by the title bar's marks does not cancel the run, as it does for the model's
  (`Face::Answer`, `Face::Making`). Steps that need no yes go on unseen.
- `desk.rs` `Act::Dash`: approve and decline ignore the experiment's number, which `DASHBOARD.md` says they name. No
  way was found to have the screen show another proposal than the waiting one.
- `agent/src/run.rs` `observe`: the "tokens" marks share the 256 places of the known numbers and are added after the
  result's numbers; with the list full, a count of tokens is kept and its mark is not.

## What was tried and held

- A job of making and one of asking, ended after each of its first 10 turns by Stop, the guest closing, Cancel, a
  question from the web page and a new chat from it: the engine is given back and the chat is as it was (empty after a
  new chat). A server's request during a job is refused with 409 and the job goes on. A change of model was read, not run.
- A line that appears while the finger is on Stop moves the button, and that tap does nothing; the next one works.
- 200 openings and closings of the launcher, apps and jobs under way: 2 KB more held after round 200 than after 100.
- Tool calls over HTTP: 10 replies, each cut 40 ways into tokens, with and without `parallel_tool_calls` and stop
  sequences: the stream gives the content and calls of the whole answer. A job cancelled inside a call leaves no call
  and no constraint to the next; a request without tools gets tags as text.
- 20 000 changed workflow texts and hostile values: refused, or read back the same after writing. A record with any
  one byte changed does not load as something else. A start without the capabilities is refused; a step that activates
  is asked for at every try, and one yes is one try.

## What became of them

1. Steps of another task get a free name (`workflow::free_name`); the same steps kept again are a new version.
2. A suggestion of kept steps is offered with "Do it", as the model's is.
3. The search is for what was asked to become better.
4. Control characters of an app's text become spaces on the console.
5. to 7. Underscores of emphasis, scale words and signs, and more ways to write an amount of memory are read. A right
   figure told as "68 thousand" counts as 68,000. The check stays one of spelling: it cannot tell whether a number from a
   tool answers the question.

Of the suspicions: leaving saved steps by any way now ends them, "approve" and "decline" hold only for the experiment they
name, and the marks for token counts are kept before the numbers. `api_restore` was read again and left as it is: before a
job the engine holds either the chat's tokens or none.

Open: the longest turn while an app is improved, 30 to 85 ms on a Mac, was not measured on the phone.
