# Self-evolution: how it fits together

The local model uses tools, makes small apps, changes them and suggests better versions, on the device and without a
network. What it makes is data for a checked machine. The kernel does not depend on it.

```
 finger, keys                                  "make a calculator with a history"
      |                                                     |
 +----v-----------------------------------------------------v----------------+
 | launcher  crates/tui/src/apps/desk.rs    one Guest of the kernel's screen |
 |   apps . New app . Ask . Saved steps . Dashboard                          |
 +--+--------------+----------------+-----------------+----------------------+
    | events       | job            | job             | one step a turn
 +--v-----------+ +v-------------+ +v--------------+ +v----------------------+
 | app manager  | | app builder  | | agent         | | evolution             |
 | versions,    | | short held   | | tools, limits,| | candidate, tests,     |
 | trial, going | | questions,   | | checked       | | comparison, proposal, |
 | back, states | | named edits  | | numbers       | | experience            |
 +--+-------+---+ +------+-------+ +------+--------+ +-----------------------+
    |       |            |                |
 +--v----+ +v---------+ +v----------------v-------+
 | Tap   | | store    | | the chat's own engine,  |
 | VM    | | two      | | lent for the job; the   |
 |       | | copies,  | | chat is put aside and   |
 |       | | CRC      | | brought back            |
 +-------+ +----------+ +-------------------------+
```

## Crates

| Crate | Holds | May not |
|---|---|---|
| `crates/agent` | tool calls, schemas, grammars, the loop, capabilities, budgets | know of apps or screens |
| `crates/applang` | the Tap language: parser, named edits, compiler, verifier, machine | reach anything outside but by a checked call |
| `crates/app-host` | manager, store, builder, evaluation, evolution, experience, tools on apps, workflows, dashboard views | draw, or own the engine |
| `crates/tui/src/apps` | app screens, launcher, the engine as the agent's model | |
| `kernel/src/apps.rs`, `guest.rs` | the launcher as one guest of the screen | |

All are `no_std + alloc` and `forbid(unsafe_code)`; no app runs native code.

## What is trusted

1. **Never changed by the model or by an app:** kernel, drivers, heat and power protection, verifier, machine,
   manager, capability checks, trusted tests, records.
2. **Checked data:** an app's source and bytecode. It is verified when it is loaded, has limits on instructions, memory
   and depth, and does only what it says in `uses` and was granted.
3. **Never trusted:** the model's text, tool results, app text, stored files. They go to the model as data, and every
   record read back is checked.

## Rules that hold everywhere

- **The user decides.** The model's app is shown before it is kept; a better version is a proposal; a tool that would
  change what the user runs is not offered to the model at all.
- **The program holds the form, the model makes the choice.** A small model does not write whole programs well
  ([`MODEL-TRIAL.md`](MODEL-TRIAL.md)). It gets one short question at a time, held to a grammar; the program puts the
  edit together, compiles it and runs the tests.
- **One engine, one user of it.** A job starts only when the chat is idle and gives the engine back at once when the
  chat or the server needs it.
- **Short turns.** Machine, evolution and builder do a bounded piece each turn of the main loop.
- **Nothing better, nothing changed.** A candidate replaces a version only if all tests pass and it is measurably better.

## Turning it on

Off by default. Build the kernel with `--features apps` and boot with `bmllm.apps=on`; then `/apps`. For testers,
`bmllm.apps_trace=on` writes the launcher's state to the console, with what the user wrote in it.

| Command | Does |
|---|---|
| `/apps` | the launcher |
| `/apps NAME` | opens an app |
| `/apps make WISH` | a new app |
| `/apps change NAME: WISH` | changes one |
| `/apps improve NAME` | looks for a version that does the same with less work |
| `/apps ask TASK` | a task with tools |

On the POCO F3 the store is in memory only, as this project never writes to its flash: apps are gone after a restart.
