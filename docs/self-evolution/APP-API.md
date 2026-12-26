# Running the apps

`crates/app-host`. `Manager` is what a platform uses; `AppStore` and `trial` can be used on their own.

## Manager

`Manager::start(files, config)` puts the store in order and opens nothing. It borrows the `FileStore` for as long as
it lives; RAM, a host directory and a disk image are all one to it.

| Call | What it does |
|---|---|
| `install(source, origin, note, granted)` | compiles, tests, stores. If the app's name gives an id that exists, it is that app's next version |
| `install_new(...)` | always a new app; a taken id gets a number behind it |
| `update(id, source, ...)` | a new version of `id`, whatever the source calls itself |
| `activate(id, n)`, `take_back(id)`, `previous(id)` | see `HOT-RELOAD.md`, `RECOVERY.md` |
| `open`, `open_anyway`, `to_back`, `to_front`, `close`, `remove` | lifecycle; `open` puts the app in front |
| `list`, `manifest`, `version`, `versions`, `damaged`, `repairs`, `trouble` | what there is and what is wrong |
| `set_trusted(id, tests)` | tests the app cannot see; in memory only, so set them at each start |
| `turn(now_ns, slice, host)` | gives the app in front one slice of instructions; returns `Changed` |
| `view`, `fault`, `state`, `usage`, `memory` | what to show |
| `press(handler, argument)`, `tap(label)`, `enter(state, value)`, `deliver(id, "answer"/"fetched", text)` | what happened |
| `save_all` | before the phone is turned off |

`press` takes the handler index a `Node` holds. `enter` takes the state index a bound widget holds. All four queue;
nothing runs until `turn`. `install`, `update` and `activate` run the tests before they return: not held to the
slice, but to `Config::test_fuel` instructions together (`HOT-RELOAD.md`). In release on the development computer a
version with 240 slow tests is refused after 40 to 180 ms; without the limit it took up to 12 s. Text made from
long lists of numbers with fractions costs far more time for an instruction than a loop does: such a call took 0.6 s.

## Turns

At most 4 apps are open (`MAX_OPEN`), one in front; a fifth closes the one used longest ago. Only the front one
runs. Init runs in its first turn, so `open` needs no host. The view is made again after each event. An app with
`on tick` gets one every 100 ms while in front; a late turn does not make up the lost ones.

At most 32 events wait (`MAX_QUEUE`). When full, the oldest tick goes first; the user's are never dropped, a new one
is refused instead (`false`).

A trap leaves the states as before the entry. `fault` says what it was, a notice comes with `turn`, and the failure
is counted (`RECOVERY.md`). A trap in init halts the app until it is opened again.

## Limits

`Config::limits` are the machine's limits for each app; its memory is also held to `total_memory / 4`, so the open
apps together stay under `total_memory` (16 MiB by default). `Config::quotas` are in `PERSISTENCE.md`.

## Uses

`granted` is what the owner allows; a version gets what of it it asks for. The manifest keeps a grant also while the
active version does not ask for it, so going back finds it again; a call to `install`, `update` or `activate` decides
only about the uses its version asks for. The host is called only for what is asked and granted. An app cannot see its limits, versions or trusted tests.

## Trials

`trial::trial(program, granted, limits, trusted)` runs the app's own tests, a health check (init, view, three ticks)
and the trusted tests against a scripted host and a virtual clock: `now()` starts at 0, `ask` and `fetch` do
nothing, telemetry is fixed. All of a trial may use 3 000 000 instructions (`trial::TEST_FUEL`). The `Trial` report holds the counts, instructions, peak memory, most widgets in a view,
bytecode size and the first failure. The same input gives the same report.

A trusted test has one step a line (`TrustedTest::parse`):

```
tap Add
enter seconds 30
tick 5
clock 12.5
answer some words
fetched some words
expect state count 1
expect text Notes
expect button Save
expect no-trap
```

Values are JSON, with `none` for `null`. Every trap fails the test.
