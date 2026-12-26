# Dashboard figures

Code: `crates/app-host/src/dashboard.rs`. Three views of the apps' widgets (`applang::vm::Node`), made only from the
`State` the platform fills:

| View | Shows |
|---|---|
| `overview` | the evolution session and its proposal; apps and their versions; counts of experience; benchmarks and tuning records; memory, temperature, battery, storage |
| `experiment(id)` | one experiment: decision and reason, the counted numbers before and after, tests, measured times with spread and repeats, the change |
| `history` | the newest 20 experiments |

`apps(manager)` makes the app lines and `Counts::of` the experience counts. Experiments come from `evolve::Records`.
Benchmarks, tuning records, memory, temperature, battery and storage are plain values the platform hands in.

A value that is not known is shown as `unknown`, never as 0. An empty list is different: it says that there are none.
The numbers of an experiment are counted instructions and bytes, the same on every run, so they have no spread; times
have one only if the platform measured them and gave them in `State::times`, else they are unknown.

The buttons are only approve, decline, cancel and take back. A button's handler number is its place in `Page::acts`,
and the launcher does what that `Act` says; approve and decline name the experiment they were shown for. Moving between
the views is the launcher's.

Text from apps and models is cleaned and cut to 160 bytes a line, and every list shown is bounded.
