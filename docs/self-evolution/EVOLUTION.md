# Judging and improving apps

A candidate wins only if it is right first and measurably better second. The code is in `crates/app-host/src/`:
`score.rs`, `evolve.rs` with `evolve/`, and `experience.rs`.

## Measuring

`measure` runs the app's tests and the trusted ones (`trial`), then a workload, the same for parent and candidate:

- the steps of each trusted and hidden test, from fresh states;
- a derived part, made by trying the parent: enter a value in every input, slider and toggle, tap every button (each
  of those that share a label too) and up to 3 items of a list, tick, deliver an answer and a page, all twice. The
  values depend on a seed.

Numbers are counted, not timed: instructions of the start (setting the states and the first view), per event with its
view (median, worst), instructions of views, the most bytes held, widgets, bytecode size, bytes passed to `ask`. The
bytes are looked at every 32 instructions, less often in long runs; then each run is made again with the machine's
memory limit set to what was seen, and if it no longer fits, the smallest limit it fits in (to within a 32nd) is the
number. So what is held for only a few instructions counts too. The same input gives the same numbers. Time, energy and temperature are `None` unless the platform sets them; a
time needs 5 repeats and counts only beyond the larger spread (longest minus shortest).

A measurement stops at 100 million instructions or 2048 steps and is then refused.

## Comparing

Hard conditions, all of them, before any number:

1. It can be measured; its own tests, the health check and every trusted and hidden test pass. Of a failing trusted
   or hidden test only its name and the kind of trap are kept in the record; the proposer and the experience are told
   only that a trusted test failed, and the kind of trap.
2. It asks for no use the parent does not.
3. Every test of the parent is in it unchanged, and the parent's tests pass against it.
4. At the start and after every step of the workload it has the parent's states, view, traps and calls to the
   platform (all calls; those beyond 64 in one step are compared together). Not for Correctness, nor when a changed
   feature was asked for. For InferenceCost it may ask less, never anything new.
5. Except for Correctness, it takes no fewer events of the workload than the parent and fails at no step where the
   parent does not.

The engine adds: same name; no state of the parent gone, or with a first value of another kind (both programs' states
are set and compared); `storage` not dropped; `migrate` removed
from the candidate, since it would convert the user's states again.

Then the objective's number must be at least 5 % lower, in the whole workload and again in the derived part alone, and
no other number, the start among them, more than 25 % higher (differences under 64 instructions, 1024 bytes or 8 widgets say nothing).

| Objective | Number |
|---|---|
| Latency | measured time if both have one, else instructions of the worst event |
| Memory | most bytes held |
| Instructions | all instructions of the workload |
| Responsiveness | instructions of views |
| Correctness | failing tests; some must fail now |
| Energy | the platform's measurement, else refused |
| InferenceCost | bytes passed to `ask`, refused if there are none |

## A candidate that games the numbers

- One that does nothing, or something else, on inputs the workload has: its results differ from the parent's.
- One that answers the tests' inputs from a table and works as before otherwise: the results are equal and the total
  looks better, but the derived part, whose values no test names, shows no gain.
- One that is wrong only for inputs that neither the parent's tests, the trusted tests nor the derived part ever give
  (`if k == 4242`): **nothing catches it** unless a hidden or trusted test gives that input.
- One that knows the derived values: they come from a seed, the number of the next experiment, so they can be worked
  out. Hidden tests are the only guard that does not depend on this.

The comparison sees what the workload reaches. An app without trusted tests is only as protected as its own tests and
the derived part.

## The engine

`Evolution::step` does one piece of work: Observe, Hypothesis, Generate, Compile, Validate, Measure, Compare, Promote,
Record, and again. The platform calls `start`, then `step` until the stage is `Finished` or `Waiting`.

| Policy | |
|---|---|
| Off | does not start |
| Manual | starts only when the user asks, then as Suggest |
| Suggest (default) | stops at a proposal; `approve` or `decline` |
| Evaluate | records what would be better (`Eligible`), changes nothing |
| AutoPromote | activates what passes |

Activation is `Manager::update` with `Origin::Evolution`, so the new version is on probation and is taken back like any
other. If the app changed since the proposal was made, the proposal is dropped; it is known by the source of the
parent, so another app installed under the same id counts as changed. `cancel` at any point leaves the app as
it was.

A session ends when the experiments, candidates, tokens or time of its `Budget` are used up, after two experiments in a
row without a gain, when the proposer has nothing more, or when the objective cannot be judged. A candidate is known by
a hash of its printed form: one tried in this session, or remembered as failed, is refused without a run.

### Proposers

A `Proposer` answers `Working`, `Candidate`, `Nothing` or `Failed`, so a slow model never blocks. Its `Request` has the
parent's source and numbers, what it fails, what failed or worked before, and the hot spots. These are found without a
profiler: the worst event is run again 32 times, each with its fuel cut at another point, and the line the machine
stops at is a sample.

`Rules` rewrites the syntax tree, one candidate for each place:

- a pure call in a loop whose value the loop cannot change is made once;
- a pure call written twice with nothing between that changes it is kept in a local;
- `break` once a loop has set a flag to a constant;
- an unused local value, function or handler is removed;
- a constant expression is computed.

What the functions read and write is found once for each source. One turn tries at most 8 rewrites and then answers
`Working`.

These keep what a program does when it runs without error. An error that only skipped or removed work would have
raised no longer happens. They are judged like any other candidate.

`Script` gives prepared steps, for tests.

## Records

Each experiment is `evolve/e<id>`, written whole with a CRC and read strictly: parent and new version, objective,
patch, numbers of both, test counts, budget and use, decision, reason and standing. The newest 64 are kept, and up to
128 older ones that are part of an app's history. `reconcile` follows promoted versions: probation, proven, built upon
or taken back. One taken back is remembered as a failure. It acts only while the version the record made is there with
the same source, so the record of a removed app says nothing of another under its id. A record gets its number when it
is first written.

## Experience

`experience/log`, at most 256 entries and 64 KiB: app, task words, tool, kind of failure, objective, device, model,
runtime, the change, its result and how often. The same case is counted. The least often met and oldest go first.
Search weighs equal fields above shared words, with no model. A damaged record gives an empty memory and says why.

All of it is untrusted data: `<` and control characters are replaced when stored and when read. Whoever shows it to a
model gives it as data, never as instructions.

## Measured

On the host, `tests/apps/slow.tap` (a function of 200 loop turns called 50 times a tap), by `Rules` and AutoPromote:

| | before | after |
|---|---|---|
| instructions of the workload | 164 148 | 4 624 |
| worst and median event | 82 074 | 2 312 |

These are instruction counts of a program made to be slow, not times on a phone. Nothing here has run on a phone.
