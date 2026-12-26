# Reliability of the self-evolving apps

Label of everything here: **VERIFIED_HOST**. It ran on an arm64 Mac, with stores in memory.
`app-host` also builds for `aarch64-unknown-none` (**BUILD_ONLY**).

## Commands

```sh
cargo test -p app-host --test reliability
cargo test -p app-host --test activation_faults
cargo test -p app-host --test activation_faults -- --nocapture   # the counts below

cd fuzz
for t in tap_source tap_bytecode agent_reply app_records; do
  cargo +nightly fuzz run $t -- -max_total_time=120 -rss_limit_mb=2048 -timeout=30
done
```

The runs below had at most three fuzzers side by side.

## Long runs

The heap is counted per thread by the tests' own allocator.

| Run | Count | What held |
|---|---:|---|
| updates of a running app, then opens and closes | 120 and 1,005 | state kept; heap and medium flat after warm-up (4 KiB and 64 bytes of slack) |
| reloads with changing step, states and `migrate` | 124 | state and code right after each; heap (without the store) and medium flat after 24; six version files |
| whole evolution sessions, two halves side by side | 100 | app state kept; at most six versions; records and experience within their limits; the manager holds no more after 50 than after 15; nothing left on the heap after the store is dropped |

The sessions were promoted, approved, rejected (wrong, or does not compile), declined, and cancelled in each of the
stages observe, hypothesis, generate, compile, validate, measure, compare, waiting, promote and record.
`lifecycle.rs` also opens and closes an app 1,000 times.

## A store that fails

Every change (write, removal, directory made) of an operation is failed, one run for each, in six ways: power lost
before it or after it; an error for that one call, with or without the change made; every change from there on refused;
the medium full. The store has no rename: `write_atomic` is the atomic replacement.

After each run a new `Manager` on the same store, working again, must show the old or the new version with its own
source, open it, run it, still hold the trusted tests, hold only versions that passed them, hold no record of a
promotion without a passed evaluation, take a further change, and find nothing to repair at a second start.

| Operation | Changes failed, in each way |
|---|---:|
| first install | 8 |
| update of a running app | 14 |
| commit at the end of probation | 28 |
| take back by the user | 17 |
| take back by the manager | 38 |
| promotion by evolution, automatic | 20 |
| promotion by evolution, approved | 22 |
| removal | 18 |
| saving experience | every one, with 0, 1 and 2 entries held |

Saved experience is the old set or the new one, never a damaged one, and the new one if the save reported success.

## A new version that fails

A version that passes every check and then traps, never ends, outgrows its memory, has a failing view, or whose
`migrate` leaves a state of the wrong kind is taken back after three failures. The version before has its state again,
also after a restart, and the health record of the bad one says so. A `migrate` that fails outright changes nothing.
An evolved version that was taken back is rejected as `known to fail` when proposed again.

## Fuzzing

`cargo-fuzz 0.13.2`, nightly of 2026-12-05 (cargo 1.102.0), 120 s each. No crash or timeout in these runs.

| Target | What it holds | Executions |
|---|---|---:|
| `tap_source` | source, parse, print, parse: the same form, which compiles if the source did; bytecode reads back | 80,012 |
| `tap_bytecode` | any or changed bytes with a fitting header: verified or refused; accepted programs run within small limits | 152,896 |
| `agent_reply` | the stream ends with the reply the reader gives for the whole, and shows only its text | 553,023 |
| `app_records` | changed records of a real store, resealed or not: manifests, versions, states, trusted tests, health, experiments, experience, then use of the apps | 14,438 |

## Found by these runs, and fixed

- One refused write while a bad version gave way left it active and quarantined. The write is now tried a second time.
  Test: `a_single_failed_write_does_not_stop_the_take_back`.
- `go():` with a block was printed as `go:`, which does not parse, when `go` is no widget.
  Test: `a_call_with_a_block_prints_as_it_reads`. The fuzz target still passes over this case.

## What this does not show

- Nothing ran in QEMU or on the phone; no real medium was cut, and no torn or reordered writes of a device were made
  beyond what `durability.rs` covers.
- One operation is interrupted at a time; recovery itself is not interrupted, and no reads fail.
- The evolution sessions use scripted candidates and one small app, not a model.
- The heap counts are of the host's allocator; fragmentation on the phone's allocator is not measured.
- Two minutes of fuzzing for each target finds little that is deep. `app_records` is slow, and its changes start from
  one store.
