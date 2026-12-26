# Replacing a running app

The old version runs on until the new one has passed. `Activation` names each step; `Manager::set_faults` can fail
any of them in tests.

| Step | Done | A failure leaves |
|---|---|---|
| `Compile` | source to program | the old |
| `Trial` | own tests, health check, trusted tests, aside | the old |
| `Migrate` | states carried over, `migrate` run, aside | the old |
| `Health` | init, the carried states, view, three ticks, aside | the old |
| `WriteVersion`, `WriteStates` | files the manifest does not yet name; first, if there is no room, versions due to go are removed | the old |
| `WriteManifest` | **the new version is the app's** | old or new, whole |
| `Swap` | the open machine is changed over | the new; the app is closed |
| `Cleanup` | removal of what is no longer named | the new |
| `Probation` | marked as started, before its first start | not started |
| `Committed` | it has proved itself | still on probation |
| `RolledBack` | back to an earlier version | as it was |

## States

A state is kept if the new program has one of the same name whose first value is of the same kind (whole numbers and
fractions are one kind; a first value of `none` takes anything). New names get their first value. Removed ones are
dropped; the states of the proven version are held until the new one is proven.

A new version may say how to convert:

```
fn migrate(old):
    return {"total": old["count"] * 2}
```

`old` is a map of the old states. The result is a map of new states, which goes over what was carried. It runs in the
new version, within its limits, against the scripted host. A trap, a result that is no map, an unknown name or a
value that does not fit rejects the version. It is run for new versions, not for `activate` or `take_back`.

An entry the old app is in the middle of is abandoned; if it was the user's event it is run again, also when the
new version is rejected.

## The limit on trying

Everything tried for one new version (its tests, the trusted tests, carrying the states, `migrate`, the health check)
shares `Config::test_fuel` instructions, 3 000 000 by default. A version that needs more is refused as "the tests
together take more than ... instructions", and nothing changes. The health check with a user's large states counts
too.

## Probation

A candidate of the evolution for an app whose trusted tests cannot be read is refused before any step
(`PERSISTENCE.md`).

A version that is not the proven one is on probation from its first start. After 20 events of the user (presses and
entries; not ticks, not replies to `ask` or `fetch`) or 60 s in front, both since the last fault, it becomes `good`.
Not while its last view trapped: such a view is tried again every second. Three failures and it is taken back
(`RECOVERY.md`).

`activate(id, n)` tries a kept version like a new one. `take_back(id)` does not try the version again: going back
must not depend on tests. It goes to the good version, else to the newest earlier one that proved itself, else to the
newest earlier one that never failed; never to one that was taken back. The last kind is not marked good and is on
probation. If there is none, `previous` is `None` and `take_back` says `NotFound`. The version gets its own states of
before if they are still held, else what carries over from the present ones.
