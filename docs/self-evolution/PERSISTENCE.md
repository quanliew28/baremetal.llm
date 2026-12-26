# How apps are kept

`crates/app-host/src/store.rs`, over `storage_api::FileStore` through `persist::SlotStore`
(`docs/phase31/PERSISTENCE.md` says what that does and does not promise).

## Files

| Path | Holds |
|---|---|
| `apps/<id>/m` | manifest |
| `apps/<id>/v<n>` | version n: source, bytecode, parent, origin, note, test counts, and what it was made with |
| `apps/<id>/d<n>` | states of version n, by name; the kind is in each value |
| `apps/<id>/x` | a removal is under way |
| `trusted/<id>` | the app's trusted tests |
| `health/<id>` | what happened to its kept versions |

Each is a `SlotStore` file (`.g0`, `.g1` on the medium). A record is `BMAP`, kind, format version, length, CRC-32,
payload. Reading checks all of them and every count and length before room is made; bytes left over, unknown tags,
values nested over 32 deep and infinite numbers are refused. A newer format is left alone and reported.

## What is kept of a version

`Manager::details` gives it all.

| Item | Where |
|---|---|
| number, source, bytecode, parent, origin, purpose note, test counts | version record |
| time (if `set_time` gave one), permissions, limits, instructions, peak memory and widgets of its tests | version record, format 2 |
| compiled hash (FNV-1a of the bytecode), what it asks for | computed from the record |
| activations and when, the version it replaced (rollback target), proven, failures, taken back, experiment | `health/<id>` |

A version record of format 1 is still read; it has none of the format 2 fields. A build that knows only format 1
lists an app with format 2 records as written by a newer build and leaves it alone. `health/<id>` is information
only: it is written after the manifest, one that is damaged is started anew, and nothing depends on it. The
experiment is recorded only when `Manager::link_experiment` is called.

## Trusted tests

`Manager::save_trusted` and `set_trusted` alone write them, at most 64 tests and 64 KiB, in both copies. No app
source and no version holds them. A failure to save is returned, or a `SaveFailed` notice; they then hold for this
run only. If neither copy can be read, `unverified` says why, `repairs()` lists it, and a new version of origin
`Evolution` is refused until tests are saved again. Removing the app removes them; a failed install does not.

States are written only for an app that says `uses storage` and is allowed it: after events at most once a second,
when the app is left or closed, and by `save_all`. A power cut loses what came after the last save.

## Order of writes

A cut at any single write leaves the old or the new state.

- Install: `v1`, then the manifest.
- Replacement: if `v<n>` and the states would not fit the total quota but would without the versions that are due
  to go, first the manifest without those and their files (never the running version or the proven one). Then
  `v<n>`, the old states `d<old>` (if `old` is the proven one), the new states `d<n>`, the manifest,
  then removal of what it no longer names.
- Removal: the mark `x`, the manifest, trusted tests, health, the rest, the mark.

The manifest is written twice, so both of its copies say the same and either may be damaged.

## recover()

Run by `Manager::start`.

| Found | Done |
|---|---|
| the mark `x` | the removal is finished |
| no manifest, some files | an unfinished install or removal: removed |
| manifest damaged in both copies, or newer | listed as damaged; nothing is touched |
| a named version missing or damaged | dropped; if it was active: the good one, else the newest whole one |
| no version whole | listed as damaged; nothing is touched |
| files the manifest does not name | removed |

Each repair is a sentence in `repairs()`. A damaged app keeps its id until the user removes it. A version number is
not given twice. A medium that refuses a repair is noted and the app is used as found; a failure to read stops
`recover` before anything is judged.

Damaged states are reported and the app starts from init.

## Quotas

| Quota | Default |
|---|---|
| apps | 32 |
| versions of one app | 6 |
| source and bytecode of a version | 256 KiB |
| states of an app | 256 KiB |
| all files of all apps, as on the medium | 16 MiB |

The total counts `trusted/` and `health/` too; health records are written even when it is reached. Versions over
the count of 6 are removed after the new one is written, or before it if there is no room otherwise. `FileStore` has no call to remove a
directory, so a removed app leaves an empty one, which is ignored.

Records are plaintext.
