# When an app fails

## Counting

A failure is a trap, or a start of the manager that finds a version still on probation: it was started and nothing
said it worked. The count is written to the manifest at once. It goes back to 0 when the version proves itself (20
events or 60 s in front without a fault). For a proven version it also goes back to 0 when it is left after the user
did something with it and nothing trapped since it came to the front, so that rare failures far apart do not add up.

At 3 (`MAX_FAILURES`):

- if there is a version to go back to (`HOT-RELOAD.md`: proven, or else earlier and never failed), it takes its
  place, with its states of before;
- else the app is quarantined: not started by itself. `trouble` says why, `open` refuses, `open_anyway` is for the
  user to ask. If it then proves itself the quarantine ends; a new version ends it too.

## What is remembered of a version

Whether it proved itself, was taken back and how often it failed is kept in `health/<id>` and survives a restart. If
that record is lost, only the manifest's good version counts as proven, and a failure of another is forgotten. A start
that finds the active version damaged also avoids one that was taken back or failed unproven, if another is whole.

## Why there is no restart loop

1. The manager never opens an app by itself; after a start nothing runs.
2. A trap stops the entry, not the device: the machine has fuel and memory limits, so it returns.
3. Counts are written when they happen, not at shutdown, so a restart cannot forget them.
4. A trap in init halts the app until someone opens it again.
5. A version on probation that takes the device down leaves its mark set, and each start counts it. Three starts
   end it, even if nothing of it ever reported.

So a platform that reopens the last app by itself still comes to an end.

The mark also counts a user who restarts three times before a new version has had its 20 events or 60 s. A proven
version that takes the device down (a fault of the platform, not of the app) is not marked; a platform must not
reopen it without asking.

On a medium that refuses writes, counts last only until the restart.

## Damage

See `PERSISTENCE.md`. Nothing that cannot be read is removed; it is listed. An app whose trusted tests cannot be
read runs, is listed as not verified, and takes no change from the evolution.

## Tested

`crates/app-host/tests/durability.rs`: a cut at every write of install, replacement (also one that must prune
first), take-back, activate, setting trusted tests, removal and saving, and half a write in each; one flipped bit in
every byte of every file; damage to each copy of the manifest and both, to versions and states; a failure at every
activation step; traps in init, view and tick across 20 restarts. `records.rs`: trusted tests, records of the first
format. `reliability.rs`: 100 updates with the states kept and 1000 openings, with medium and heap flat.
`memory.rs`: 100 manifests held in under 30 KB; no source is held. These are simulated on
host memory; nothing here has been run on the phone.
