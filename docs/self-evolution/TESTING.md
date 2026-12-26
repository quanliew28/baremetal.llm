# Self-evolution: tests

| What | Command |
|---|---|
| Crates | `cargo test -p agent -p applang -p app-host` |
| Screens, launcher, jobs, held decoding | `cargo test -p tui --features apps` |
| Bare metal build | `tools/ci/nostd.sh no-std-core` |
| Kernel in QEMU, by touch, with a restart | `tools/qemu-apps.sh` (pictures in `target/qemu-apps/`) |
| Real model, one task with tools | `cargo run --release -p platform-hosted --features apps -- agent MODEL "TASK"` |
| Real model, 30 requests for apps | `... -- app-trial MODEL tools/self-evolution/requests-2.txt` |
| Real model, the scenarios of the brief | `... -- app-demo MODEL --out DIR` |
| Idle tuning in QEMU, with a simulated temperature | `tools/qemu-tune.sh` |
| Fuzzing | `cargo +nightly fuzz run tap_source` (also `tap_bytecode`, `agent_reply`, `app_records`) |
| Everything | `tools/verify-public.sh` |

- **No model:** `app-trial none REQUESTS` shows what the requests give without one. A trial without that control says little.
- **Scripted models** in tests give replies that the same grammar must allow; they show the program's part, not the
  model's.
- **Reviews:** `review2.rs` in three crates has one test for each finding of [`REVIEW-2`](reviews/REVIEW-2.md).
- **On a phone** the image is started from RAM, with the watchdogs and the heat limits as they are, and driven through
  the USB console: `key TEXT`, `enter`, `back`, `tap X Y`. An app's buttons are chosen by typing the start of their words.
