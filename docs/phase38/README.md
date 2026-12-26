# Phase 38 progress · 26 December 2026

## Changes

- Storage delegates reads of unframed files directly to the underlying range reader, including when an interrupted migration left a broken slot. Framed records still use checksum verification. Eviction removes chat names and saving a new identity checks for orphan names before writing.
- The app builder can rename an existing app or change the size and colour of one named button in a single checked batch. For example, try `Make the Roll button huge and green`. Ambiguous instructions go to the model. There are two new ready-made changes, Square for the calculator and Clear for dice. The default gives each failing edit type an initial answer and up to three repairs, subject to the overall token and reply limits.
- With apps enabled, ask the model to describe a small app based on a picture or a spoken question. Enter `/apps from-reply` locally to use the latest answer as the request. It must fit in 1,024 bytes. Review the generated app before keeping it. This passes text to the builder. It does not send a photo to the builder or execute commands in the reply.
- With the tune feature, `bmllm.tune=sustained` compares decode worker counts over 64 generated tokens per measurement. A rise of 2 °C from the start of a run stops tuning. This conservative experimental cutoff needs hardware calibration. Existing idle, battery, thermal and memory checks still apply. The 16-token `idle` mode is unchanged. The two goals share a profile file but reject one another's results.

## Verification

- A disposable exFAT image test installs a counter, saves 20 taps and an experience record, then injects a power cut at successive writes of the next save. Remounting recovers 20 or 21 and the experience entry. The QEMU launcher test restored a note from FAT32 after restart.
- A two-minute hosted Stories15M run on ARM64 repeated 305,472 decode steps without token divergence. The largest sampled process RSS was 26,672 KiB. Other builds and inference ran concurrently. These measurements do not establish phone performance.
- On the original 30 requests LFM3 scored 20 PASS, 1 MORE, 9 FAIL versus 16, 1, 13 previously. This is a regression set. A passing check can miss unwanted behaviour. For example, own-cool accepted a button bearing the requested words where a heading was intended.

## App trial

The new [100-request development set](../../tools/phase38/requests.txt) scored **80 strict passes**, 6 successes with extra changes and 14 failures with LFM3-Omni-2B Q4_0, greedy, four workers. The unchanged-template control scored zero. The 85-pass gate remains open. This is builder performance including deterministic commands. Related requests share tests and the author knew the implementation.

| Group | Pass | Extra changes | Fail |
|---|---:|---:|---:|
| New app | 37 | 0 | 3 |
| Ready-made feature | 22 | 5 | 3 |
| Title | 8 | 1 | 1 |
| Appearance | 10 | 0 | 0 |
| Custom edit | 3 | 0 | 7 |

[Per-request results](results.tsv) include one rerun of p097 after tightening the test to require a text widget. The original check accepted a button with an unrelated action. The new check correctly fails it. Custom edits, especially initial values and labels, are the largest remaining source of failures.

The Alioth ARM64 image compiled with apps and tuning enabled using Stories15M as the embedded build fixture. It was not booted on a phone.

## Repeat locally

```sh
cargo test --locked -p app-host -p persist -p tui --features tui/apps,tui/tune
cargo clippy --locked -p app-host -p persist -p tui --features tui/apps,tui/tune --all-targets -- -D warnings
tools/qemu-apps.sh
BMLLM_MODEL_PATH="$PWD/models/stories15M-q4_0.gguf" kernel/mkimage.sh --features alioth,apps,tune
cargo build --release -p platform-hosted --features apps
SECONDS_EACH=120 tools/phase38/soak.sh
target/release/bmllm app-trial none tools/phase38/requests.txt
target/release/bmllm app-trial models/lfm3/LFM3-Omni-2B-Q4_0.gguf tools/phase38/requests.txt --workers 4 >target/phase38.tsv
python3 tools/phase38/score.py target/phase38.tsv --gate
```

## Open release checks

Keep the phone's internal storage untouched. The Alioth build still uses volatile storage. A persistent device volume needs an approved location, backup and recovery testing. Validate touch, camera and speech together, rollback, a one-hour heat and memory run, and energy per token on hardware. GPU scheduling and power-aware tuning remain open. Collect an independent, blinded request set before claiming the 85% target. No release was published.
