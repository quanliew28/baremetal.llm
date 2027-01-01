# Distributed inference

Choose by workload. For many independent prompts, use the API pool. To experiment with splitting one dense Llama model, use the two-stage pipeline. These commands run from the repository root with Python 3.9 or later.

`tools/devices/devices.py` does both of the following with one command, also with an iPad mini 4: [how to](../tools/devices/README.md).

## Independent prompts

Each worker needs a complete model. Follow [API setup](phase36/OPENAI-API.md) and [peer configuration](phase41/README.md). Put trusted endpoints in a local JSON file outside the checkout. Set the named key variables privately. Every eligible worker can see prompts and retries. Use isolated USB or protected transport.

```sh
printf '%s\n' 'Name a planet.' 'Name a star.' |
  python3 -B tools/phase41/pool.py "$HOME/peers.json" smollm2-135m-instruct-q4_0 --policy balanced
```

```mermaid
flowchart LR
  Queue[Input lines] --> Check[Probe configured peers]
  Check --> Rank[Rank ready workers]
  Rank --> A[Worker A]
  Rank --> B[Worker B]
  A --> Output[Restore input order]
  B --> Output
  A -->|Transient failure| Rank
```

Without adaptive options the next idle peer takes work. A policy enables calibration and progress events on stderr. Read the final JSON on stdout. Check each result for errors, retries and token-limit truncation. The optional reducer receives the combined answers. See [scheduling policies](phase42/README.md).

## One model in two stages

Start locally on a POSIX host with the model already in `models/`. Verification adds a full-model reference process, so allow enough RAM and temporary disk space.

```sh
cargo build --locked --release -p platform-hosted --example shard
python3 -B tools/phase43/pipeline.py models/smollm2-135m-instruct-q4_0.gguf \
  --ids 1 42 123 --next 1 42 7 --generate 3 --verify --timeout 60 --retries 1
```

Expect two JSON records with `verified` true and `reused_positions` of 0 and 2. The coordinator keeps the token history. Each worker keeps only its layers’ KV state. Shared tensors are duplicated.

```mermaid
flowchart LR
  Prompt[Token IDs] --> First[First layers and local KV]
  First -->|Residual row| Last[Final layers and local KV]
  Last -->|Logits| Select[Greedy selection]
  Select -->|Next ID| First
  First -->|Transport loss| Restart[Restart both stages]
  Last -->|Transport loss| Restart
  Restart -->|Replay current prompt| Prompt
```

For Android, cross-compile the same example with the Android NDK linker and `--target aarch64-linux-android`. Stage the executable as `shard` in a dedicated temporary directory on the authorized device. Add `--adb SERIAL /data/local/tmp/DIR/shard` using its actual serial and directory. Use one transport for a phone visible twice. Remove the staged executable and directory after the run. Weights travel through standard input.

Each stage transfer, step or rewind has a deadline. A lost connection or timeout restarts the pair once by default across the invocation. Completed prompts stay complete. Invalid frames, stale cursor acknowledgements and logit differences abort the run. Start a fresh process for a different trust boundary. See [split constraints](phase43/README.md) and [prefix rules](phase44/README.md). Two physical phones and SSH performance remain unverified.

## Checkpoint and resume

Build the current `shard` example on both hosts. The checkpoint protocol needs matching workers. This example saves a five-position prefix on the coordinator and starts fresh processes to continue it. Add the same `--adb SERIAL /data/local/tmp/DIR/shard --fallback-local` to both commands for a staged Android worker.

```sh
model=models/smollm2-135m-instruct-q4_0.gguf
cache_dir=$(mktemp -d)
python3 -B tools/phase43/pipeline.py "$model" --verify --checkpoint "$cache_dir/chat.kv" \
  --ids 1 42 123 --generate 3
python3 -B tools/phase43/pipeline.py "$model" --verify --checkpoint "$cache_dir/chat.kv" \
  --resume --ids 1 42 123 198 198 57 --generate 3
rm "$cache_dir/chat.kv"
rmdir "$cache_dir"
```

Each completed prompt saves decoded IDs and compact F32 rows for both partitions before the coordinator prints its result. The final prediction is still pending decode. Pass the full desired token sequence on resume, including that prediction if continuing generation. The pipeline truncates both caches to the common prefix and recomputes at least the final input position for fresh logits. Verification runs the full reference from zero and compares every recomputed logit vector byte for byte.

Keep the file in a private host directory with one writer. It contains sensitive model state and tokens in plaintext. The coordinator uses a private temporary file and publishes both halves together. New runs refuse an existing file. Resume checks a format version, a digest of both ordered partitions, lengths and a checksum. These detect accidental changes. Only use trusted files. Each partition is limited to 256 MiB of saved KV data. The coordinator also needs RAM for both snapshots during transfer. Delete the file when finished.

## Failover and rejoin

With `--fallback-local` the coordinator restarts the shard pair on the host after transport loss. It restores the last saved boundary when available and retries only the unfinished prompt. The next prompt tries the remote stage again. Each prompt has its own `--retries` budget in this mode. Without this option, the default restart budget covers the entire invocation. The host must be able to run both partitions.

This policy responds to availability at a fixed layer cut. It does not move the cut according to speed. A worker retry cannot print a partial generation. If the coordinator itself dies between replacing a snapshot and printing output, callers must reconcile their own request history.

## Mac and POCO F3 results

Build the host example as above. With the Android target and NDK linker configured, build the matching phone example and select each authorized transport separately. The harness stages a temporary executable on Alioth, streams weights, interrupts its own last-stage connection and cleans up. The two serials below refer to the same phone.

```sh
cargo build --locked --release -p platform-hosted --example shard --target aarch64-linux-android
model=models/smollm2-135m-instruct-q4_0.gguf
python3 -B tools/phase43/recovery.py "$model"
python3 -B tools/phase43/recovery.py "$model" --serial "$USB_SERIAL"
python3 -B tools/phase43/recovery.py "$model" --serial "$WIFI_SERIAL"
```

[Recorded outputs](shard-recovery.json) for SmolLM2 135M Instruct Q4_0 follow. Times are individual end-to-end observations including process startup, partitioning, transfer and full-model verification. They do not measure steady-state decode speed.

| Placement | Initial request | Fresh process with resume | Logits and recovery |
|---|---:|---:|---|
| Mac simulation | 0.789 s | 0.844 s | Passed |
| Mac + POCO over USB | 2.481 s | 2.451 s | Passed |
| Mac + POCO over Wi-Fi | 3.163 s | 3.004 s | Passed |

Each partition was 47,634,080 bytes. The initial generation produced `198 198 57`. Restoring five positions produced `3543 719 281`. During a third prompt the harness stopped the last-stage client after one new position. Local takeover restored eight positions, reused two and emitted `198 1 4093` once. The phone then rejoined, restored five positions and produced `198 198 57` once for the original prompt. All three placements passed. This exercises a process disconnect while Android stays online. Physical cable removal, phone reboot and two-phone operation remain untested.
