# Distributed inference

Choose by workload. For many independent prompts, use the API pool. To experiment with splitting one dense Llama model, use the two-stage pipeline. These commands run from the repository root with Python 3.9 or later.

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

Each stage transfer, step or rewind has a deadline. A lost connection or timeout restarts the pair once by default across the invocation. Completed prompts stay complete. Invalid frames, stale cursor acknowledgements and logit differences abort the run. Start a fresh process for a different trust boundary. See [split constraints](phase43/README.md) and [prefix rules](phase44/README.md). Two physical phones, SSH performance and durable KV migration remain unverified.
