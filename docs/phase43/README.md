# Phase 43 · Split one Llama model across two processes

The hosted pipeline partitions dense Llama GGUF transformer blocks into two contiguous ranges. It renumbers the second range locally and copies shared tensors, including embeddings and the output head, into both files for loader compatibility. Each worker loads one partition and keeps its own layer KV state. The first stage embeds a token and sends an f32 residual row through the coordinator. The second stage finishes the layers and returns full f32 logits for greedy selection.

From the repository root with the model available, run

```sh
cargo build --locked --release -p platform-hosted --example shard
python3 -B tools/phase43/pipeline.py models/smollm2-135m-instruct-q4_0.gguf \
  --ids 1 42 123 --generate 3 --verify
```

The default split is halfway. Use `--cut N` to give the first worker N layers. The coordinator uses temporary disk space for both partitions. It streams weights on startup. The optional verification process additionally loads the original full model and compares all returned logits byte for byte against ordinary scalar decode.

For an SSH-capable second host, install the same revision's native hosted example as `shard` on its PATH, configure a trusted SSH host key and batch login, then add `--last-host user@host`. This transfers the second partition and sensitive activations to that host. Only use an authorized host. The remote path requires clean binary stdio. See [Phase 50](../phase50/README.md) for deadlines, replay and Android transport.

This experimental interface uses token IDs, scalar CPU execution, fixed generation length and at most 256 decoded positions or the model context limit, whichever is smaller. It targets conventional dense Llama models supported by the Phase 26 tensor reader. It runs separately from the phone HTTP pool. USB and wireless ADB passed [Mac-to-Android parity and recovery tests](../DISTRIBUTED.md). SSH, bare-metal transport, other architectures and throughput gains remain unverified.

Local SmolLM2 Q4_0 produced two 47,634,080-byte partitions and 2,304-byte activation rows. Stories15M Q4_0 also passed with an uneven split at layer one. Both matched full-model logits. See [Phase 44](../phase44/README.md) for prefix reuse.
