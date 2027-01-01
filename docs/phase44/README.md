# Phase 44 · Coordinated KV-cache reuse

Build the [Phase 43 workers](../phase43/README.md), then submit several token sequences in one process.

```sh
python3 -B tools/phase43/test_pipeline.py
python3 -B tools/phase43/pipeline.py models/smollm2-135m-instruct-q4_0.gguf \
  --ids 1 42 123 --next 1 42 7 --next 1 42 7 --next 5 6 --verify
```

Each line reports the generated IDs and reused positions. The example reuses 0, 2, 2 and 0 positions respectively. The coordinator retains IDs actually decoded, excluding the final prediction. It finds the longest matching prefix and replays at least the last prompt token to obtain fresh logits.

Both workers compare their current position against the coordinator's cursor, truncate to the same boundary and acknowledge the old and new positions before decoding resumes. A disagreement or short frame aborts the pipeline. Stale slots are overwritten during decode. Truncation does not erase memory. Verification rewinds a full-model reference to zero on every prompt and compares each recomputed position.

By default the cache belongs to one trusted pipeline session. [Paired checkpoints](../DISTRIBUTED.md#checkpoint-and-resume) also allow a fresh pair of workers to restore the same prefix. Use separate processes across trust boundaries. Only the most recent sequence is retained. Workers hold their own layers' KV tensors throughout. Transport loss triggers bounded prompt replay as described in [Phase 50](../phase50/README.md).
