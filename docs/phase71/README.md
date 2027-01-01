# Phase 71 records

`bmllm context-lab` reports, made by `tools/context/bench.sh`. Tables and limits
are in `docs/CONTEXT-BENCHMARKS.md`.

- `oracle-*`: the full cache at 512 tokens, every workload, three seeds.
- `fidelity-*`: NLL, logit differences and memory, one needle.
- `speed-*`: run alone; the only speeds here that may be used.
- `recall-*`, `long-*`: facts found; past 8192 tokens only the managed modes.
- Speeds in the other files were taken on a busy machine. Do not use them.

Rows of an earlier `hybrid` and of one mode that is not in this repository were removed.
