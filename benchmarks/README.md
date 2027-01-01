# Benchmarks

[Alpha 2 measurement protocol](../docs/PERFORMANCE.md) · [POCO results](../docs/phase50/README.md)

Shared benchmark definitions, prompt corpus and hosted/Android/bare-metal
comparison workflow. Schema v1 is documented in
[`docs/benchmark-schema.md`](../docs/benchmark-schema.md); measurement rules
are in
[`docs/benchmarking-methodology.md`](../docs/benchmarking-methodology.md).

## Contents

- `matrix.toml` — the standard matrix shared by Android and bare metal:
  workers `{1,2,4,8}`, prompt tokens `{32,128,512,1024}`, output tokens
  `{32,128,256}`, at least 5 measured repetitions and 1 warm-up, greedy
  sampler, fixed work (`stop_at_eos = false`).
- `matrix-android-emulator.toml` — small documented emulator matrix
  (smollm2-135m q4_0, workers `{1,2,4}`, prompt `{32,128}`, gen `{32}`).
- `prompts/benchmark_corpus.txt` — fixed text corpus tokenized by the model
  tokenizer and repeated/truncated to the requested prompt-token count. The
  exact token list and SHA-256 are stored in every record.
- `results/host/<date>/`, `results/qemu/<date>/`,
  `results/android-emulator/<date>/` — committed schema-v1 records grouped by
  evidence/platform (see `results/README.md` and `docs/benchmark-report.md`).
  Host/emulated records are never hardware claims.
- `report/` — `benchcmp` output (`results.csv`,
  `primary-comparison.csv`, `report.md`, `parity.md`, five SVG charts). The
  primary Android-physical vs physical-bare-metal comparison is
  `not yet measured — physical device required` with `N/A` everywhere until
  physical-device records exist.
- `results/raw/` — local output directory (git-ignored). Never copy
  `tools/benchcmp/tests/fixtures/` here: those files are clearly synthetic
  (`synthetic_*.json`) and are not measurements.

## Hosted (`bmllm bench`, HostDevelopment only)

```sh
cargo build --release -p platform-hosted --bin bmllm
./target/release/bmllm bench \
  --model models/stories260K-f32.gguf \
  --prompt-tokens 32 --gen 32 --ctx 128 --workers 1 \
  --reps 5 --warmup 1 \
  --json benchmarks/results/raw/host-stories260K-f32-p32-g32-w1-c128.json
```

Flags: `--model M` (required), `--prompt-tokens N` (default 128),
`--gen N` (default 32), `--ctx N` (default model context length),
`--workers N` (default available parallelism), `--reps N` (default 5),
`--warmup N` (default 1), `--json OUT` (prints JSON to stdout if omitted),
`--backend scalar|aarch64`, `--temp/--top-k/--top-p/--seed`,
`--stop-at-eos` (off by default: fixed work always emits `--gen` tokens).

The hosted runner records `BootEnvironment::MacosHosted`/`LinuxHosted`,
`EvidenceLevel::HostDevelopment`, commit/build/compiler from `crates/benchmark/build.rs`,
compile-time `target_features`, runtime CPU features, streaming file SHA-256,
and `null` for absent sensors/energy/system-memory values. Host results are
development evidence and are **never** hardware claims.

## Comparing Android and bare-metal results

`tools/benchcmp` reads any number of schema-v1 JSON files and merges matching
records by `(model_sha256, quantization, prompt_sha256, gen, workers, ctx)`:

```sh
cargo run -p benchcmp -- \
  --out benchmarks/results/compare-myphone \
  --title "alioth scatter vs bare metal" \
  benchmarks/results/raw/android-*.json benchmarks/results/raw/baremetal-*.json
```

Outputs in `--out`:

- `results.csv` — one row per comparison group with per-platform medians,
  speedup, latency reduction and parity status (`N/A` when missing);
- `primary-comparison.csv` — Android-physical vs physical-bare-metal summary
  (`not yet measured — physical device required` and all `N/A` when absent);
- `report.md` — evidence-flagged Markdown report and refusal reasons;
- `parity.md` — primary hardware parity plus cross-platform functional token
  parity (`match`/`diverge` and first divergence index) across all evidence
  levels;
- `prefill.svg`, `decode.svg`, `ttft.svg`, `memory.svg`, `sustained.svg` —
  charts drawn by benchcmp's hand-rolled SVG writer (physical-device pairs
  only; `N/A` when no physical comparison exists).

benchcmp **refuses** to compare records whose model SHA-256, prompt SHA-256,
quantization, sampler or backend differ, and prints the reason. Host/QEMU
inputs are labelled `NOT hardware` and are never plotted as hardware
comparisons. Missing data is emitted as `N/A`; values are never invented.

## Phase 18 workload harness

One config describes a comparable workload for all runners:
`benchmarks/workloads/smollm2-135m-q4_0.toml` (model sha256, quantization,
exact 128 prompt token ids, context 2048, 32 generated tokens, 4 threads,
affinity, warm/cold load, repetitions, thermal/battery preconditions).

```sh
tools/bench-host.sh --dry-run
tools/bench-baremetal.sh --target qemu --dry-run
tools/bench-baremetal.sh --target alioth --dry-run   # PENDING device window
tools/bench-android-llamacpp.sh --serial S --device-bin /data/local/tmp/llama-bench --dry-run
tools/bench-android-ounpu-cpu.sh --serial S --device-bin /data/local/tmp/ounpu-bench --dry-run
tools/bench-android-ounpu-accelerated.sh --serial S --device-bin /data/local/tmp/ounpu-bench --dry-run
```

See `docs/phase18/benchmark-harness.md` for runner details, the device adapter
protocol, compare refusals and PENDING items, and
`docs/phase18/profiling.md` for the profiler and overhead measurements.
