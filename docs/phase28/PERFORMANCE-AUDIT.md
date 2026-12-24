# Performance measurement audit

What could be measured before this phase, what was missing, and what now exists. It covers the measuring tools only,
not the kernels. Nothing here is a speed result.

## Already there

| Tool | What it gives | Limit |
|---|---|---|
| `bmllm bench` (`crates/benchmark`) | schema-v2 record: prefill, TTFT, token times, tokens, memory, provenance | hosted runs read no temperature or clock |
| `tools/benchcmp` | strict comparison of Android and bare-metal records | does not read llama.cpp records |
| `tools/bench/llamacpp_tokens.c` | llama.cpp on the same token ids, same timing boundaries | |
| `tools/bench/android-vs-llamacpp.py` | alternating runs at held clocks | three rounds, one reply length, no statistics beyond median and range; a run started hot after 3 minutes of waiting |
| `tools/bench/phase22.py` | host and device driver from Phase 22 | |
| `bmllm kbench` | one core, the loaded model's FFN matrices, 1 and 16 tokens | no other types, token counts or thread counts |
| `bmllm membench`, `profile-mem` | read, write, copy and latency; pool round | one working-set size |
| `docs/phase27/PROFILING.md` | per-operation times from the engine itself | our engine only |

`crates/benchmark` (statistics, runner timing) and `tools/benchcmp` are unchanged.

## Added

| Tool | Question it answers |
|---|---|
| `android-vs-llamacpp.py` (extended) | is it faster, by how much, how sure; peak memory |
| `android-profile.py` | cycles per prompt token by function and thread, for both engines; hardware counters |
| `bmllm-micro` + `roofline.py` | bandwidth by size and threads, cost of a worker round, GEMV/GEMM by type and tokens; is each bound by compute, memory or waiting |
| `android-sustained.py` | speed, temperature and clocks per minute over 1 to 30 minutes |

## How the profile excludes loading

Each engine is recorded at a 512-token and at a 1-token prompt, one reply token. Load, hash, repack and set-up happen in
both and cancel in the difference, which is divided by 511. Symbols that are clearly loading are also left out. Load is
threaded and not exactly repeatable, so small or negative entries are noise. The short run includes one token of output
layer and sampling, so those cancel too: the figure is the cost of reading a further prompt token, not of writing one.

Unverified until run on the phone: the exact columns of this simpleperf's `--csv --raw-period` report (the raw text is
kept, and `--reparse` reads it again), and which raw counters the Snapdragon 870 offers (missing ones are listed as
unavailable with the message).

## Reading the roofline

`bmllm-micro` uses random weights and times the kernel alone: no activation quantisation, no layer around it. Its
matrices are 256 x 1024 (stays in cache) and 8192 x 2048 (streamed). The memory roof assumes the weights are read once
per batch; a kernel that reads them once per token shows as far below both roofs. The compute roof is the one-thread
in-cache rate times the thread count, which assumes equal cores (the A77 prime core is faster than the other three).
A case is `waiting` if one empty worker round is a quarter of its time or more. These are estimates to direct work, not
proof of a cause; confirm with counters from `android-profile.py`.

On the phone:

```sh
adb push target/aarch64-linux-android/release/bmllm-micro DIR/
adb shell 'cd DIR && taskset f0 ./bmllm-micro --threads 1,4 --verify --json micro.json'
adb pull DIR/micro.json . && python3 -I tools/bench/roofline.py micro.json
python3 -I tools/bench/android-profile.py --serial S --dir DIR --ours ours=bmllm --llama llamacpp-tokens \
  --model /data/local/tmp/M.gguf --out OUT/profile
```

`--verify` also checks the phone's kernels against the scalar reference on the small matrix.
