# Comparing with llama.cpp on the POCO F3

Status: the scripts and `bmllm-micro` are tested on the Mac, the scripts against a fake phone and made-up data.
No result is stated here. Phone rounds with f16 K/V on both sides (they passed `--kv f16`) are in
`benchmarks/results/phase28-android/2026-12-24-qwen-q4km-f16-low` (held low clocks) and
`benchmarks/results/phase28-android/2026-12-24-qwen-q4km-f16-normal` (the phone's own clocks).

## Rules of a fair run

Same model file (its sha256 is recorded), same prompt token ids (from `bmllm`, handed to llama.cpp as a file), same
context, four threads on cores 4 to 7, no warm-up run, engines alternating with the order rotating each round, llama.cpp
at commit `5f5aa6d` built for `armv8.2-a+dotprod+fp16` with its own defaults (`tools/bench/llamacpp_tokens.c`), and
the same K/V type: llama.cpp's default is f16, `bmllm bench`'s is f32, so the scripts pass `--kv f16` to `bmllm` unless
the engine's own arguments name `--kv`. `summary.md` prints both types. Every run
starts with the big cores under 45 C and is killed at 85 C. Speeds are compared round by round.

## Running it

The engine files are already in `DIR` on the phone; no script pushes anything.

```sh
# held clocks (needs root; restored at the end, on errors and on Ctrl-C)
python3 -I tools/bench/android-vs-llamacpp.py --serial S --dir DIR --ours 'ours=bmllm --kv f16' --llama llamacpp-tokens \
  --model /data/local/tmp/M.gguf --prompts 32,128,512,2048,4096 --gen 32,128,512 --rounds 5 --out OUT/held
# the same as the phone runs itself
python3 -I tools/bench/android-vs-llamacpp.py ... --free-clocks --out OUT/free
# only if a run was killed with SIGKILL
python3 -I tools/bench/android-vs-llamacpp.py --serial S --restore OUT/held/limits.json
```

`--dry-run` lists every run. The full matrix is 150 runs for one build and llama.cpp; a first pass is
`--prompts 32,512,2048 --gen 32`. A campaign stops if the phone does not cool in 10 minutes; what was measured is kept
and `meta.complete` is false.

## What is recorded

| File | Content |
|---|---|
| `summary.md` | median and range of reading and writing tok/s, TTFT, pooled P95 token time, peak memory; paired ratio to llama.cpp with a 95 % interval; token agreement |
| `summary.csv` | n, median, mean, standard deviation, min, max, interval, per metric |
| `runs.csv`, `results.json` | every run with temperatures and clocks before and after; sha256 of model and binaries, engine commits, compilers, Android build |
| `<engine>-p<N>-g<G>-r<R>.json` | the engine's own record |

Limits of the figures:

- The interval is Student's t on the mean, from three rounds on; with five rounds it is wide and says little about
  differences under a few percent.
- Peak memory is the process's `VmHWM`, sampled every 0.2 s. It includes mapped or read model pages, and the two engines
  load differently (llama.cpp maps the file), so it compares process footprints, not working memory.
- The sampler runs on cores 0 to 3 and forks `sleep` five times a second; both engines pay the same.
- The compiler of each binary is read from its `clang version` string; `unavailable` if it has none. `bmllm` also
  records its own rustc version.
- Temperatures are the `cpu-1-*` (big core) sensors. L3 and memory clocks are recorded, never set.

The process returns 1 if our own builds did not generate the same tokens.

## Sustained speed

```sh
python3 -I tools/bench/android-sustained.py --serial S --dir DIR --ours ours=bmllm --model /data/local/tmp/M.gguf \
  --minutes 10 --out OUT/sustained-ours        # 1, 5, 10 or 30
python3 -I tools/bench/android-sustained.py --serial S --dir DIR --llama llamacpp-tokens --ids p512.ids \
  --model /data/local/tmp/M.gguf --minutes 10 --out OUT/sustained-llama
```

It reads temperatures and clocks and changes nothing (`p512.ids` comes from a comparison run). Each run loads the model
again, so the cores are not busy all the time; the `busy` column says how much. Run the two engines from the same start
temperature.
