# Worker pool, core choice and the execution planner

Status: VERIFIED ON HOST (correctness), CROSS-COMPILED, IMPLEMENTED BUT UNBENCHMARKED. No speed is claimed; this Mac
is not evidence. With no new flag and no profile file, worker counts, chunk and kernels are those of before.

## Pool audit (`platform/hosted/src/lib.rs`, `ThreadPool`)

| Point | Found | Done |
|---|---|---|
| waiting | workers spin 500 us, then sleep on a condvar; the caller spins 5 ms. No yield | kept: idle power is bounded |
| wake-up | one `notify_all`, only when a worker sleeps | kept |
| false sharing | claim counter, done counter, `active` and the polled epoch shared cache lines | each on its own 128-byte line |
| fewer workers for a phase | not possible without a second pool | `set_active_workers`: the others sleep, using no CPU |
| late last worker | counted (`wait_ns` of thread 0) but not shown | `bmllm bench --worker-stats` |
| task sizes | chosen in `inference-core` (`workers * 4`), claimed dynamically | unchanged, see below |
| rounds per token | Qwen3.5 0.8B Q4_K_M, 4 workers: 151 per written token; 385 for a 64-token prompt chunk | unchanged |

Rounds were counted on the host from thread 0's `runs` (9 minus 1 generated tokens, over 8). The count can differ where
kernels or the inline threshold differ.

## Core choice

CPUs are ranked by `cpu_capacity`, then `cpuinfo_max_freq`, from sysfs; no CPU number is built in.

- `--cpus auto|all|topN|LIST` binds the process to those, fastest first.
- `--pin` gives each thread one CPU, the calling thread the fastest, which also runs the serial parts.
- `--prefill-workers N`, `--decode-workers N`: threads for reading and writing. A phase uses the first N of the pinned
  CPUs. Precedence: phase flag, then `--workers`, then the number of CPUs in `--cpus`, then the old default.
- `--batch 16..128`: the prefill chunk (default 64).

The Android app is unchanged.

## Planner (`crates/exec-planner`, `no_std`, no allocation)

`bmllm tune --model M` tries worker counts, chunks 16/32/64/128, the K-quant prompt kernels and writing workers, one
change at a time, for about 15 s after loading (`--budget`). A candidate must be 3 % faster than the one held. The
result is written to `M.bmtune`. It is discarded if the device, CPU list and features, model (length and a hash of its
ends), quantization, kernels or program version differ, or if it is damaged. Manual flags and `BMLLM_KQUANT` win.
`run` uses a matching file by itself; `bench` only with `--tuned FILE`, so comparisons are not changed by a stray file.
Nothing tunes at start-up.

## Uneven cores

Tasks are claimed dynamically, so a slow core takes fewer, but the last task on a slow core still delays the join. The
phone profile (main thread 2.2 M cycles per prompt token in `ThreadPool::run`, workers 0.75 M waiting) says this
matters; it does not say how much is the prime core finishing early. Weighted or shrinking tasks would be a change in
`inference-core` (`split_rows`, `matvec_fused`). Decide after the `--worker-stats` runs below.

## Phone measurements that decide the defaults

`bmllm-p28` is this branch's build, `bmllm-base` the branch it started from, both in DIR. `M` is the model on the phone.
The comparison script passes `--workers 4`, so every configuration names both phase counts.

```sh
B=bmllm-p28
python3 -I tools/bench/android-vs-llamacpp.py --serial S --dir DIR --model M \
  --prompts 512 --gen 128 --rounds 5 --llama llamacpp-tokens --out OUT/cores \
  --ours base=bmllm-base --ours new=$B \
  --ours "c1=$B --cpus top1 --pin --prefill-workers 1 --decode-workers 1" \
  --ours "c3=$B --cpus 4-6 --pin --prefill-workers 3 --decode-workers 3" \
  --ours "c4=$B --cpus top4 --pin --prefill-workers 4 --decode-workers 4" \
  --ours "c6=$B --cpus top6 --pin --prefill-workers 6 --decode-workers 6" \
  --ours "c8=$B --cpus all --pin --prefill-workers 8 --decode-workers 8"
```

`4-6` is this phone's three non-prime big cores. Then the chunk, with the best cores (here top4):

```sh
python3 -I tools/bench/android-vs-llamacpp.py --serial S --dir DIR --model M \
  --prompts 512 --gen 32 --rounds 5 --out OUT/batch \
  --ours "b16=$B --batch 16" --ours "b32=$B --batch 32" --ours "b64=$B --batch 64" --ours "b128=$B --batch 128"
```

Who waits, and what a round costs:

```sh
adb shell 'cd DIR && for n in 3 4 6 8; do echo n=$n; ./bmllm-p28 bench --model M --prompt-tokens 512 --gen 32 \
  --ctx 600 --reps 1 --warmup 0 --repack --cpus top$n --pin --worker-stats --json o.json 2>&1 | grep -E "^worker|tok/s"; done'
adb shell 'cd DIR && taskset f0 ./bmllm-micro --only rounds --threads 2,4'
```

The planner itself (compare its choice with the tables above):

```sh
adb shell 'cd DIR && time ./bmllm-p28 tune --model M --out M.bmtune && cat M.bmtune'
```

A default changes only if it wins at both prompt and writing speed, or wins one and loses neither, over five rounds.
Also run `c6` and `c8` with free clocks and sustained (`android-sustained.py`) before choosing them: heat.
