# Long-context benchmarks on the host

These workloads are this project's own. They are not RULER or LongBench, and
their numbers cannot be compared with published scores.

All runs are on one Mac, on the CPU. Nothing here was measured on a phone.

## Command

    bmllm context-lab --model M --modes full,sliding,horizon --workload needle \
        --lengths 2k,8k --seeds 3 --json F --csv F

`bmllm context-lab --help` lists the options. The same modes are on
`bmllm run` (also called `generate`) and `bmllm bench` as `--context-mode`,
`--context-profile`, one flag per setting, `--experimental-context`
(hybrid and int4) and `--context-dir`. `bmllm chat` takes them too.

`tools/context/bench.sh` holds the runs below and `tools/context/tables.py`
writes the tables from their JSON. The records are in `docs/phase71` and
`docs/phase76`.

## How a run works

- For one length, workload and seed, one document is built and every mode gets
  the same ids, threads and greedy sampling. Modes run one after the other, the
  full cache first.
- The document is filler with the facts placed in it. The questions follow it.
  Recall counts whether the expected text is in the answer. A negative question
  passes when none of the stored values is given, which is a weak test.
- The `cloze` form continues the document: "The pass code of the red door is".
  The `chat` form puts document and question in one user turn.
- After a question the session goes back to the end of the document. Where that
  is not possible it reads the document again.
- NLL and logit differences are over the last 32 tokens of the document, one at
  a time, against the token that follows. Differences are against the full
  cache on the same ids.
- `length` is document plus question in tokens. `resident` is what the context
  holds in RAM, pages included, without weights and session scratch. RAM pages
  are RAM. Only the file backend counts as storage.
- Budget: 256 MiB in every mode. Defaults otherwise: window 1024, sinks 16,
  page 64, int8 pages, 8 pages a layer. At 512 and near it the window holds the
  whole document, so the managed modes barely differ from the full cache.
- Temperature and energy cannot be read on macOS. They are `null` with the
  reason.

## Limits of these results

- One small model (SmolLM2-135M instruct, Q8_0) does the mode comparison, past
  512 tokens with three seeds at most. A difference of a few answers is noise.
- The chat form fails for SmolLM2 on most workloads even with the full cache, so
  only the cloze form is used to compare modes.
- UUID-like passkeys and, for some models, negative questions fail with the full
  cache. They are left out of the mode comparison.
- SmolLM2 was trained for 8192 tokens. Past that only the managed modes run.
- The lab does not run the session restoration workload. Restoring is covered by
  tests that compare a restored session bit for bit.
- Speeds in the JSON and CSV of the recall, oracle, fidelity, long and
  stability runs were taken while other work ran on the machine. Do not use
  them. The same holds for `fastest_decode` in their summaries.
- The runs call the AArch64 backend directly. None went through
  `TimingBackend`, `PagedBackend` or `PhaseWorkers`.

## What the numbers say

- **`quantized`** (int8) halves the cache at every length and answered as much
  as the full cache in every table. It is slower. These
  tables were made before it could read four queries at a time; since then its
  prefill at 8192 is twice as fast. See the [report](phase72/README.md#10-speed).
- **`horizon`** saves 35% at 8192 and is faster than the full cache there. It
  answered 28 of 51 questions at 4096 against 31. It found none of the seven
  distractor facts, of which the full cache found four. With pages in RAM its
  memory grows until the budget is full, and then the oldest pages are dropped.
- **Managed modes cost more than the full cache in short sessions.** Their
  buffers are allocated up front. With the default window `horizon` breaks even
  near 2048 tokens.
- **Past 8192 tokens no mode found any fact.** The model was not trained for
  that length and there is no full-cache run to compare with, so these runs
  show bounded memory only.
- `auto` picked the full cache in every one of these runs, because it fitted.
- p95 and p99 of `horizon` are several times its median: some tokens refresh
  the page choice.

### Disk reads and the page index (2026-12-31)

SmolLM2 135M Instruct Q8_0 on an Apple M5, `horizon`, pages in files, one
needle document of 8192 tokens. macOS keeps page files in its file cache, so by
default a run reads almost nothing from the disk. `--uncached` turns that off:

| pages of 64 tokens | reads, tokens/s | writes, tokens/s | read from disk |
|---|---|---|---|
| default | 905 | 187 | 0.07 MB |
| `--uncached` | 789 | 133 | 448 MB |

The answers were the same. Chats keep the cache.

An index with one entry a page was tried in place of merged entries, on 512
pages of 16 tokens with six documents, all with `--uncached`: 8 of 24 needles
with 64 entries, 8 with 256, 6 with 512, at about 200, 142 and 128 tokens per
second. So the limit of 1024 entries stays. Not tried: pages of 64 tokens past
65,536 tokens, where that limit starts to merge.

## What was not measured

- `hybrid`. Its pages are those of `horizon`, but its factual memory was never
  measured with a model. The runs also held an earlier `hybrid` and one mode
  that is not in this repository. Their rows were removed from the records and from the `--modes` of their commands.
- Energy, in the lab itself. Phone speeds, memory, energy and heat are in the
  [report](phase72/README.md#12-storage-and-heat), not in these tables.
- LongBench, multilingual and negative questions past 512 tokens.
- A second model family past 512 tokens in these tables. Recall of
  Qwen3.5-0.8B to 32,768 tokens and a short RULER run with it and Granite are in the
  [report](phase72/README.md#11-recall).
- `paged` and `quantized` past 8192 tokens: refused, as they attend to all
  tokens.

The recall runs were built from commit `42739cde`, the speed, fidelity, long and
stability runs from `435de925`; the oracle runs are older and use only the full
cache. Commit and settings are in every JSON file.

## Results

<!-- tables: begin (tools/context/tables.py) -->

### Full KV cache at 512 tokens (what the model can do at all)

| workload | qwen35-cloze | smollm2-chat | smollm2-cloze | tinyllama-cloze |
|---|---|---|---|---|
| needle | 3/3 | 0/3 | 3/3 | 3/3 |
| needles | 12/12 | 0/12 | 12/12 | 12/12 |
| key-value | 12/12 | 0/12 | 8/12 | 11/12 |
| passkey | 4/12 | 0/12 | 1/12 | 0/12 |
| distractors | 3/3 | 0/3 | 3/3 | 3/3 |
| contradiction | 2/3 | 0/3 | 3/3 | 1/3 |
| correction | 3/3 | 0/3 | 3/3 | 3/3 |
| order | 3/3 | 2/3 | 3/3 | 2/3 |
| two-hop | 3/3 | 0/3 | 3/3 | 3/3 |
| code | 12/12 | 0/12 | 12/12 | 12/12 |
| conversation | 6/6 | 3/6 | 6/6 | 6/6 |
| english | 12/12 | 6/12 | 7/12 | 12/12 |
| chinese | 12/12 | 0/12 | 6/12 | 11/12 |
| malay | 11/12 | 0/12 | 10/12 | 12/12 |
| negative | 0/3 | 3/3 | 3/3 | 2/3 |

### Memory and difference to full KV (one needle, three seeds)

| length | mode | resident MiB | peak heap MiB | page hits | NLL | max logit diff | mean logit diff | recall |
|---|---|---|---|---|---|---|---|---|
| 512 | full | 11.2 | 19.3 | - | 1.068 | - | - | 3/3 |
| 512 | sliding | 26.0 | 34.0 | - | 1.068 | 0.87 | 0.142 | 3/3 |
| 512 | quantized | 6.0 | 14.1 | - | 1.080 | 1.05 | 0.167 | 3/3 |
| 512 | paged | 34.3 | 42.3 | - | 1.068 | 0.87 | 0.142 | 3/3 |
| 512 | horizon | 34.3 | 42.3 | - | 1.068 | 0.87 | 0.142 | 3/3 |
| 512 | auto | 11.2 | 19.3 | - | 1.068 | 0.00 | 0.000 | 3/3 |
| 2048 | full | 45.0 | 53.5 | - | 0.786 | - | - | 3/3 |
| 2048 | sliding | 26.0 | 34.0 | - | 0.887 | 6.81 | 0.907 | 1/3 |
| 2048 | quantized | 23.9 | 32.4 | - | 0.781 | 1.00 | 0.143 | 3/3 |
| 2048 | paged | 44.8 | 52.7 | 0.15 | 0.784 | 1.01 | 0.154 | 3/3 |
| 2048 | horizon | 44.8 | 52.7 | 0.85 | 0.859 | 4.76 | 0.348 | 3/3 |
| 2048 | auto | 45.0 | 53.5 | - | 0.786 | 0.00 | 0.000 | 3/3 |
| 4096 | full | 90.0 | 99.0 | - | 0.734 | - | - | 3/3 |
| 4096 | sliding | 26.0 | 34.0 | - | 0.919 | 10.90 | 1.544 | 0/3 |
| 4096 | quantized | 47.8 | 56.8 | - | 0.743 | 1.13 | 0.176 | 3/3 |
| 4096 | paged | 68.7 | 76.7 | 0.02 | 0.745 | 1.02 | 0.162 | 3/3 |
| 4096 | horizon | 68.7 | 76.7 | 0.72 | 0.799 | 6.60 | 0.911 | 2/3 |
| 4096 | auto | 90.0 | 99.0 | - | 0.734 | 0.00 | 0.000 | 3/3 |
| 8192 | full | 180.0 | 190.0 | - | 0.736 | - | - | 3/3 |
| 8192 | sliding | 26.0 | 34.0 | - | 0.823 | 12.72 | 1.713 | 0/3 |
| 8192 | quantized | 95.6 | 105.6 | - | 0.731 | 1.09 | 0.174 | 3/3 |
| 8192 | paged | 116.7 | 124.7 | 0.00 | 0.736 | 1.30 | 0.159 | 2/3 |
| 8192 | horizon | 116.7 | 124.7 | 0.69 | 0.775 | 8.83 | 1.208 | 2/3 |
| 8192 | auto | 180.0 | 190.0 | - | 0.736 | 0.00 | 0.000 | 3/3 |

### Speed (one needle, three seeds, run alone)

| length | mode | prefill tok/s | decode tok/s | TTFT ms | p50 ms | p95 ms | p99 ms | recall |
|---|---|---|---|---|---|---|---|---|
| 512 | full | 1944 | 334 | 222 | 2.94 | 3.44 | 3.46 | 3/3 |
| 512 | sliding | 1560 | 258 | 273 | 3.97 | 4.40 | 4.46 | 3/3 |
| 512 | quantized | 1182 | 216 | 362 | 4.37 | 5.66 | 5.87 | 3/3 |
| 512 | paged | 1581 | 278 | 269 | 3.65 | 4.11 | 4.18 | 3/3 |
| 512 | horizon | 1604 | 270 | 265 | 3.82 | 4.22 | 4.25 | 3/3 |
| 512 | auto | 1795 | 315 | 238 | 3.18 | 3.41 | 3.43 | 3/3 |
| 2048 | full | 997 | 241 | 1977 | 4.13 | 4.40 | 4.53 | 3/3 |
| 2048 | sliding | 1008 | 267 | 1947 | 3.75 | 3.90 | 3.93 | 1/3 |
| 2048 | quantized | 461 | 161 | 4268 | 6.17 | 6.52 | 6.65 | 3/3 |
| 2048 | paged | 811 | 31 | 2457 | 31.73 | 38.51 | 41.53 | 3/3 |
| 2048 | horizon | 855 | 178 | 2315 | 4.38 | 12.74 | 16.52 | 3/3 |
| 2048 | auto | 1018 | 240 | 1933 | 4.17 | 4.49 | 4.58 | 3/3 |
| 4096 | full | 659 | 168 | 6096 | 5.86 | 6.45 | 6.54 | 3/3 |
| 4096 | sliding | 953 | 278 | 4205 | 3.60 | 3.78 | 3.84 | 0/3 |
| 4096 | quantized | 264 | 102 | 15186 | 9.78 | 10.45 | 10.49 | 3/3 |
| 4096 | paged | 431 | 11 | 9395 | 86.15 | 97.46 | 106.20 | 3/3 |
| 4096 | horizon | 645 | 162 | 6250 | 4.08 | 19.09 | 22.40 | 2/3 |
| 4096 | auto | 656 | 167 | 6121 | 5.82 | 6.56 | 8.44 | 3/3 |
| 8192 | full | 375 | 98 | 21653 | 10.24 | 10.92 | 11.00 | 3/3 |
| 8192 | sliding | 903 | 279 | 8974 | 3.59 | 3.90 | 4.03 | 0/3 |
| 8192 | quantized | 136 | 54 | 59445 | 18.51 | 19.35 | 19.43 | 3/3 |
| 8192 | paged | 209 | 5 | 38970 | 202.30 | 214.87 | 235.87 | 2/3 |
| 8192 | horizon | 498 | 131 | 16349 | 4.06 | 30.09 | 32.83 | 2/3 |
| 8192 | auto | 372 | 98 | 21819 | 10.25 | 10.84 | 10.85 | 3/3 |

Load average before and after each file: 5.56 7.49 11.16 -> 5.82 6.89 10.38; 5.82 6.89 10.38 -> 5.95 6.13 8.66; 5.61 7.61 11.26 -> 5.56 7.49 11.16; 5.95 6.13 8.66 -> 5.95 5.75 6.23.

### Recall by workload, three seeds

| length | mode | code | conversation | correction | distractors | key-value | needles | two-hop | all |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | full | 10/12 | 3/6 | 2/3 | 2/3 | 3/12 | 11/12 | 0/3 | 31/51 |
| 2048 | sliding | 6/12 | 3/6 | 3/3 | 0/3 | 1/12 | 6/12 | 2/3 | 21/51 |
| 2048 | quantized | 11/12 | 3/6 | 2/3 | 2/3 | 2/12 | 11/12 | 1/3 | 32/51 |
| 2048 | paged | 10/12 | 3/6 | 2/3 | 2/3 | 2/12 | 11/12 | 1/3 | 31/51 |
| 2048 | horizon | 10/12 | 3/6 | 2/3 | 0/3 | 2/12 | 11/12 | 1/3 | 29/51 |
| 4096 | full | 10/12 | 3/6 | 3/3 | 2/3 | 1/12 | 12/12 | 0/3 | 31/51 |
| 4096 | sliding | 3/12 | 0/6 | 0/3 | 0/3 | 0/12 | 3/12 | 0/3 | 6/51 |
| 4096 | quantized | 10/12 | 3/6 | 3/3 | 2/3 | 1/12 | 12/12 | 1/3 | 32/51 |
| 4096 | paged | 10/12 | 3/6 | 3/3 | 2/3 | 1/12 | 12/12 | 1/3 | 32/51 |
| 4096 | horizon | 10/12 | 3/6 | 3/3 | 0/3 | 0/12 | 10/12 | 2/3 | 28/51 |
| 8192 | full | 3/4 | 1/2 | 1/1 | 0/1 | 0/4 | 3/4 | 0/1 | 8/17 |
| 8192 | sliding | 0/4 | 0/2 | 0/1 | 0/1 | 0/4 | 1/4 | 0/1 | 1/17 |
| 8192 | quantized | 3/4 | 1/2 | 1/1 | 0/1 | 0/4 | 3/4 | 0/1 | 8/17 |
| 8192 | paged | 3/4 | 1/2 | 1/1 | 0/1 | 0/4 | 3/4 | 0/1 | 8/17 |
| 8192 | horizon | 3/4 | 0/2 | 0/1 | 0/1 | 0/4 | 3/4 | 0/1 | 6/17 |

### Recall by how far back the evidence was (tokens)

| mode | le-512 | le-2048 | le-8192 |
|---|---|---|---|
| full | 12/14 | 39/64 | 19/41 |
| sliding | 12/14 | 16/64 | 0/41 |
| quantized | 12/14 | 40/64 | 20/41 |
| paged | 12/14 | 39/64 | 20/41 |
| horizon | 12/14 | 37/64 | 14/41 |

### Past the trained context of 8192 tokens (four needles)

| length | mode | cold pages | seeds | recall | resident MiB | storage MiB | dropped tokens |
|---|---|---|---|---|---|---|---|
| 16384 | sliding | - | 3 | 0/12 | 26.0 | 0.0 | 15264 |
| 16384 | horizon | ram | 3 | 0/12 | 212.6 | 0.0 | 0 |
| 32768 | sliding | - | 3 | 0/12 | 26.0 | 0.0 | 31648 |
| 32768 | horizon | file | 3 | 0/12 | 42.8 | 370.1 | 0 |
| 32768 | horizon | ram | 3 | 0/12 | 255.3 | 0.0 | 12736 |
| 65536 | sliding | - | 1 | 0/4 | 26.0 | 0.0 | 64414 |
| 65536 | horizon | ram | 1 | 0/4 | 255.3 | 0.0 | 45504 |
| 131072 | sliding | - | 1 | 0/4 | 26.0 | 0.0 | 129951 |
| 131072 | horizon | ram | 1 | 0/4 | 255.3 | 0.0 | 111040 |

Did not run:

- paged at 16384: refused: axis=attention reason: dense attention cannot pass the trained context; remedy: request fewer tokens or use sparse or sliding attention

### Memory stability over random tokens (stories260K; not comprehension)

| tokens | mode | resident bytes at quarters | dropped tokens | logits finite |
|---|---|---|---|---|
| 262144 | sliding | 461440, 461440, 461440, 461440 | 261647 | true |
| 262144 | horizon | 27088936, 53671976, 80255016, 106838056 | 0 | true |
| 1048576 | sliding | 461440, 461440, 461440, 461440 | 1048079 | true |
| 1048576 | horizon | 106838056, 213170216, 267634296, 267634296 | 390144 | true |

<!-- tables: end -->
