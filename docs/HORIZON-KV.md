# HorizonKV-inspired paging

Source: [HKV](https://github.com/ashhart/HKV), revision `894388b9b0457af3d41d96405b783f4bf27ab1b8` (v0.7.0), MIT, © 2026 Ash Hart. The algorithms were reimplemented in Rust from reading the code; no source file was copied. Upstream runs on MLX and Apple hardware. None of its published results apply here.

## Hierarchy

| Level | Here |
|---|---|
| L1 | Ring with the exact window; the first tokens (sinks) kept for good |
| L2 | `FramePool`: resident pages in the chosen precision, pinned while they are read, least recently used replaced first. A frame is allocated when first needed. Pages that are in RAM anyway are checked once and read in place, without a copy |
| L3 | `PageIndex` (not for `keys`): per page, layer and KV head the smallest and largest key values and one real key, in `i8` with an `f16` step |
| L4 | `PageStore`: RAM, or one file per page number through `storage_api::FileStore` |

A page holds 16, 32, 64, 128 or 256 tokens of one layer. The window's start moves a page at a time, so a page is written once, complete, and its rows come straight from the ring. The stored bytes are what attention reads: rows are decoded on the fly by the `kv_scores` and `kv_accumulate` kernels, never the whole page into floats.

The 72-byte header carries format version, session, model, sequence and RoPE digests, layer, page, first token, valid rows, codecs, head layout and a CRC-32 over header and payload. A page that does not match is not read.

## Selection

A page's score is its estimated share of attention: a softmax over the pages for each query and head, added up. (The first version took the maximum over queries. Every query's best page then scored the same, and up to 36 pages tied for 8 places.)

| `--retrieval` | A page is judged by | |
|---|---|---|
| `keys` | its own quantized keys, all rows | default with pages in memory |
| `block` | an upper bound from its smallest and largest key values | default with pages in files |
| `top-k` | half by that bound, half by the middle of the box, HorizonKV's two channels | |
| `similarity`, `representative` | the middle, or one real key | |
| `adaptive` | as `top-k`, leaving out pages with less than 1/256 of the attention; untuned | |
| `recency`, `all` | age; nothing | |

`keys` reads the key half of every page, but only when a choice is made: for one token in eight while generating, for four queries in a chunk of 128 while reading a prompt. It needs no index. It cannot be used with pages in files, where each choice would read half the history from storage; that combination is refused.

For the others, `sum(max(q_i lo_i, q_i hi_i))` bounds every `q·k` in the page's box `[lo, hi]`. The box is rounded outwards and a rounding margin is added, so the bound also holds in single precision (tested on random and extreme rows). The bound is valid but loose: 64 consecutive keys turned by RoPE fill most of the range in the fast dimensions.

With `keys`, blocks that end within 128 tokens of the end of a prompt (`PROMPT_END`) make no choice: they read every page. A choice shared by a block missed the asked fact among similar ones ([measurements](phase72/README.md#11-recall)). The reply reads chosen pages again. An engine that hands over a prompt in parts says how much follows with `Session::set_prompt_rest`.

Needles found by SmolLM2-135M q8_0 on the host (four per document, own test, small samples):

| | Full cache | `keys` | `block` | `top-k`, first version |
|---|---|---|---|---|
| 4096 tokens, window 1024, 8 of about 48 pages, 16 questions | 13 | 12 | 8 | 7 |
| 1024 tokens, window 192, 4 of about 13 pages, 44 questions | 34 | 27 | 28 | 12 |

Queries of up to four tokens spread over a chunk choose the pages. A choice stays for `--refresh-interval` tokens. Layers take turns, so a refresh does not fall on one token.

## Read-ahead

`--prefetch N` keeps a ring of N page buffers. After a new choice its missing pages are requested, one is read per layer step, and the old choice stays in use until they are there or half a refresh interval has passed. This works on the calling thread without an operating system. It is cooperative, not asynchronous: a slow read still delays that step. With 0, pages are read when needed and the result is the plainest to reason about.

## When something fails

- Store full: the oldest page is dropped. Dropped tokens are counted.
- Write budget used up, or a write error: the page is missing from then on and counted. The session continues.
- Unreadable or damaged page: skipped and counted, except in `paged` mode, where every page is promised: there it is an error.

## Differences from upstream

- One index per session with a fixed number of entries. When it is full the oldest neighbouring entries become one. Upstream's index grows with the history.
- `keys`, the representative key and the `adaptive`, `similarity` and `representative` policies are ours, as is adding up shares over queries. Upstream chooses blocks for each query on its own.
- The neighbour expansion of chosen blocks and the moment residual for pruned blocks are not implemented.
- int8 rows have one scale per 32 values here, one per token upstream.
- Pages stay at their true distance from the query, also beyond the model's native context.
