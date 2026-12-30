# Context memory

A full KV cache grows with the conversation. Context memory gives a session a fixed budget instead and decides what the model can still read. It is off unless you choose it: the default session, its code path and its numbers are those from before Phase 61.

| Read next | |
|---|---|
| [HorizonKV-inspired paging](HORIZON-KV.md) | Pages, index, selection, prefetch |
| [Hybrid memory](HYBRID-MEMORY.md) | Pages and text records together |
| [Benchmarks](CONTEXT-BENCHMARKS.md) | Measurements and how to repeat them |
| [Saving sessions](SESSION-PERSISTENCE.md) | Format, recovery, privacy |
| [Factual memory](phase67/README.md) | Text records beside the KV tiers |

## Three numbers that are not the same

- **Native context**: the longest position the model was trained for.
- **Logical history**: tokens the session has read or written.
- **Attention slots**: rows one query reads in one step.

A session may have a logical history of a million tokens on a model with a native context of 8192 and read 1300 rows a step. That is neither a million-token context nor evidence that the model understands a million tokens. Reports and screens show the three separately.

## How it works

```
         one softmax over all rows read in this step
        ┌──────────────┬───────────────┬─────────────┐
query ──┤ sinks        │ chosen pages  │ exact window│
        │ first tokens │ int8/int4/... │ newest      │
        └──────────────┴──────▲────────┴──────┬──────┘
                              │  full page    │
                              └───────────────┘
```

Every tier is a list of rows (`attend::Segment`) that one online softmax reads tile by tile. It keeps the largest logit and the running sum and rescales both when a larger logit arrives, so the result does not depend on how rows were cut into tiles, pages or rounds. No tier is normalised on its own.

RoPE scores depend only on the distance between query and key. A tier that needs other positions turns the *query* for its rows. Keys are never turned a second time, which also means quantized keys need no decoding to be moved. Above position 32,768 angles are computed in double precision; the single-precision table used below loses about 0.06 rad at a million.

The managed context replaces the cache inside `KvStorage`, so Llama, Granite MoE, Qwen3.5 and LFM3 reach it at their own store and attention steps. Recurrent state (gated DeltaNet, convolutions) is kept whole and is never paged. Layers with a sliding window of their own read only that window.

A prompt is processed in chunks of at most 128 tokens. A query reads rows up to its own position. Pages hold only tokens older than the chunk. No query can see a later token.

## Modes

| Mode | Window | Behind the window | Status |
|---|---|---|---|
| `full` | everything | nothing | default, reference |
| `quantized` | everything, int8 or int4 | nothing | int4 experimental |
| `sliding` | newest tokens and sinks | forgotten | |
| `paged` | newest tokens and sinks | all pages read | exact up to page precision, slow |
| `horizon` | newest tokens and sinks | chosen pages; all of them for the end of a prompt | approximate; [recall depends on the model](phase72/README.md#11-recall) |
| `hybrid` | newest tokens and sinks | chosen pages, and facts kept as text (Android app only; elsewhere the same as `horizon`) | experimental |
| `auto` | picks one of the non-experimental modes and says why | | |

A preset fills in seven independent choices: key and value precision, attention, storage, factual memory, persistence and retrieval. `custom` leaves them to you. `caps::validate` checks a combination before anything is allocated and names the axis, the reason and a remedy. Nothing is replaced silently.

## Budgets

`--context-profile constrained|balanced|extended` allows 64, 128 or 256 MiB for everything resident that belongs to the history: window, frames, pages kept in RAM, index, prefetch ring, buffers and factual memory. Weights and the inference scratch of the session are listed separately. A configuration whose least state is over the budget is refused.

`estimate` uses the same size functions as the constructors. `fit` says how many page frames, index entries and RAM pages it chose.

Pages in RAM are memory, and are counted and reported as memory. Storage bytes appear only for a file or native store.

## Example

```sh
cargo run --release -p platform-hosted -- generate \
  --model models/smollm2-135m-instruct-q4_0.gguf --text "$(cat long.txt)" -n 64 \
  --context-mode horizon --context-profile constrained --context-length 65536
```

## Unsupported

- Weights read from storage (paged weights) work with the full cache only.
- An accelerator cannot be attached to a managed session.
- Speculative decoding and distributed shards use the full cache.
- Going back in a conversation works while the tokens are still in the window. Otherwise the history has to run again. Models with recurrent state cannot go back without a checkpoint.
- Physical storage on bare metal stays disabled until it is verified on the device.

## Correctness evidence

`crates/inference-core/tests/managed.rs` compares logits with the full cache on real models (host, NEON):

| Case, SmolLM2-135M f16 | Largest logit difference |
|---|---|
| Dense window, F32 rows, 300 tokens | 0.00002 |
| Dense window, F16 rows, against the F32 cache | 0.0097 (old F16 cache: 0.0097) |
| Dense window, int8 rows, against the F32 cache | 0.26 (old int8 cache: 0.25) |
| All pages read, F32 pages, 900 tokens, 2 or 64 pages at once | 0.00003 |

On models with quantized weights any rounding is amplified by the 8-bit activations: with the same full cache the scalar and the NEON backend already differ by 0.46 on SmolLM2 q4_0. Managed sessions differ there by 0.25 to 1.2 depending on the model.
