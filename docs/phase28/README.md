# Phase 28: CPU speed

Goal: be faster than llama.cpp (`5f5aa6d`) on a POCO F3 (Snapdragon 870), with the same output. Current numbers are in
[PERFORMANCE-RESULTS.md](PERFORMANCE-RESULTS.md).

| Page | Subject |
|---|---|
| [PERFORMANCE-RESULTS.md](PERFORMANCE-RESULTS.md) | results against the targets, and what is still behind |
| [PERFORMANCE-AUDIT.md](PERFORMANCE-AUDIT.md) | the measuring tools |
| [LLAMA-CPP-COMPARISON.md](LLAMA-CPP-COMPARISON.md) | how a fair comparison is run |
| [CORRECTNESS.md](CORRECTNESS.md) | same-output tests, near-ties, review |
| [ARM64-KERNELS.md](ARM64-KERNELS.md) | matrix kernels and layouts |
| [PREFILL-OPTIMIZATION.md](PREFILL-OPTIMIZATION.md) | reading the prompt |
| [WEIGHT-PACKING.md](WEIGHT-PACKING.md) | weight layouts and offline packing |
| [MEMORY-BANDWIDTH.md](MEMORY-BANDWIDTH.md) | memory speed and cache clock |
| [HETEROGENEOUS-SCHEDULING.md](HETEROGENEOUS-SCHEDULING.md) | cores, worker pool, planner |
| [SPECULATIVE-DECODING.md](SPECULATIVE-DECODING.md) | prompt lookup |
| [THERMAL-SUSTAINABILITY.md](THERMAL-SUSTAINABILITY.md) | heat and long runs |
| [GPU-PERFORMANCE.md](GPU-PERFORMANCE.md) | Adreno 650 (written separately) |
| `DSP-READINESS.md` (internal, not in the public copy) | Hexagon |

## The prompt and reply path (CPU)

The path for Qwen3.5. Llama-family models have no convolution or DeltaNet step, and still run norms, residual adds and
RoPE on the calling thread.

```mermaid
flowchart TD
    G[GGUF file] --> L["load; re-arrange Q4_K, Q6_K, Q4_0, Q8_0 rows in place, four at a time"]
    T[text] --> I[token ids]
    I --> C["cut into chunks of 16 to 64 tokens"]
    L --> M
    C --> M["matrix multiplies on the worker pool"]
    subgraph layer["each layer, one chunk at a time"]
        M --> A["attention: K/V cache, up to 8 tokens a task"]
        M --> S["convolution and DeltaNet state, tokens in order"]
        A --> N["norms, residual adds, gates"]
        S --> N
    end
    N --> Q{last chunk?}
    Q -- no --> C
    Q -- yes --> O[output layer] --> P[sample a token]
    P --> R["reply: one token through every layer, four-row GEMV"]
    R --> O
```
