# Model matrix (brief 34.1)

Audit of 2026-12-25 at `integration/phase29-31`. Code and recorded results only: nothing was built or run for this page.

## What the loader accepts

`ModelArch::detect` (`crates/model-format/src/lib.rs:1049`) accepts `llama`, `qwen35`, `granitemoe` and `lfm3`; anything
else is `UnsupportedArchitecture`. `Model::load` (`crates/inference-core/src/lib.rs:451`) dispatches to one loader each.
`clip` (the LFM3 `mmproj` file) is read only by the vision, audio and speech loaders.

Tensor types read from files: F32, F16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, TQ1_0
(`crates/compute/src/lib.rs:147`).

| | llama | qwen35 | lfm3 | granitemoe |
|---|---|---|---|---|
| Config read and checked | `model-format/src/lib.rs:920` | `:1163` | `model-format/src/lfm3.rs` | `lib.rs:1572` |
| Loader (`inference-core`) | `lib.rs:735` | `lib.rs:954` | `lib.rs:981`, `lfm3.rs:122` | `lib.rs:814`, `moe.rs` |
| Tensor types | all above | all above, plus `prism.hadamard` rotation | F32/F16 convolution kernels (`lfm3.rs:281`); others quantised | no K or TQ1_0 activations (`lib.rs:814`); experts F32/F16/Q4_0/Q8_0 (`moe.rs:340`) |
| Attention | grouped heads, RoPE | gated attention, some layers | full and sliding window | grouped heads, RoPE |
| Other layers | none | Gated DeltaNet (recurrent + conv) | gated convolution | sparse experts |
| K/V types in engine | F32, F16, Q8_0 (`lib.rs` `KvType`) | same | same | same |
| Kernel chat context | 512 | 512 | 2048 | 512 |
| Recurrent checkpoint | not needed | yes (`checkpoint.rs`) | convolution bank only | not needed |
| Paged weights | library only | library only | no | library only |
| GPU / exec plan | yes (projections) | yes | measured, not adopted | no exec plan |
| Speculation | none merged | MTP, off by default (`mtp.rs`) | none | none |
| Vision / audio / speech | no | no | yes (`vision.rs`, `audio.rs`, `speech.rs`) | no |

Notes:

- Kernel context: `longest_context` (`kernel/src/tui_mode.rs:839`). K/V type in every kernel mode is fixed at F32
  (for example `kernel/src/tui_mode.rs:1088`); F16 and Q8_0 are reachable only from hosted `--kv` and library users.
- "Paged" `Model::load_paged` (`lib.rs:1279`) has no caller outside tests.
- "GPU" is the set of projection matrices (`lib.rs:615`); formats taken depend on the flag
  (`docs/phase26/GPU-OFFLOAD.md`). LFM3 on GPU: under 1 % reply gain, so it stays on CPU (`docs/lfm3/REPORT.md`).
- Chat templates are recognised by substring, not executed: ChatML, LFM3, Zephyr, raw
  (`crates/inference-core/src/chat.rs:33`).
- Tokenizers: `llama` (SPM) and `gpt2` (BPE) with `pre` `smollm`/`refact`, `qwen35`, `lfm2`, default
  (`crates/tokenizer/src/lib.rs:586`).
- Prefix reuse: a chat keeps its K/V between turns (`crates/tui/src/engine.rs`). No shared prefix cache across chats,
  no K/V persistence (`crates/persist/src/model.rs:286`), no system-prompt feature.

## Model files read

Headers read with `gguf` 0.19.0 on 2026-12-25.

| File | Arch | Layers / dim | Heads / KV | File context | Tensor types |
|---|---|---|---|---|---|
| stories260K Q4_0 | llama | 5 / 64 | 8/4 | 128 | Q4_0, F32, F16, one Q8_0 |
| stories15M Q4_0 | llama | 6 / 288 | 6 | 128 | 57 tensors |
| SmolLM2 135M Instruct Q4_0 | llama | 30 / 576 | 9/3 | 8192 | Q4_0, F32 |
| TinyLlama 1.1B Q4_0 | llama | 22 / 2048 | 32/4 | 2048 | Q4_0, F32 |
| Qwen3.5 0.8B Q4_K_M, Q4_0 | qwen35 | 24 trunk + 1 MTP / 1024 | 8/2 | 262144 | Q4_K, Q6_K, F32; Q4_0, F32 |
| LFM3-Omni 2B Q4_0 | lfm3 | 24 / 2048 (6 full, 5 sliding, 13 conv) | 16/4 | 128000 | Q4_0, F32, one Q6_K |
| LFM3 mmproj Q4_0 | clip | vision 14, audio 17, speech 3 blocks | | | Q4_0, F32, F16 |
| Loyal 27B (TQ1_0) | qwen35 | 64 trunk + 1 MTP / 5120 | 24/4 | 262144 | TQ1_0, F32, F16, one Q2_K, one Q3_K |

## Run on the phone without Android

| Model | Evidence (dated) |
|---|---|
| stories15M Q4_0 | `benchmarks/results/alioth-baremetal/phase19-hardware/2026-12-17` (30 min soak) |
| SmolLM2 135M Q4_0, Q8_0 | 2026-12-16 records; `docs/phase28/ARM64-KERNELS.md` |
| Qwen3.5 0.8B Q4_0 | 2026-12-17 phase19 (64/64 tokens equal to llama.cpp) |
| Qwen3.5 0.8B Q4_K_M | 2026-12-19 phase21; 2026-12-24 `phase28/2026-12-24-kx4` |
| Loyal 27B TQ1_0 | 2026-12-22 to 2026-12-25 (`docs/phase27/SESSION-15.md`, `phase28/2026-12-25-loyal`) |
| LFM3-Omni 2B + mmproj | 2026-12-24 (`docs/lfm3/REPORT.md`) |
| TinyLlama 1.1B | no bare-metal record found; Android including GPU 2026-12-23 |
| granitemoe (any) | never on the phone |
| F32 / F16 files | host only |

`docs/COMPATIBILITY.md` is behind the code: it calls Q2_K/Q3_K unsupported and has no LFM3 row.

## Mixture of experts

`granitemoe` is the only MoE architecture the loader accepts. Qwen MoE (`qwen2moe`, `qwen3moe`, `qwen35moe`) is not
wired (`docs/phase20/moe.md`).

**No MoE weight file is on this Mac.** Only the reference vector
`tests/vectors/granite-3.1-1b-a400m-q8_0.json` and `tools/models/granite-ref.sh`, which expects
`models/granite-3.1-1b-a400m-instruct-Q8_0.gguf`. Validation here is synthetic fixtures only until that file is
downloaded.
