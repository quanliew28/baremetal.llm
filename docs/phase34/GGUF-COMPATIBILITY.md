# GGUF compatibility and input checks (brief 34.2)

Audit of 2026-12-25, updated the same day after the model checks were added. HOST TESTED; nothing was run on the phone.

## Present

| Item | Where |
|---|---|
| Versions 2 and 3, little-endian | `model-format/src/lib.rs:533` |
| Caps: 65536 tensors, 65536 keys, 1 MiB strings, 2^22 array elements, 4 dimensions | `model-format/src/lib.rs:22` |
| Duplicate keys and tensor names refused; nested arrays refused | `:533`, `:367` |
| `general.alignment` a power of two; tensor offsets aligned, inside the file, not overlapping | `:533` |
| Tensor byte size with checked arithmetic and block divisibility | `:464` |
| Split files: order, count, duplicates, version, alignment | `:722`, `:772` |
| Header-only inspection through a small window (64 MiB header cap) | `model-store/src/inspect.rs:39` |
| Memory estimate and budget check before allocation | `model-store/src/estimate.rs:217`, `load.rs:94` |
| Every supported architecture's tensor shapes checked at load | loaders in the matrix |
| `bmllm models list\|inspect\|verify` | `platform/hosted/src/models.rs:14` |

| `inspect` gives the loader's answer and reason for all four architectures | `model-store/src/inspect.rs`, `model-format/src/shapes.rs`; `model-store/tests/inspect_vs_load.rs` |
| Upper bounds on model sizes, refused with key, value and limit (`GgufError::OutOfRange`) | `model-format/src/lib.rs` (`MAX_CONTEXT_LEN` and the next three), `lfm3.rs` |
| Llama metadata the engine does not compute is refused | `llama_refuse_uncomputed` in `model-format/src/lib.rs` |
| Begin, end and unknown token ids outside the vocabulary are refused (`TokenizerError::BadTokenId`) | `tokenizer/src/lib.rs` |
| Seeded damage to a synthetic model of each architecture: no panic, under 32 MiB | `model-store/tests/mutation.rs` |

## Bounds

| Key | Limit | Real files here, largest |
|---|---|---|
| llama / granitemoe `context_length` | 16,777,216 | 8,192 |
| `embedding_length` | 65,536 | 2,048 |
| `feed_forward_length`, `expert_shared_feed_forward_length` | 262,144 | 5,632 |
| `attention.head_count`, `head_count_kv` | 1,024 | 32 |
| lfm3 `attention.sliding_window` | 16,777,216 | 256 |
| lfm3 `attention.key_length` | 512 (the engine's scratch width) | 128 |

## Still missing or partial

| Item | State |
|---|---|
| RoPE scaling, sliding window, other head widths for llama | refused, not computed |
| RoPE scaling and sliding window for granitemoe | refused, not computed; a different head width fails the shape check |
| Jinja chat templates | not executed; substring match, else raw |
| Tokenizers beyond SPM and BPE, other `pre` names | refused |
| Other architectures, Qwen MoE | refused |
| Big-endian GGUF, other tensor types (Q4_1, Q5_x, IQ, BF16, ...) | refused |
| `inspect` and tensor values | `inspect` reads no tensor data: a bad `rope_freqs.weight` value in an lfm3 file is refused only at load |
| Split files | `inspect` of one shard is not the loader's answer for the whole model |
| `inspect` for `qwen35` | agrees on the cases tested; a refusal inside `Qwen35Weights::load` that the config check does not make would not show |

## File numbers: what is left

No out-of-bounds access or integer overflow was found on the 64-bit targets, by reading and by the seeded mutation test
(which is not a fuzzer and covers small files only).

| Value | State | Refusal test |
|---|---|---|
| llama, granitemoe sizes | bounded | `inspect_vs_load.rs` |
| lfm3 `sliding_window` | bounded | `inspect_vs_load.rs` |
| Array lengths | global cap of 2^22; a file refused later may have cost a few MiB | `model-format/tests/malformed_gguf.rs` |
| Special token ids past the end, negative, too wide | refused | `tokenizer`, `special_token_ids_outside_the_vocabulary_are_refused` |
| `TensorInfo::as_matrix` casts `u64` dimensions to `usize` | unchanged; 64-bit targets only | none: not reachable |
| `TensorInfo::n_elements` returns 0 on overflow | unchanged; the parser refuses such a tensor first | none |
| `Gguf::parse_held` trusts the caller's `data_of` | unchanged; a caller contract, not a file value | none |

`padding_token_id` and `seperator_token_id` are not read; the stories files hold 4,294,967,295 there.
