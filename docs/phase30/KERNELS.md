# f16 K/V attention kernels

## Which kernels exist and which bits they share

| Kernel | Calls | Rounding | Selected by |
|---|---|---|---|
| Shared: a block of K/V widened once per batch, two K rows a step | prompt batch, one token | plain order | `BMLLM_ATTN=shared`, `bmllm.attn=shared` |
| Older | prompt batch, one token | plain order, same bits as shared | `BMLLM_ATTN=old`, `bmllm.attn=old` |
| Register, prompt: K packed by column, FMLA by element | prompt batch | by-element order | nothing (the default), or `gemm` |
| Register, one token: K a row along the vector, 8 rows at once | one token | by-element order, same bits as the register batch | the same |

- `BMLLM_ATTN` is the hosted program's environment variable; `bmllm.attn=` is the bare-metal boot option.
- Within one rounding, a prompt's scores do not depend on where it is cut, the batch size, the worker
  count, or cancel and resume. The two roundings do not give each other's bits.
- The register kernels take heads that are a multiple of 4 and at most 128. Other heads run the shared kernel
  in both calls.
- F32 and Q8_0 K/V have their own kernels; `attn` does not change them.

## Boot options (bare metal)

- `bmllm.kv=f32|f16|q8_0` (default f16): the K/V storage of every session the kernel makes, and the memory
  estimate. An unknown value prints one line and gives f16. `q8_0` needs a head size that is a multiple of
  32; another model prints one line and gets f32.
- `bmllm.attn=old|shared|gemm`: as above. An unknown value prints one line and keeps the default.

## Measured on the Mac (Apple M5), not the phone

One-token step, head 64, one thread, fastest of 15 rounds:

| Rows | Shared (ns) | Register (ns) | Register / shared |
|---:|---:|---:|---:|
| 64 | 858 | 685 | 0.80 |
| 512 | 6176 | 5448 | 0.88 |
| 2048 | 26929 | 24002 | 0.89 |

`cargo test --release -p backend-aarch64 --test phase28_attention_f16 -- --ignored --nocapture`

On the phone: [ATTENTION.md](ATTENTION.md).

QEMU (`-cpu cortex-a76`, SmolLM2 135M Instruct Q4_0, 64 greedy tokens from "Once upon a time", context 512):
bare-metal tokens equal the hosted program's for f32, f16, q8_0 and f16 with the register kernel.
K/V cache: f32 23,592,960 bytes, f16 11,796,480, q8_0 6,266,880.
