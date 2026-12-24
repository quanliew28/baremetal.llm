# LFM3-Omni-2B Q4_0 without Android (2026-12-24)

VERIFIED ON DEVICE: POCO F3, RAM boot, CPU only, `bmllm.cpufreq=10 bmllm.governor=on bmllm.memclk=2092`. Build `98ea212a`, a trial merge that is not in this repository's history (faster-cpu with review 2 and the pooled Llama steps).

| Log | What | Result |
|---|---|---|
| `l-infer` | short prompt, 64 tokens | INFER PASS; writing **18.8 tok/s** (one run); prompt ids and the reference's 40 tokens equal |
| `l-new` | 512-token prompt, defaults (chunk 48, 16-token loop) | BENCH PASS; same tokens as `l-old` |
| `l-old` | the same with `bmllm.gemm4x4=off bmllm.batch=16` | BENCH PASS |

Do not compare the speeds of `l-new` and `l-old`: the heat brake engaged during the runs (reading 45 to 50 tok/s, writing 10 to 17 tok/s in both). They show that the loop gives the same reply here and does not overflow a stack.
