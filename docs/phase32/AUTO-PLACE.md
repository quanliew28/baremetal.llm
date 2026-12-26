# CPU or GPU, chosen from the model file

VERIFIED ON HOST and, in one boot each for two models, ON BARE-METAL DEVICE, 2026-12-25.

With `bmllm.gpu=infer` the touch interface used to give the model of `bmllm.model=` to the GPU whatever it was. Now it
first asks `gpu_offload::place`, which looks at the header the catalogue has read already: the GPU is not started and no
weight is read for a model that stays on the CPU. The console then says `GPU_PLACE cpu type=... why=...`.

| Model | Main weight type | Width | Runs on |
| --- | --- | ---: | --- |
| Loyal 27B (whole file) | `TQ1_0` | 5120 | CPU and GPU |
| TinyLlama 1.1B, Qwen3.5 0.8B, SmolLM2 135M, Stories 15M | `Q4_0`, `Q8_0`, `Q6_K` | 288 to 2048 | CPU |

- The rule: split a model whose main type is ternary and whose smallest layer matrices (width squared) have at least
  4 M weights. Below that the fixed cost of a GPU call is more than the CPU needs (CALCULATED, `choice.rs`).
- Why no other type: `Q4_0` and `Q8_0` were slower on the GPU at every size measured on the phone. `Q4_K` and `Q6_K` have no
  GPU kernel.
- The answer depends on the file alone, so it is the same in every boot. It does not look at the prompt length, heat or
  a power profile: no measurement shows that they would change it.
- `bmllm.gpu_auto=off` or `bmllm.gpu_all=1` keeps the GPU. The modes `gpuinfer` and `gpuchat` never ask, so benchmarks run
  where they were told to.

Test: `cargo test -p platform-hosted --test gpu_place` (needs the model files; without them it says SKIP).

On the phone (`8059d9ad`, touch interface, `bmllm.gpu=infer`, one boot each, 2026-12-25,
[evidence](evidence/place-2026-12-25.txt)): LFM3-Omni 2B `Q4_0` reported `GPU_PLACE cpu` and wrote on the CPU at 11.1 tok/s; Loyal
27B was split as before and wrote 2.4 tok/s over 8 tokens, 61.6 C.
