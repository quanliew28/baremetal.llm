# Qwen3.5 0.8B Q4_0 and SmolLM2 135M Q8_0 at held low clocks (2026-12-24)

VERIFIED ON DEVICE: POCO F3, Android, 614/1056/1190 MHz, four fast cores, f16 K/V on both sides, two rounds, 32 tokens written. llama.cpp 5f5aa6d.

| Folder | Compares |
|---|---|
| `k9-q40`, `k9-smol` | the 16-token assembly loop off and on (`asm`), 32 and 512 tokens |
| `k12-q40`, `k12-smol` | everything merged (`all`: loop, pooled Llama steps, f16 attention); `loop`: the loop alone; `parts4`, `parts8`: each core's slice cut in 4 or 8 row parts, **rejected** |

The measured builds are trial merges (`b7e41fe5`, `62dd89f4`) that are not in this repository's history. `62dd89f4` holds c4198421's CPU code plus the rejected parts option (off in `all`) and the loop storing straight to the output.
