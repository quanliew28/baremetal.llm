# Weight packing

## What exists: re-arranging at load

The model file stays standard GGUF. After loading, the CPU path re-arranges rows in memory, four at a time. It is
lossless, the same size and in place, so there is no second copy of the weights. Layouts and switches:
[ARM64-KERNELS.md](ARM64-KERNELS.md#kernels-and-layouts). Speed with and without:
[ARM64-KERNELS.md](ARM64-KERNELS.md#phone-results).

| Fact | Value | Source |
|---|---|---|
| time to re-arrange Q4_K/Q6_K, Qwen3.5 0.8B, one core | 1476 ms, 159 tensors, 534,331,392 bytes | measured on the phone without Android, CPU held 614/1056/1190 MHz, L3 1017 MHz, one boot (`d512.log` of the [kx4 record](../../benchmarks/results/alioth-baremetal/phase28/2026-12-24-kx4/README.md)) |

GPU loaders do not use it: the GPU reads the file's layout. The CPU's own rows beside the GPU are a separate copy
([phase27/Q4X4.md](../phase27/Q4X4.md)).

## Not built: offline packing (PROPOSED)

The brief (section 8) asks for an optional packed file with version, model checksum, tensor offsets, ISA requirements and
integrity checks. **None of it is built.** The gain so far comes from the layout, and load-time re-arranging gives that
layout without a second file format to validate. An offline file would only save load time (1.5 s above, one model,
one core). Load time on Android and for the larger models has not been measured, so this may need another look.

Also not done: a Q5_K interleaved layout, and packing for the Adreno or Hexagon.
