# Model memory budget

## How it is spent

There is one heap: all the RAM the boot map leaves after the kernel, the device
tree, the reserved regions and the framebuffer. From it come, in order:

1. the interface's buffers;
2. the files held in memory and the USB disk, if the boot asked for them;
3. a model from disk: its file bytes (an embedded model is already in the image);
4. its repacked weights, where the kernel repacks;
5. the session: KV cache, activations and scratch for the context length.

Before any tensor byte of a disk model is read, its header is inspected and the
estimate of steps 3 to 5 is compared with `free heap - reserve`
(`MemoryBudget::usable`). A model that does not fit is refused and the loaded
one stays. The estimate for a given model is shown on the models screen.

## Limits

This table is generated from the sources by
`cargo test -p persist --test model_memory`, which fails if they differ.

<!-- generated: begin -->
| Limit | Value | Source |
|---|---|---|
| Kept free for inference when a model is loaded from disk at boot | 64 MiB | `kernel/src/model_store.rs` |
| Kept free for inference when the interface selects a model | 64 MiB | `kernel/src/tui_mode.rs` |
| Longest context a disk model is estimated at | 2048 tokens | `kernel/src/model_store.rs` |
| Interface context and longest reply, CPU | 512 and 64 tokens | `kernel/src/tui_mode.rs` |
| Interface context and longest reply, GPU split | 2048 and 256 tokens | `kernel/src/tui_mode.rs` |
| Heap the files in memory leave free (half of it, if less) | 512 MiB | `kernel/src/files.rs` |
| USB disk in memory, unless `bmllm.msc.size` says | 64 MiB | `kernel/src/files.rs` |
| Largest file on a FAT32 volume | 4294967295 bytes (4 GiB - 1) | `crates/fs-fat32/src/long.rs` |
| Largest stored record | 1 MiB | `crates/persist/src/codec.rs` |
| Saved chats, at most | 50 of 256 KiB each, 4 MiB in all | `crates/persist/src/store.rs` |
| Model catalogue entries | 32 | `crates/persist/src/catalogue.rs` |
<!-- generated: end -->

## Not covered

- The heap size itself depends on the machine. It is printed at boot as
  `BMLLM: heap free=... total=...`.
- GPU arena sizes: see `docs/phase35/` and the GPU documents.
- Stack sizes and the image size are outside the heap.
