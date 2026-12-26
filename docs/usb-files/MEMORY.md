# The memory report

In a boot with shared files or a USB disk the serial log has, once after the model is loaded and
again at each `status` command, lines of the form `BMLLM: MEMORY <name> bytes=<number|unknown>`.
Each number is read from whoever keeps it. The lines overlap (the model, files and disk are in the
heap), so they are not to be added up. Nothing here has run on a phone.

| Line | What it is | Kept by |
|---|---|---|
| `ram` | all the RAM the device tree names, before anything is taken out | DTB `/memory` |
| `reserved_firmware` | `memreserve` and every `reserved-memory` node, added up | the boot code, from the DTB |
| `reserved_framebuffer` | the screen's memory (also named by the DTB, so it may be inside the line above) | the board |
| `kernel_image` | code, data and static buffers, the USB network's frame rings among them | the linker's symbols |
| `usb_dma` | the pool outside the heap for the USB controller; with the disk it has the disk's transfer buffers | the USB driver's size; `unknown` without USB |
| `heap_total` | what the allocator manages | the heap |
| `model_weights` | the loaded model's weights | the engine; `unknown` if it does not say. Weights inside the kernel image or used in place from a file are not new heap |
| `kv_cache` | the chat's key and value cache | the engine |
| `scratch` | the engine's working buffers | the engine |
| `web_buffers` | heap taken when the web server started: its connections, packet and file-transfer buffers | measured around the start; `unknown` without `bmllm.net=usb` |
| `files_budget` | the most the files in memory may use; nothing is reserved | the volume |
| `files_used` | what they use now | the volume |
| `usb_disk` | the USB disk, taken at boot, whoever has it; 0 without one | `kernel/src/files.rs` |
| `heap_free` | what is left | the heap |
| `heap_largest_free_block` | the largest single allocation that can work now | the heap |

Not reported because nothing keeps a number for them: the GPU's pools, the stacks and page tables
apart from the image, and the models screen's load-time buffers.
