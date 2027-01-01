# Unsafe inventory

## Automated inventory and drift check

`tools/security/unsafe_inventory.py` (Python 3 standard library only) scans
tracked `*.rs` files, masks comments and string/char literals, and records
every unsafe site (kind, enclosing item, SAFETY coverage, `covered_by` for
secondary sites inside an unsafe block/fn, and test status) plus crate-level
`forbid`/`deny(unsafe_code)` lints. `asm`/`volatile`/`raw_ptr` sites covered by
an enclosing unsafe block or `unsafe fn` are not counted as missing SAFETY, and
FFI declarations are reported as `n/a`. Generate a report with per-crate and per-file tables with
`python3 tools/security/unsafe_inventory.py --markdown unsafe-inventory-generated.md` (add `--json out.json` for the
sorted site list).

`tools/security/unsafe-baseline.json` stores the committed non-test per-file,
per-kind counts and missing-SAFETY counts. `python3
tools/security/unsafe_inventory.py --check tools/security/unsafe-baseline.json`
exits 1 on any increased count, new unsafe file, or increased missing-SAFETY
count and notes decreases; the same command runs as the `unsafe inventory
drift` stage in `tools/verify-public.sh` and CI. After a reviewed intentional
change or a new SAFETY comment, rewrite the baseline with `python3
tools/security/unsafe_inventory.py --update-baseline` and commit it with the
change. Unit tests run with `python3 -m unittest discover -s tools/security/tests`.

Every `unsafe` block outside the crates explicitly allowed to contain `unsafe`
(`benchmark::alloc_counter`, `backends/aarch64`) must be listed here with its
owner, safety invariant and bounds. `platform-api` remains
`forbid(unsafe_code)`. `crates/tui` is `#![deny(unsafe_code)]` since Phase 20
with exactly one allowed item, `ModelSlot::with_owner` (P20-U14).

## Agent B — `fb-drivers` (`drivers/framebuffer/src/lib.rs`)

One row per `unsafe` block (H-S10); all blocks have an adjacent `// SAFETY:`
comment. The crate is `#![no_std]` and supports aarch64 little-endian (as
assumed by the big-endian MMIO helpers). Test-only blocks are listed
separately at the end of this section.

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| B1 | `mmio_write_selector` block | `write_volatile` of a big-endian `u16` to `addr` | Agent B | Caller passes `mmio_base + 8` of a live fw_cfg MMIO window; 2-byte aligned, single 16-bit selector register access. Called only from `find_fw_cfg_file` inside `Ramfb::new` under its caller contract. |
| B2 | `mmio_write_u32_be` block | `write_volatile` of a big-endian `u32` to `addr` | Agent B | Caller passes `mmio_base + 16` and `mmio_base + 20` (64-bit DMA register halves) of a live fw_cfg MMIO window; 4-byte aligned MMIO access. |
| B3 | `mmio_read_u8` block | `read_volatile` of one byte at `addr` | Agent B | Caller passes `mmio_base + 0` data register of a live fw_cfg MMIO window; each read advances the fw_cfg item offset by one byte. |
| B4 | `find_fw_cfg_file` selector-write block | `write_volatile` selector `FW_CFG_FILE_DIR` via `mmio_write_selector` | Agent B | Called only from `Ramfb::new` after its caller contract; touches `[mmio_base+8, mmio_base+10)` inside the live fw_cfg MMIO window. |
| B5 | `find_fw_cfg_file` count-read loop block | 4 x `mmio_read_u8` from the MMIO data register | Agent B | `mmio_base` is a live fw_cfg MMIO window; reads exactly 4 bytes at offset 0 into a stack `[u8; 4]`; no memory outside MMIO is accessed. |
| B6 | `find_fw_cfg_file` entry-read loop block | 64-byte entry read via `mmio_read_u8` per entry | Agent B | Entry loop is clamped to `RAMFB_MAX_FILE_ENTRIES = 1024`; stack `entry` buffer is 64 bytes; name comparison uses only `entry[8..64]` sliced at the first NUL; only MMIO data register reads. |
| B7 | `Ramfb::new` find-file call block | call `unsafe fn find_fw_cfg_file(mmio_base, b"etc/ramfb")` | Agent B | Caller of `Ramfb::new` guarantees `mmio_base` is a live fw_cfg MMIO window; `find_fw_cfg_file` only touches `[mmio_base, mmio_base + 24)`. |
| B8 | `Ramfb::new` DMA trigger block | two `mmio_write_u32_be` calls to `mmio_base+16` and `mmio_base+20` | Agent B | Caller guarantees `mmio_base` is a valid fw_cfg MMIO window; writes the 64-bit big-endian DMA descriptor address (MSB then LSB, LSB triggers) after cleaning the DMA scratch range `[dma_addr, dma_addr+48)` and issuing a SeqCst fence. |
| B9 | `Ramfb::new` control poll block | `read_volatile` of the descriptor control `u32` in a bounded loop | Agent B | `control_ptr` derives from the 8-byte-aligned caller `dma` buffer (validated ≥ 48 bytes), is 4-byte aligned, and reads only `dma[0..4]`; loop bounded by `DMA_POLL_LIMIT = 2_000_000`. `dma` is required by the safety contract to be Normal-NC or coherent, and `clean` is called on `[dma_addr, dma_addr+48)` before and `[dma_addr, dma_addr+16)` after the trigger. |
| B10 | `SimpleFb::pixels_mut` block | `core::slice::from_raw_parts_mut(base_addr as *mut u8, size_bytes)` | Agent B | Valid because `SimpleFb::new`'s safety contract guarantees `base_addr` is valid for `size_bytes` writable bytes for the lifetime of the struct, `&mut self` guarantees exclusive access for the returned borrow, and `size_bytes <= isize::MAX` was checked without dereferencing in `SimpleFb::new`. |
| B11 | `SimpleFb::new` / `Ramfb::new` cache contract (no direct unsafe block; safety contract) | `unsafe fn new` constructors | Agent B | `SimpleFb` requires a mandatory `CacheCleanFn` (no `Option`), a byte range `(start, end)` matching `platform_qemu_virt::mmu::clean_range`; `present` calls it per dirty row with checked ranges inside `[base, base+size)`. The region is Normal-NC or Normal-WB cleaned by that hook; `noop_cache_clean` is only for Normal-NC/coherent memory. `Ramfb` likewise takes a mandatory `CacheCleanFn` and `CacheInvalidateFn`: clean `[dma_addr, dma_addr+48)` before the trigger, invalidate `[dma_addr, dma_addr+16)` after the trigger/before polling, and clean each dirty pixel row in `present`; `dma`/`pixels` must be Normal-NC or made coherent by the hooks. |
| B-T1 | `tests::simplefb_writes_and_calls_clean_per_dirty_row` block | `SimpleFb::new(base, size, info, recording_clean)` | Agent B | Test-only; `backing` is a heap allocation of `size` bytes outliving the `SimpleFb`, exclusively borrowed; constructor validates geometry. |
| B-T2 | `tests::simplefb_validates_constructor` block | rejection-path `SimpleFb::new` calls | Agent B | Test-only; all calls are rejected before any pointer dereference; base addresses non-zero, no memory access. |
| B-T3 | `tests::ramfb_rejects_invalid_inputs_before_mmio_access` block | rejection-path `Ramfb::new` calls | Agent B | Test-only; all calls are rejected before MMIO access (`mmio_base = 0`) or pointer/MMIO use; lengths/geometry invalid. |

# Unsafe code inventory

## Agent D — `platform/hosted/src/lib.rs` (`ThreadPool`)

`model-format` and `tokenizer` are `#![forbid(unsafe_code)]`; `inference-core`
is `#![deny(unsafe_code)]` with one allowed function (Phase 22 F2c, last row).
The other unsafe is in the std hosted thread pool needed to bridge the frozen
`WorkerPool::run(&self, f: &(dyn Fn(usize) + Sync))` signature to persistent
worker threads.

| Location | Unsafe item | Owner | Invariant / bounds |
|---|---|---|---|
| `platform/hosted/src/lib.rs` `JobRef` | `unsafe impl Send for JobRef` and `unsafe impl Sync for JobRef` | Agent D/C | Carries a raw pointer to the borrowed `&(dyn Fn(usize)+Sync)` only while `ThreadPool::run` keeps that reference alive on its stack; the pointee is `Sync`, so concurrent reads from workers are sound. |
| `platform/hosted/src/lib.rs` `ThreadPool::run` | `core::mem::transmute` erasing the closure reference lifetime to `'static` for storage in the stack-local `JobRef` | Agent D/C | Lifetime is erased for storage only. The `JobRef` local outlives publication and join; `run` waits (time-bounded spin / condvar fallback) until `completed == n_tasks`, then clears `Shared::job_ref` (SeqCst) and waits until no background worker holds a reference (`active == 0`) before returning (Phase 15; workers still asleep never see the job); no worker dereferences the pointer after the borrowed closure's real lifetime ends. `run_lock` serialises generations. |
| `platform/hosted/src/lib.rs` `worker_loop` | `unsafe { &*(*job_ref_ptr).0 }` | Agent D/C | Dereferenced only after the worker increments `Shared::active` and then loads a non-null `job_ref` (both SeqCst, a Dekker pair with `run`'s `job_ref` clear and `active` load: either the worker sees null or `run` sees `active > 0`); `run` keeps the `JobRef` local alive until this worker's `active` decrement in `leave_job`. Bounded by `n_tasks` task indices via atomic `next`; every task index `0..n_tasks` is executed exactly once by exactly one executor (caller or worker). |
| `platform/hosted/src/lib.rs` `ThreadPool::run_chunked` | `core::slice::from_raw_parts_mut(base.add(i * chunk_len), chunk_len)` | Phase 15 | `run` calls the task exactly once per `i in 0..n` with `n = data.len() / chunk_len`, so the ranges `[i*chunk_len, (i+1)*chunk_len)` are disjoint, in bounds and handed out once; `data` is exclusively borrowed for the whole call and `run` returns only after every task returned. Covered by `tests/attention_pooled_parity.rs` (bit-identical to the serial default). |
| `platform/hosted/src/lib.rs` `ChunkBase` | `unsafe impl Sync`/`Send for ChunkBase` | Phase 15 | Raw base pointer of the `run_chunked` buffer, used only inside `run_chunked` to derive the disjoint per-task slices above. |
| `crates/inference-core/src/lib.rs` `as_atomic_bits` | `core::slice::from_raw_parts(out.as_mut_ptr().cast::<AtomicU32>(), out.len())` | Phase 22 F2c | `AtomicU32` and `f32` have equal size and alignment (compile-time assertion) and no invalid bit patterns; the returned slice keeps the exclusive borrow of `out`, so every access in its lifetime is atomic. Sound for any caller: wrong indices panic, overlapping stores give a wrong value, never a data race. `WorkerPool::run` joins before `out` is read again. Covered by `as_atomic_bits_stores_into_the_slice` and the hosted parity tests. |

## Agent A — `kernel/`, `platform/qemu-virt/`, `platform/alioth/`

`platform/qemu-virt/src/model_store.rs`, `kernel/src/infer.rs` and
`kernel/src/bench_mode.rs` contain no `unsafe` blocks; `kernel/` no longer
contains a duplicate virtio transport. One row per Rust
`unsafe` item/block (H-S10); `global_asm!` sections are also listed per block
because they manipulate architectural state. All sites carry a `// SAFETY:`
comment; no third-party code was copied. `kernel/src/virtio_input.rs` (a
short-lived local workaround for Agent C's queue-offset bug) was deleted after
Agent C's fix merged; `input-drivers::VirtioInput` is used again.

### `kernel/src/main.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A1 | `global_asm!` boot header, `_entry`, EL2→EL1 drop, relocation loop, BSS clear, `kernel_main` call | EL1/EL2 only (`CurrentEL` checked; EL3 halts); SP from linker 8×64 KiB stack; VBAR 2 KiB aligned; FPEN=3 and FPCR/FPSR reset to 0; relocation loop bounded by `.rela.dyn` symbols and handles RELATIVE/ABS64 only; BSS loop bounded by linker symbols. |
| A2 | `global_asm!` `secondary_entry` | PSCI-started secondaries at EL1/EL2; core index `<= 7` checked (QEMU: MPIDR Aff0; alioth feature: MPIDR shifted right 8 to read Aff1, matching the DTB `0x0,0x100..0x700` encoding); stack from `__stacks_start + (core+1)*64 KiB`; FP enabled/FPCR/FPSR cleared. |
| A3 | `global_asm!` `__vectors` + full trap stubs | 2048-byte aligned 16-entry table; full frame 288 bytes matching `TrapFrame`; ELR/SPSR/ESR/FAR read for diagnostics; stack 16-byte aligned. |
| A4 | `global_asm!` `.Lvec_irq` frame | 704 bytes: x0..x18/x30 + ELR/SPSR + FPCR/FPSR + all q0..q31 with 32-byte pair strides; restore before `eret`; SP alignment preserved. |
| A5 | `global_asm!` `.Lirq_clobber_fp` | Intentionally overwrites q8..q15 after save so the live-NEON selftest `irq_fp` detects any missing/incorrect save/restore; values restored from frame before `eret`. |
| A6 | `unsafe extern "C"` `__image_start/__image_end/secondary_entry` | Symbols supplied by `linker.ld`/`global_asm!`; only addresses taken. |
| A7 | `wfi` in `kernel_main` bring-up failure path | Parks core with interrupts masked; no memory operands. |

### `kernel/src/exceptions.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A8 | `halt()` `wfi` | Parks core with interrupts masked; no memory operands. |
| A9 | `unexpected_exception` `&*frame` | Pointer is the stack `TrapFrame` just filled by the vector stub (288-byte `#[repr(C)]` layout matches offsets); read-only then halts. |

### `kernel/src/selftests.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A10 | `unsafe extern "C"` `bmllm_irq_fp_probe` declaration | Symbol defined by the module's `global_asm!`; ABI `(u64, *const u8, *mut u8)`. |
| A11 | Aligned `alloc::alloc::alloc/dealloc` with `Layout(8192,4096)` | Pointer checked non-null/4096-aligned; accesses bounded to 8192 bytes; deallocated with same layout. |
| A12 | `bmllm_irq_fp_probe(target, input, output)` call | Both `Aligned16` buffers are 16-byte aligned, 128 bytes, live across call; probe preserves callee-saved q8..q15, writes only output 128 bytes, loop deadline bounded by CNTVCT. |

### `kernel/src/tui_mode.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A13 | `alloc_input_dma` `alloc_zeroed(Layout(4096,4096))` | Page-aligned zeroed heap allocation, null checked; leaked after driver success or freed after failed probe. |
| A14 | `alloc_input_dma` `DmaMemory` `from_raw_parts_mut` slices | Four disjoint ranges inside the 4096-byte block (desc 0..1024, avail 1024..1156, used 2048..2564, events 3072..3584), alignments 16/2/4/8 met; block never freed on success. |
| A15 | TUI `alloc_zeroed(Layout(fb_size,4096))` | Framebuffer size is runtime `bmllm.fb=WxH` (default 1024x768), parsed with `16 <= W,H <= 4096`, `fb_stride = W.checked_mul(4)`, `fb_size = fb_stride.checked_mul(H)`, and `Layout::from_size_align(fb_size, 4096)` checked (max 64 MiB); null checked; page-aligned; never freed. |
| A16 | TUI pixels `from_raw_parts_mut(pixels_ptr, fb_size)` | Exclusive `'static` slice of exactly the checked `fb_size` bytes over the leaked page-aligned heap block; only owner is `Ramfb`. |
| A17 | `Ramfb::new(fw_cfg_base, &mut dma.0[..], pixels, info, mmu::clean_range, mmu::clean_invalidate_range)` | `fw_cfg_base` from DTB or QEMU default; aligned `AlignedDma` outlives `Ramfb`; pixels identity-mapped Normal-WB RAM of the runtime `fb_size`; `Ramfb::new` validates `PixelFormat::Xrgb8888`, `width/height >= 16`, stride `>= width*bpp`, and `pixels.len() >= stride*height` with checked arithmetic before encoding the runtime geometry; `mmu::clean_range` cleans the DMA descriptor and checked in-bounds dirty rows and `mmu::clean_invalidate_range` invalidates the descriptor status before polling. |
| A18 | `VirtioInput::new(base, dma)` (Agent C driver) | `base` is a DTB `virtio,mmio` Device-nGnRE window; `dma` is the freshly allocated identity-mapped Normal-WB block with valid layout; driver checks magic/version/device id and queue bounds; error path drops slices before dealloc. |
| A19 | `dealloc(ptr, layout)` after failed probe | Runs only when `VirtioInput::new` returned `Err` (DMA slices dropped); same page-aligned layout as allocation. |
| A19a | alioth TUI `SimpleFb::new(base, size, info, noop_cache_clean)` | `base/size` come from the alioth platform framebuffer (continuous-splash `0x9c000000 + 0x02300000`), identity-mapped Normal-NC by the alioth stage-2 MMU; `SimpleFb::new` validates geometry/bounds before storing; this TUI mode is the sole owner and loops forever; noop clean is valid for Normal-NC. |
| A19b | `PinnedModel::byte_slices` `core::slice::from_raw_parts(bytes.as_ptr(), bytes.len())` (P18-L-05 / P18-R-12) | Owner: worker B (`kernel/src/tui_mode.rs`). Each pointer comes from `LoadedModel::bytes()` inside `LoadedShards` owned by the boxed `PinnedModel`; buffers are never resized or reallocated, the slice length is exactly the shard buffer length, and the returned `&'static [u8]` views are only consumed while the boxed owner is kept alive in `SelectedModel`/`AppConfig` (owner dropped after engine/benchmark runner). `ModelBytes::Embedded` returns the original `'static` embedded slice. |
| A19c | `PinnedModel::model_ref` `&*(model as *const Model<'static>)` (P18-L-05 / P18-R-12) | Owner: worker B (`kernel/src/tui_mode.rs`). The `Model` value lives inside the heap-allocated `Box<PinnedModel>` (stable address); `model_ref` is called only after `set_model` stored `Some(model)` and the resulting reference is used only while `SelectedModel::model_owner`/`AppConfig::model_owner` keeps the owner alive. Drop order is enforced: `PinnedModel` fields declare `model` before `bytes`; `SelectedModel`/`AppConfig` declare `engine`, `bench`, then the crate-private `model_owner`; `App::confirm_model_select` clears engine/bench/owner in that order before loading the next model; `AppConfig::install_selected` installs engine, bench then owner. |
| A19d | `PinnedModel::new` `Box::new(Self { model: None, bytes })` (P18-R-17 residual) | Owner: worker B. Single infallible `Box` allocation for the owner (no stable fallible Box constructor on this toolchain); slice-table allocations use `try_reserve` in `byte_slices` and report `OutOfBudget` instead of aborting. Documented residual `P18-R-17`. |


### `platform/qemu-virt/src/lib.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A20 | `dtb_slice` `from_raw_parts` | DTB base/size validated by FDT parser, excluded from heap and never remapped; returns kernel-lifetime read-only slice for virtio-mmio scan. |
| A21 | `power_off` `wfi` | Parks core if PSCI SYSTEM_OFF unexpectedly returns; no memory operands. |
| A22 | `boot` DAIFClr `asm!` block | Clears IRQ mask only after VBAR, GIC, timer and heap init; followed by `isb`. |

### `platform/qemu-virt/src/cpu.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A23 | `read_id_aa64isar0_el1` `mrs` | Read-only identification register, no side effects, EL1 allowed. |
| A24 | `read_id_aa64isar1_el1` `mrs` | As A31 (I8MM source [55:52]). |
| A25 | `read_id_aa64pfr0_el1` `mrs` | As A31. |
| A26 | `current_el` `mrs currentel` | As A31. |
| A27 | `read_mpidr` `mrs mpidr_el1` | As A31. |
| A27a | `read_midr` `mrs midr_el1` (Agent C topology capture) | Read-only identification register, no side effects, EL1 allowed; value stored per core for `CpuTopology` part decoding. |

### `platform/qemu-virt/src/fdt.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A28 | `read_be32_raw` byte reads | Called only at fixed offsets 0..0x24 of the bootloader DTB header after null check; `totalsize` 0x48..=1 MiB validated before further reads. |
| A29 | `dtb_slice` `from_raw_parts` | `off+len <= totalsize` checked; DTB memory reserved for kernel lifetime; internal parser use only (copies into fixed arrays). |
| A29a | `pub unsafe fn parse(dtb)` | Caller contract: `dtb..dtb+totalsize` (including at least the 0x48-byte header) is readable identity-mapped DTB memory for the parse; boot callers pass the bootloader `x0` DTB and stage-1 `facts::capture` first bounds-checks `dtb` to plausible DRAM alignment/range and checks the FDT magic. Fixes F16-20. |

### `platform/qemu-virt/src/gic.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A30 | `read32` volatile | GIC MMIO address from DTB dist/redist bases + fixed offsets within frames; Device-nGnRE mapping. |
| A31 | `write32` volatile | As A38. |
| A32 | `write8` volatile | Byte-wide IPRIORITYR access within GICR frame; Device mapping. |
| A33 | `read64` volatile | 64-bit GICR_TYPER at aligned base+8. |
| A34 | `dsb` asm | `dsb sy` barrier. |
| A35 | `isb` asm | `isb` barrier. |
| A36 | `init` ICC_SRE_EL1 mrs/msr block | EL1 GIC CPU interface sysreg access after distributor ARE_NS; sets SRE bit 0. |
| A37 | `init` ICC_CTLR_EL1 mrs/msr block | Sets EOImode bit 1; same EL1/GIC precondition. |
| A38 | `init` ICC_PMR_EL1 msr block | Writes 0xff to unmask all priorities; same precondition. |
| A39 | `init` ICC_IGRPEN1_EL1 msr block | Enables Group 1 interrupts then `isb`; same precondition. |
| A40 | `acknowledge` ICC_IAR1_EL1 mrs | Called only from IRQ handler; returns acked INTID. |
| A41 | `end_interrupt` EOIR1/DIR msr block | Writes the acked INTID once to EOIR1 and DIR; follows `isb`. |

### `platform/qemu-virt/src/heap.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A42 | `unsafe impl Sync for LockedState` | All `State` access serialized by `HEAP.lock` inside `with_state`; no other references escape. |
| A43 | `with_state` `&mut *HEAP.state.get()` | Spinlock held exclusively for closure duration (Acquire/Release); closure cannot panic/return without unlock path completing (checked arithmetic, bounded arrays). |
| A44 | `unsafe impl GlobalAlloc for HeapAllocator` | Contract: alloc returns null on OOM, ranges within identity-mapped RAM with requested size/align; dealloc requires pointer/layout from alloc; state locked. |
| A45 | `GlobalAlloc::alloc` | Size/align converted checked, rounded to 16 with checked add; returns null on overflow/uninitialized/OOM; pointer from stored extent address. |
| A46 | `GlobalAlloc::dealloc` | Null ignored; pointer+rounded size checked add; inserts/coalesces in bounded 64-block extent list; caller guarantees valid pointer/layout. |

### `platform/qemu-virt/src/mmu.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A47 | `write_entry` `table.add(index).write` | `table` points at one static `PageTable` in `.bss`; caller index `< 512`; single-threaded init before MMU on. |
| A48 | `read_entry` `table.add(index).read` | As A55. |
| A49 | `zero_tables` `ptr::write_bytes` | Called once in `init` before MMU on; clears L1/L2/L3 static arrays and resets `L3_USED`. |
| A50 | `map_block` `table.add(...).write` | L1 index masked `<4`; L2 offset `l1*512+l2` in bounds of static L2 array. |
| A51 | `allocate_l3` `l3_used_ptr().read()` | Single-threaded init; reads counter. |
| A52 | `allocate_l3` `l3_ptr().add(used*512)` | Checked `used < L3_POOL_TABLES=32`; pointer within L3 pool array. |
| A53 | `allocate_l3` `ptr::write_bytes(table,0,512)` | `table` is one pool sub-table; zeroed before use. |
| A54 | `allocate_l3` `l3_used_ptr().write(used+1)` | Single-threaded increment after success; `used` bounded. |
| A55 | `enable_mmu` system-register asm block | MAIR/TCR/TTBR0/SCTLR/TLBI sequence after identity map complete; barriers order table writes before SCTLR.M; tables 4 KiB aligned via `repr(align(4096))`. |
| A56 | `dc_cvac` asm | Caller owns mapped VA; cache clean to PoC has no memory semantic side effect. |
| A57 | `dc_civac` asm | As A64 (clean+invalidate). |
| A58 | `dc_ivac` asm | As A64 (invalidate; caller must preserve dirty data). |
| A59 | `ic_iallu` asm block | Instruction cache invalidate all + `dsb ish`/`isb`; standard maintenance. |
| A60 | `dsb_sy` asm | `dsb sy` barrier. |
| A61 | `dsb_ish` asm | `dsb ish` barrier. |
| A62 | `dmb_ish` asm | `dmb ish` barrier. |
| A63 | `isb` asm | `isb` barrier. |
| A64 | `cache_line_size` `mrs ctr_el0` | Read-only ID register; line clamped 16..256. |

### `platform/qemu-virt/src/psci.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A65 | HVC asm block | Conduit selected from DTB; SMCCC args x0..x3, result x0; `clobber_abi("C")` declares x4-x18 clobbers; `nostack`. |
| A66 | SMC asm block | As A73 (SMC conduit). |

### `platform/qemu-virt/src/timer.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A67 | `read_cntfrq` `mrs cntfrq_el0` | Read-only counter frequency sysreg, EL1 accessible (EL2 entry sets CNTHCTL_EL2=3). |
| A68 | `read_cntvct` `mrs cntvct_el0` | Read-only virtual counter, no side effects. |
| A69 | `write_cntv_cval` `msr cntv_cval_el0` | Programs compare value; interval non-zero, wrapping add handles counter wrap. |
| A70 | `write_cntv_ctl` `msr cntv_ctl_el0` | Enables/masks virtual timer (enable=1, IMASK=0 after arming). |
| A71 | `init` `isb` asm | Orders timer control write before return. |

### `platform/qemu-virt/src/uart.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A72 | `write_byte_locked` FR/DR volatile block | Base from DTB pl011 or default 0x09000000 Device-nGnRE mapped; 32-bit aligned offsets; waits TXFF clear (bounded by hardware). |
| A73 | `enable` CR volatile write | Writes CR.UARTEN|TXE|RXE to same PL011 device window. |

### `platform/qemu-virt/src/worker.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A74 | `wfe` asm | Event wait, no memory operands; not `nomem` (compiler barrier) so the submission re-check after a wake is not hoisted (audit H14-8). |
| A75 | `dsb ish; sev` asm | `dsb ish` makes the submission visible to all PEs before SEV wakes them (SEV is not a barrier; audit H14-8). Not `nomem`. |
| A76 | `job_loop` `&*job` deref | Only a participant of the polled submission (epoch and participant mask are one word, `crates/worker-sync`). Job stored with Release before the submission; the caller waits `done==n_tasks` and the acknowledgement of every participant (Acquire) before returning; a timed-out wait panics, and the kernel aborts without unwinding (`compile_error!` otherwise), so the frame stays; `'static` cast erases stack lifetime only; index checked `< n`. |

### `platform/alioth/src/board.rs`

`pub unsafe fn init()` carries the documented MMU/reserved-memory contract
(H-S11): the caller must have identity-mapped the framebuffer (Normal-NC),
ramoops (Normal WB) and WDT/TSENS/EPSS MMIO (Device-nGnRE) and own them
exclusively. It never clears an existing Android ramoops record (H-H7).

| # | Item / block | Invariant / bounds |
|---|---|---|
| A77 | `RamoopsLog::new(RAMOOPS_BASE, 2 MiB)` | Reserved ramoops console zone identity-mapped Normal WB RAM; board owns it; excluded from heap; `open()` preserves existing records. |
| A78 | `AliothCpuThermal::new()` | TSENS0 TM/SROT windows identity-mapped Device-nGnRE; read-only driver; error mapped to None. |
| A79 | `EpssFreq::alioth(XO_HZ, 0)` | Three EPSS domain windows identity-mapped Device-nGnRE; read-only; alternate rate 0 yields N/A for src==0 rows. |

### `platform/alioth/src/ramoops.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A80 | `flush_range` `dc cvac`/`dsb ish`/`isb` block | Range lies in reserved console zone (<=2 MiB); lines aligned down to 64; only cache maintenance. |
| A81 | `pub unsafe fn new` | Caller guarantees reserved identity-mapped normal RAM region; zone clamped to 2 MiB; capacity = zone-12 checked. |
| A82 | `read_header` `read_volatile` loop | Reads only the 12-byte header inside the reserved identity-mapped console zone; used by `open()` to preserve Android records. |
| A83 | `write_bytes` `write_volatile` loop | Callers bound offset+len <= HEADER_SIZE+capacity; region valid for board lifetime; append path preserves prior bytes. |

### `platform/alioth/src/watchdog.rs`

`ApassWatchdog::new/state/pet` are `unsafe fn`s (H-S11) whose documented
contract requires the identity-mapped APSS WDT base and exclusive ownership;
the internal unsafe blocks are listed below.

| # | Item / block | Invariant / bounds |
|---|---|---|
| A84 | `read32` volatile | Fixed APSS WDT register address `0x17c10000 + offset`, Device-nGnRE mapped; read-only. |
| A85 | `write32` volatile (cfg `wdt-pet` only) | Compiled only with explicit `wdt-pet` feature; writes documented RST register; default build has no WDT write path. |

### `platform/alioth/src/facts.rs` (stage 1)

| # | Item / block | Invariant / bounds |
|---|---|---|
| A86 | `read_current_el` `mrs currentel` | Read-only system register, no side effects, EL1+. |
| A87 | `read_midr` `mrs midr_el1` | Read-only identification register. |
| A88 | `read_cntfrq` `mrs cntfrq_el0` | Read-only counter frequency register. |
| A89 | `read_be32` `read_volatile` | Address checked inside `0x4000_0000..0x2_8000_0000` and 4-byte aligned; MMU off so the read is Device-nGnRnE; only reads the 4-byte big-endian FDT magic. |

### `platform/alioth/src/stage1.rs`

| # | Item / block | Invariant / bounds |
|---|---|---|
| A90 | `RamoopsLog::new_direct(RAMOOPS_BASE, RAMOOPS_CONSOLE_SIZE)` | Region `0xB000_0000..+2 MiB` is the reserved Android ramoops console zone; MMU off with non-cacheable Device accesses so `new_direct` disables cache maintenance; `open()` preserves existing records; all writes bounds-asserted by `assert_ramoops_bounds`. |
| A91 | `paint_framebuffer` `from_raw_parts_mut(CONT_SPLASH_BASE, FB_FRAME_BYTES)` | MMU off; frame is 4320*2400 bytes inside `[0x9c000000, 0x9c000000+0x2300000)` (`assert_fb_bounds`); stage 1 owns the scanout buffer exclusively; no writes outside it. |
| A92 | `run` `dsb sy`/`isb` | Ensure framebuffer/ramoops Device stores complete before idling; barriers only. |
| A93 | `idle_forever` `wfe` loop | DAIF masked, no interrupts armed and no memory operands; parks the boot core forever. |

### `platform/alioth/src/ramoops.rs` (stage-1 addition)

| # | Item / block | Invariant / bounds |
|---|---|---|
| A94 | `pub unsafe fn new_direct` | Caller guarantees the console zone is a reserved, identity-mapped region accessed with the MMU off/non-cacheable (no `dc cvac`); zone clamped to 2 MiB; capacity = zone-12 checked; used by stage 1 only. |

### `platform/alioth/src/mmu.rs` (stage 2)

| # | Item / block | Invariant / bounds |
|---|---|---|
| A95 | `write_entry` `table.add(index).write` | `table` is a static page-table array in `.bss`; caller index `< 512`; single-threaded init before MMU on. |
| A96 | `read_entry` `table.add(index).read` | As A95; entries initialised before read during init. |
| A97 | `zero_tables` `write_bytes` block | Called once from `init` before MMU on; clears L1, 10 L2 tables and 56 L3 tables and resets `L3_USED` (Phase 16 raised 48 -> 56 for the USB DMA pool). |
| A98 | `map_block` `l2_ptr().add(...).write` | L1 masked `<512` then checked `< MAX_L1_TABLES=10`; offset `l1*512+l2` inside static L2 array; l2 `<512`. |
| A99 | `allocate_l3` `l3_used_ptr().read` | Single-threaded init; bounded counter. |
| A100 | `allocate_l3` `l3_ptr().add(used*512)` | `used < L3_POOL_TABLES=56` checked; pointer stays in static pool. |
| A101 | `allocate_l3` `write_bytes(table, 0, 512)` | `table` is one pool sub-table; cleared before use. |
| A102 | `allocate_l3` `l3_used_ptr().write(used+1)` | Single-threaded; incremented after successful allocation. |
| A103 | `enable_mmu` system-register asm block | EL1 MAIR/TCR/TTBR0/TLBI/SCTLR sequence after the identity map covers code, data, MMIO (including the explicit Device-nGnRE DWC3 window `0xa600000..+0x100000`), framebuffer and Normal-NC USB DMA pool; barriers order table writes before SCTLR.M/C/I; tables `repr(align(4096))`. |
| A104 | `dc_cvac` asm | Caller owns a mapped VA; clean to PoC, no memory side effects. |
| A105 | `dc_civac` asm | As A104 (clean+invalidate). |
| A106 | `cache_line_size` `mrs ctr_el0` | Read-only ID register; line clamped 16..256. |
| A107 | `clean_range` `dsb ish` asm | Barrier after dc cvac loop; range bounded by caller. |
| A108 | `clean_invalidate_range` `dsb ish` asm | Barrier after dc civac loop; range bounded by caller. |

### `platform/alioth/src/screen.rs` (stage 2 console)

| # | Item / block | Invariant / bounds |
|---|---|---|
| A109 | `with_state` `&mut *state_ptr()` | Spinlock `LOCK` is held exclusively for the closure call; closure cannot allocate, format or panic/re-enter; the single static `STATE` has no other live references while locked. |
| A109a | `try_with_state` `&mut *state_ptr()` | Non-blocking IRQ path: `compare_exchange` acquires `LOCK` once or returns `None` on contention; on success the same exclusivity/no-panic/no-reentry invariant as A109 holds for the closure call. Added for F16-03. |
| A109b | `pub unsafe fn init(base, info)` | Caller contract: `base..base+stride*height` is a live identity-mapped coherent/Normal-NC framebuffer outside heap/kernel allocations, not concurrently written, 4-byte aligned and `stride >= width*4`; checks reject zero/overflow/stride-invalid geometry before storing it. Fixes F16-20. |
| A110 | `framebuffer_slice` `from_raw_parts_mut` | `base..base+len` is the continuous-splash framebuffer mapped Normal-NC by the stage-2 alioth MMU; callers hold `LOCK` (blocking `write_str` or non-blocking `try_write_str` for IRQ messages) and only the console writes while `ACTIVE`; `len = stride*height` computed from the validated geometry. |

### `platform/alioth/src/boot.rs` (stage 2)

| # | Item / block | Invariant / bounds |
|---|---|---|
| A111 | `boot` `msr daifclr, #2`/`isb` | Clears the IRQ mask only after stage-2 MMU, heap, GICv3 and the architected timer are initialised (and only when stage 2 is explicitly requested). |


### Phase 16 — `platform/alioth/src/usb/` (DWC3 CDC-ACM hardware layer)

`crates/usb-acm` forbids `unsafe`. All MMIO/DMA `unsafe` is confined to
`platform/alioth/src/usb/dwc3.rs`; `usb/mod.rs` owns only the locked static
driver handle. The stage-2 MMU (`platform/alioth/src/mmu.rs`) maps the DWC3
window `0xa600000..+0x100000` Device-nGnRE and the heap-excluded DMA pool
Normal-NC before `usb::init` runs; `map_device_range`/`map_nc_range` reuse the
existing `write_entry`/`allocate_l3` blocks above (no new unsafe blocks).

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| A112 | `usb/dwc3.rs` `Dwc3::read32` | `read_volatile` of `u32` at `base + off` | Phase 16 USB | `base` is the fixed alioth DWC3 core MMIO base `0xa600000`, mapped Device-nGnRE by stage-2 `mmu::init`; every `off` is a fixed 4-byte-aligned DWC3 register constant inside `CORE_MMIO_SIZE = 0x100000` (`debug_assert`). |
| A113 | `usb/dwc3.rs` `Dwc3::write32` | `write_volatile` of `u32` at `base + off` | Phase 16 USB | Same fixed DWC3 MMIO window/offset contract as A112; writes only documented DWC3 core registers (no GCC/GDSC/PHY/PMIC/SMMU). |
| A114 | `usb/dwc3.rs` `Dwc3::dma_read_bytes` | `read_volatile` of `u8` at `dma_base + off + i` | Phase 16 USB | The DMA pool is the 64 KiB-aligned, heap-excluded Normal-NC region passed to `Dwc3::init` (`dma_size >= DMA_USED_BYTES = 32 KiB` validated, `dma_base % 0x1000 == 0`); all callers use fixed layout offsets inside `DMA_USED_BYTES` (event buffer 0..4 KiB, TRB slots at 4 KiB + ep*64, EP buffers at 8 KiB + ep*4 KiB), so the pointer is valid and exclusively owned. |
| A115 | `usb/dwc3.rs` `Dwc3::dma_write_bytes` | `write_volatile` of `u8` at `dma_base + off + i` | Phase 16 USB | Same DMA-pool ownership/bounds contract as A114; offsets stay inside the Normal-NC pool; accesses are ordered with `core::sync::atomic::fence(SeqCst)` around TRB/event hand-offs. |
| A116 | `usb/mod.rs` `with_driver_locked` | `(*core::ptr::addr_of_mut!(DRIVER)).as_mut().map(f)` | Phase 16 USB | `LOCK` is held exclusively (Acquire/Release spinlock) for the closure call; `DRIVER` is only written in `init` under the same lock and never aliased; the closure calls only `Dwc3` methods that never print or re-enter this module, so unlock always runs. |
| A117 | `usb/mod.rs` `with_driver_try` | `(*core::ptr::addr_of_mut!(DRIVER)).as_mut().map(f)` | Phase 16 USB | Same as A116, but `LOCK` is acquired with `compare_exchange` and returns `None` on contention; used by the timer tick so an interrupted console writer cannot deadlock. |
| A118 | `usb/mod.rs` `init` | `*core::ptr::addr_of_mut!(DRIVER) = Some(driver)` | Phase 16 USB | Boot-time single-threaded init after stage-2 MMU/screen; `LOCK` held; `ACTIVE` is still false so no other path can access `DRIVER`; called at most once per boot. |

## Agent C — `input-drivers`, `sm8250` (blocks C1..C66)

H-S10: one row per `unsafe` block (66 total) in source order; every block has an adjacent `// SAFETY:` comment. Shared `crates/touch-transform` and `crates/benchmark/src/thermal_gate.rs` contain no `unsafe`. Constructors whose safety contract is not represented by a block of their own: `Tlmm::new` stores a caller-mapped base (`pin` accessors validate bounds before use), `Tsens::new` validates windows/count/version via `read_srot`, `EpssFreq::alioth` stores the three caller-mapped bases, and `AliothTouch::new` documents the SE/wrapper/TLMM + clock/rail contract above its blocks (C19-C21).

| # | Location | Operation | Owner / invariant / bounds |
|---|---|---|---|
| C1 | virtio_input.rs `Mmio::read32` | volatile `u32` read at `base + off` | Agent C. `base` is the live identity-mapped virtio-mmio v2 window from `VirtioInput::new`; `off` is always one of the fixed 4-byte-aligned register constants at the top of the file. |
| C2 | virtio_input.rs `Mmio::write32` | volatile `u32` write at `base + off` | Agent C. Same window/offset contract as C1; every caller writes only documented transport registers. |
| C3 | virtio_input.rs `Mmio::write64` | two `write32` halves at `off` and `off+4` | Agent C. Caller passes a queue-address register offset (`0x080`, `0x090`, `0x0a0`); both halves are 4-byte aligned inside the live window. |
| C4 | virtio_input.rs `VirtioInput::new` | read `REG_MAGIC` | Agent C. `VirtioInput::new` safety contract: live identity-mapped virtio-mmio window for the driver lifetime; fixed register offset. |
| C5 | virtio_input.rs `VirtioInput::new` | read `REG_VERSION` | Agent C. Same constructor window contract; read-only version probe (must be 2). |
| C6 | virtio_input.rs `VirtioInput::new` | read `REG_DEVICE_ID` | Agent C. Same constructor window contract; read-only device-id probe (must be 18). |
| C7 | virtio_input.rs `VirtioInput::new` | read `REG_QUEUE_NUM_MAX` | Agent C. Same constructor window contract; used to choose a power-of-two `qsize <= 64`. |
| C8 | virtio_input.rs `VirtioInput::new` | write `REG_QUEUE_NOTIFY` = 0 | Agent C. Queue 0 was configured and the device is live; fixed register write. |
| C9 | virtio_input.rs `VirtioInput::negotiate` | status/feature register writes and feature reads | Agent C. On the constructor's live window; `VIRTIO_F_VERSION_1` negotiated per virtio 1.x; `REG_QUEUE_*`/`REG_STATUS` offsets are fixed constants. |
| C10 | virtio_input.rs `VirtioInput::negotiate` | bounded `REG_STATUS` poll | Agent C. Live window; loop bounded by `POLL_LIMIT = 1_000_000`; returns error on timeout/failure. |
| C11 | virtio_input.rs `VirtioInput::setup_queue` | queue register writes/`QUEUE_NUM_MAX` read and `STATUS` write | Agent C. Live window; all ring addresses come from the caller-validated DMA slices held in `_dma`; queue 0 only. |
| C12 | virtio_input.rs `VirtioInput::poll` | read `used.idx` (offset 2) | Agent C. `used` points into the caller's DMA slice (`4 + 8*qsize` bytes, 4-byte aligned, kept alive by `_dma`); device writes used ring per virtio; `SeqCst` fence before reading. |
| C13 | virtio_input.rs `VirtioInput::poll` | read used-ring entry `id`/`len` | Agent C. `slot = last_used % qsize < qsize` so `4 + slot*8` is inside the used ring; `qsize <= 64`; at most `qsize` entries per poll. |
| C14 | virtio_input.rs `VirtioInput::poll` | read 8-byte event buffer `events[id]` | Agent C. `id < qsize` and `len >= 8` are checked before indexing; event region is `8*qsize` bytes, 8-byte aligned, identity-mapped as required by `DmaMemory`. |
| C15 | virtio_input.rs `VirtioInput::poll` | write `REG_INTERRUPT_ACK` / `REG_QUEUE_NOTIFY` | Agent C. Live window; queue 0 is configured; fixed register offsets. |
| C16 | virtio_input.rs `Queue::push_avail` | write avail-ring entry at `4 + 2*slot` | Agent C. `slot = next_avail % qsize < qsize`; avail region is `4 + 2*qsize` bytes, 2-byte aligned (validated in `new`); device-written used index has been observed first. |
| C17 | virtio_input.rs `Queue::push_avail` | write avail index at offset 2 | Agent C. Same avail-ring buffer as C16; `SeqCst` fence separates descriptor/avail writes from index publication. |
| C18 | alioth.rs `ResetPin for TlmmPin` | `TlmmPin::set_high` for reset | Agent C. `AliothTouch::new` configured GPIO 33 as output and owns it; only this dedicated reset line is driven. |
| C19 | alioth.rs `AliothTouch::new` | `GeniSpi::new(SE4, wrapper, ...)` | Agent C. Caller guarantees SE4/wrapper windows are identity-mapped device memory with clocks/votes enabled; constructor now refuses `ClockDisabled` if `SER_CLK_EN` is clear. |
| C20 | alioth.rs `AliothTouch::new` | `Tlmm::new(TLMM_BASE)` | Agent C. Caller guarantees the TLMM window (>= 0x1000*160 bytes) is identity-mapped/clocked; constructor stores the base only. |
| C21 | alioth.rs `AliothTouch::new` | configure SPI/CS/reset/IRQ pins | Agent C. Pins 8/9/10/11 (qup4), 33 (reset) and 39 (IRQ) are dedicated to touch on alioth; TLMM validates pin/drive/function and the caller owns the pins. |
| C22 | geni_spi.rs `GeniSpi::new` | read wrapper `QUP_HW_VER_REG` | Agent C. Constructor contract: live identity-mapped wrapper window (>= 0x2000 bytes); fixed 4-byte-aligned offset. |
| C23 | geni_spi.rs `GeniSpi::new` | read SE `GENI_FW_REVISION_RO` | Agent C. Same constructor contract for the SE window; read-only protocol probe (must be SPI = 1). |
| C24 | geni_spi.rs `GeniSpi::new` | read SE `GENI_SER_M_CLK_CFG` | Agent C. Same SE window; read-only H-H4 check of `SER_CLK_EN` bit 0 before any write. |
| C25 | geni_spi.rs `GeniSpi::new` | read SE `SE_HW_PARAM_0` | Agent C. Same SE window; read-only FIFO width/depth probe; invalid geometry returns `NoFifo` before writes. |
| C26 | geni_spi.rs `GeniSpi::new` | read SE `GENI_IF_DISABLE_RO` | Agent C. Same SE window; read-only FIFO-interface-disable probe; returns `NoFifo` if set. |
| C27 | geni_spi.rs `GeniSpi::init_registers` | write SE init/config registers | Agent C. Constructor contract covers MMIO and enabled clocks; writes only documented SE registers in `[0x20, 0xe30]` (GSI/IRQ clear, CGC, DMA cfg, output ctrl, force default, DMA off, watermarks, packing, word len, CPHA/CPOL, demux, trans cfg, optional clock divider); never touches PMIC, TLMM or other engines. |
| C28 | geni_spi.rs `GeniSpi::read32` | volatile `u32` read at `base + off` | Agent C. `base` is the constructor-validated SE/wrapper window; `off` is a fixed register constant; no bounds outside `base + off`. |
| C29 | geni_spi.rs `GeniSpi::write32` | volatile `u32` write at `base + off` | Agent C. Same window/offset contract as C28; callers use only documented SE registers. |
| C30 | geni_spi.rs `GeniSpi::set_cs` | write `SE_GENI_M_CMD0` CS opcode | Agent C. Constructor contract; opcode is one of the fixed `SPI_CS_ASSERT`/`DEASSERT` constants; followed by bounded `wait_done`. |
| C31 | geni_spi.rs `GeniSpi::wait_done` | read `SE_GENI_M_IRQ_STATUS` | Agent C. Constructor contract; loop bounded by `POLL_LIMIT = 2_000_000`. |
| C32 | geni_spi.rs `GeniSpi::wait_done` | write `SE_GENI_M_IRQ_CLEAR` on error | Agent C. Same SE window; writes the latched status bits back to the fixed clear register. |
| C33 | geni_spi.rs `GeniSpi::wait_done` | write `SE_GENI_M_IRQ_CLEAR` on done | Agent C. Same SE window; writes the latched status bits back to the fixed clear register. |
| C34 | geni_spi.rs `GeniSpi::transfer_chunks` | write TX/RX length and `M_CMD0` | Agent C. Constructor contract; `chunk <= capacity` derived from FIFO depth/width; length fits u32; fixed SE registers. |
| C35 | geni_spi.rs `GeniSpi::transfer_chunks` | write TX FIFO word | Agent C. Loop writes `ceil(chunk / bytes_per_word)` words where `chunk <= (tx_depth-1)*bytes_per_word`; fixed TX FIFO register. |
| C36 | geni_spi.rs `GeniSpi::transfer_chunks` | read `SE_GENI_RX_FIFO_STATUS` | Agent C. Constructor contract; fixed register; word count masked by `RX_FIFO_WC_MSK` and compared with expected words. |
| C37 | geni_spi.rs `GeniSpi::transfer_chunks` | read RX FIFO word | Agent C. Drain loop bounded by reported `rx_words`; copying into `rx` guarded by `got < chunk` and `off + chunk <= rx.len()`. |
| C38 | tlmm.rs `Tlmm::read32` | volatile `u32` read at `self.base + off` | Agent C. `Tlmm::new` contract: identity-mapped TLMM window >= 0x1000*160 bytes; callers compute `off = pin*0x1000 + {0,4,8}` only after `pin < 160`. |
| C39 | tlmm.rs `Tlmm::write32` | volatile `u32` write at `self.base + off` | Agent C. Same window/offset contract as C38; callers validate pin/field bounds. |
| C40 | tlmm.rs `configure_gpio` | read CTL register | Agent C. `pin < 160` checked; `off = pin*0x1000`; `drive <= 7` checked; window/ownership contract. |
| C41 | tlmm.rs `configure_gpio` | write CTL register | Agent C. Same checked pin/off and caller window contract; only mux/pull/drive masks modified. |
| C42 | tlmm.rs `set_function` | read CTL register | Agent C. `pin < 160` and `function <= 9` checked; fixed CTL offset. |
| C43 | tlmm.rs `set_function` | write CTL register | Agent C. Same checked pin/function; only mux mask bits modified. |
| C44 | tlmm.rs `set_direction` | read CTL register | Agent C. `pin < 160` checked; fixed CTL offset. |
| C45 | tlmm.rs `set_direction` | write CTL register | Agent C. Same checked pin; only OE bit modified. |
| C46 | tlmm.rs `set_level` | read IO register | Agent C. `pin < 160` checked; `off = pin*0x1000 + 4`. |
| C47 | tlmm.rs `set_level` | write IO register | Agent C. Same checked pin; only output bit modified; caller owns pin as output. |
| C48 | tlmm.rs `read_input` | read IO register | Agent C. `pin < 160` checked; `off = pin*0x1000 + 4`; read-only. |
| C49 | tlmm.rs `configure_irq` | read INTR_CFG register | Agent C. `pin < 160` checked; `off = pin*0x1000 + 8`. |
| C50 | tlmm.rs `configure_irq` | write INTR_CFG register | Agent C. Same checked pin; only detection/polarity/raw-status/target/enable fields modified; caller owns pin and GIC mapping. |
| C51 | tlmm.rs `TlmmPin::configure` | forward to `configure_gpio` | Agent C. Pin handle was created from a validated `Tlmm`; forwards the caller's window/ownership contract; `configure_gpio` re-validates bounds. |
| C52 | tlmm.rs `TlmmPin::set_function` | forward to `set_function` | Agent C. Same as C51; `set_function` validates pin and function <= 9. |
| C53 | tlmm.rs `TlmmPin::set_output` | forward direction+level | Agent C. One block calling `set_direction(true)` and `set_level`; both re-validate pin < 160; caller owns pin. |
| C54 | tlmm.rs `TlmmPin::set_input` | forward `set_direction(false)` | Agent C. Re-validates pin < 160; caller owns pin. |
| C55 | tlmm.rs `TlmmPin::set_high` | forward `set_level` | Agent C. Re-validates pin < 160; caller owns pin as output. |
| C56 | tlmm.rs `TlmmPin::read` | forward `read_input` | Agent C. Re-validates pin < 160; read-only. |
| C57 | tlmm.rs `TlmmPin::configure_irq` | forward `configure_irq` | Agent C. Re-validates pin < 160; caller owns pin and GIC mapping. |
| C58 | tsens.rs `Tsens::alioth_tsens0` | `Tsens::new(TSENS0_TM, TSENS0_SROT, 16)` | Agent C. Safety contract requires the fixed alioth TSENS0 windows to be identity-mapped device memory; `Tsens::new` validates count/alignment/version before any status read. |
| C59 | tsens.rs `Tsens::alioth_tsens1` | `Tsens::new(TSENS1_TM, TSENS1_SROT, 9)` | Agent C. Same contract for TSENS1 windows; read-only. |
| C60 | tsens.rs `Tsens::read_srot` | volatile `u32` read at `srot_base + off` | Agent C. `Tsens::new` validated the SROT window; offsets used are only `0x0`/`0x4`; reads only. |
| C61 | tsens.rs `Tsens::read_tm` | volatile `u32` read at `tm_base + off` | Agent C. `Tsens::new` validated the TM window; `off` is `0x00a0 + 4*n` with `n < sensor_count <= 16` (max 0xdc) or `0x00e4`; reads only. |
| C62 | tsens.rs `AliothCpuThermal::new` | `Tsens::alioth_tsens0()` | Agent C. Forwards the TSENS0 MMIO contract; no writes. |
| C63 | tsens.rs test `invalid_sensor_count...` | `Tsens::new(0,0,0)` | Agent C. Test-only: `new` rejects sensor count 0 before dereferencing any base. |
| C64 | tsens.rs test `invalid_sensor_count...` | `Tsens::new(0,0,17)` | Agent C. Test-only: `new` rejects sensor count 17 before dereferencing any base. |
| C65 | tsens.rs test `invalid_sensor_count...` | `Tsens::new(3,4,16)` | Agent C. Test-only: `new` rejects misaligned bases before any MMIO read. |
| C66 | epss.rs `EpssFreq::read32` | volatile `u32` read at `base + off` | Agent C. `EpssFreq::alioth` contract: three 0x1000-byte EPSS domains identity-mapped as device memory; domain index range-checked via `bases.get`; `off` is `0x000`, `0x100 + 4*idx` with `idx <= 39`, or `0x320`; reads only. |

## Agent G — `backend-aarch64` (`backends/aarch64/src/{lib.rs,neon.rs}`)

The crate is `#![no_std]` with no allocation. All `unsafe` is confined to
`src/neon.rs` (AArch64-only, `cfg(target_arch = "aarch64")`) and the dispatch
calls to it in `src/lib.rs`; on other targets the module is not compiled and
the crate is scalar/safe. Every block has an adjacent `// SAFETY:` comment.
Every kernel function is annotated with the matching `#[target_feature]`
(`neon`, `neon,dotprod`, or `neon,fp16`) and is called only from a safe
`compute::Backend` method after checking the runtime `CpuFeatures` flag that
the platform supplied (never assumed from the target triple). Shapes are
validated in the safe method before dispatch: `out.len() == rows.len()`,
`rows.end <= w.rows`, `x.f32.len() == w.cols`, quantized activation length
`cols / 32 * Q8_0_BLOCK_BYTES`, and `WeightMatrix::new` validated the row
byte sizes. `i8mm`/`sve` are never used.

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| G1 | `lib.rs` `matvec` neon dispatch calls (7 blocks) | Calls `neon::matvec_*` | Agent G | Preceded by assertions on `out.len()`, `rows.end`, `x.f32.len()`, `w` shape and quantized `x.q8` length; `features.neon` true (and `dotprod`/`fp16` true for those specific calls). No pointer is passed across the boundary; kernels receive validated slices. |
| G2 | `lib.rs` `quantize_row_q8_0` / `rmsnorm` / `softmax` / `dot` / `silu_mul` dispatch (5 blocks) | Calls `neon::quantize_row_q8_0`, `neon::rmsnorm`, `neon::softmax`, `neon::dot`, `neon::silu_mul` | Agent G | `features.neon` true; slice lengths checked by assertions in the methods (`x.len() % 32 == 0`, `out.len() == x.len()/32*34`, equal lengths for vector ops). Each method returns or falls through to scalar. |
| G3 | `neon.rs` `load_f32x4`, `load_f32_bytes`, `load_scale`, `load_s8x16`, `unpack_q4_0` | Unaligned/typed pointer loads (`vld1q_u8`, `vld1q_f32`, `vld1q_s8`, byte reads) and NEON nibble unpack | Agent G | Callers pass pointers into validated slices at offsets `c`/`b * block_bytes` where the loop bounds prove `c + 4 <= len` (or the complete 34/18-byte block is inside the row/activation). `load_f32x4` is used only on `&[f32]`/stack arrays (4-byte alignment); byte-weight loads use `vld1q_u8` (1-byte alignment). |
| G4 | `neon.rs` `sdot`, `block_sum_sdot`, `block_sum_neon` | Inline `asm!("sdot ...")` (register-only, `pure, nomem, nostack`) or widening `vmull_s8`/`vmovl_s16` arithmetic | Agent G | `sdot` is only compiled in functions with `#[target_feature(enable = "neon,dotprod")]` and only reached when runtime `CpuFeatures.dotprod` is true; operands are already-loaded 16-byte vectors. Exact i32 sum of 32 i8 products: products fit i16, widening before sum keeps i32 (max 524288). |
| G5 | `neon.rs` `matvec_f32`, `matvec_f16_neon`, `matvec_f16_fp16` | NEON loads/FMA/stores over rows and columns | Agent G | `features.neon` true (`fp16` true for the `_fp16` kernel); `out.len() == rows.len()`, `rows.end <= w.rows`, `x.len() == cols`. Main loops run while `c + 16/8/4 <= cols`, rows are obtained via safe `w.row(r)` (slice checked by the matrix), tails use scalar indexing. |
| G6 | `neon.rs` `matvec_q8_0_sdot`, `matvec_q4_0_sdot`, `matvec_q8_0_neon`, `matvec_q4_0_neon`, `prefetch` | `PRFM` hint (never faults, reads nothing into the program); raw pointer loads of 34-byte Q8_0 / 18-byte Q4_0 blocks and 34-byte activation blocks, SDOT or widening multiply, f32 scale accumulate | Agent G | Correct feature gate per function; row slices come from `w.row(r)` (`nb * block_bytes`) and `xq` length was asserted equal to `nb * 34`. Block offsets `b * 34` / `b * 18` are `< nb * size`; 4-row loop requires `idx + 4 <= out.len()` and rows `rows.start + idx + 3 <= rows.end <= w.rows`; remainder loop uses `idx < out.len()`. Each output element written once by index. |
| G7 | `neon.rs` `quantize_row_q8_0` | `vld1q_f32` on 32-element chunk, NEON max/round/narrow, `vst1q_s8` into 34-byte block | Agent G | `x.len()` is a multiple of 32 and `out.len() == x.len()/32*34` (asserted); iterates `chunks_exact(32)` / `chunks_exact_mut(34)`. Stores at offsets 2 and 18 write 16 bytes each inside the 34-byte block. Non-finite/subnormal-scale blocks call safe `backend_scalar::quantize_row_q8_0(xb, ob)` on the same 32/34-byte slices; no raw pointer escapes the chunk. |
| G8 | `neon.rs` `rmsnorm`, `dot`, `softmax`, `exp_ps`, `silu_mul` | NEON loads/stores/FMA/div/round and pointer reads with loop bounds | Agent G | `features.neon` true; `rmsnorm` and `dot`: lengths asserted equal/matching in `lib.rs`, loops `i + 4/8/16 <= n`, tails use Rust slice indexing; `softmax`: `i + 4 <= n`, `x` is a mutable slice; `exp_ps`: register-only (no memory); `silu_mul`: `i + 4 <= n`, `gate.len() == up.len()` asserted, tail uses `expf` and slice indexing. |
| G9 | `neon.rs` `exp_test` (`cfg(test)` only) | `vld1q_f32`/`vst1q_f32` on local `[f32; 4]` arrays | Agent G | Test-only; local stack array has 4 initialized f32 and 4-byte alignment; called only in the AArch64 test when `neon` is detected. |

### Agent G — Phase 10 additions (`backends/aarch64/src/{lib.rs,neon.rs}`, `crates/compute` safe default)

The additive `compute::Backend::{matmul, attention_head}` trait methods and
their defaults contain no `unsafe`; `crates/inference-core` remains
`#![forbid(unsafe_code)]`. The following blocks were added to the already
gated `backends/aarch64` crate; each has a `// SAFETY:` comment and the same
runtime `CpuFeatures` gating as G1–G9.

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| G10 | `lib.rs` free `matmul` dispatch (5 neon blocks plus `tokens == 1` safe forwarding) | Calls `neon::matmul_*` after validation | Agent G | Validates `out.len() == tokens*rows.len()`, `rows.end <= w.rows`, `x.len() == tokens*w.cols`, and quantized `xq.len() == tokens*cols/32*34` before dispatch; `neon`/`dotprod`/`fp16` checked at runtime; `tokens == 0 || rows.len() == 0` returns; `tokens == 1` calls the existing safe `matvec` contract. |
| G11 | `lib.rs` free `attention_head` dispatch (1 neon block) | Calls `neon::attention_head` | Agent G | Validates `q.len() == out.len() == head_dim`, `k.len() == v.len() == kv_len*head_dim`, `scores.len() >= kv_len`; `features.neon` true. Falls back to `backend_scalar::attention_head` otherwise. |
| G12 | `neon.rs` `load_q8_block`, `load_q4_block` helpers | Pointer loads of 34-byte Q8_0 / 18-byte Q4_0 blocks | Agent G | Callers pass a block pointer inside a validated weight row (`nb * block_bytes`) at offset `b * block_bytes`; `p.add(2/18)` and scale loads stay within the block; `vld1q_u8`/`vld1q_s8` require only byte alignment. |
| G13 | `neon.rs` `matmul_f32`, `matmul_f16_neon`, `matmul_f16_fp16` | Batched NEON loads/FMA/stores over token tiles (<=4 tokens) and columns | Agent G | `features.neon` (and `fp16` for the fp16 kernel); free-function assertions validated `x.len() == tokens*cols`, `out.len() == tokens*rows.len()`, `rows.end <= w.rows`. Loops bound `t0+tile <= tokens`, `idx < rows.len()`, `c+16/8/4 <= cols`, and `row` comes from safe `w.row`; tails use scalar indexing. |
| G14 | `neon.rs` macro-generated `matmul_q8_0_sdot`, `matmul_q8_0_neon`, `matmul_q4_0_sdot`, `matmul_q4_0_neon` | Batched block loads, SDOT/widening sums, per-token f32 scale accumulation, output stores | Agent G | Feature gate per macro expansion (`neon,dotprod` or `neon`); `tile <= MATMUL_BATCH <= 16`; `t0+tile <= tokens`; `idx+4 <= rows.len()` for the 4-row group and `idx < rows.len()` for remainder; row slices from `w.row`; `xq` length `tokens * nb * 34` validated; block offset `b * block_bytes < nb * block_bytes`; each output `[(t0+t)*rows.len() + idx]` written once, and `acc/s0..s3` arrays are indexed by `t < tile <= MATMUL_BATCH`. |
| G15 | `neon.rs` `attention_head` | Calls `dot` and `softmax` helpers, NEON loads/stores for V accumulation | Agent G | `neon` gate and shape validation in G11 (`q/k/v/scores/out` lengths); QK loop `t < kv_len` with `k` row slices inside `kv_len*head_dim`; softmax operates on `&mut scores[..kv_len]`; V accumulation loops `d+16/4 <= head_dim` and `t < kv_len`, loading `v[t*head_dim+d]` inside the slice and storing `out[d..]` within `head_dim`; scalar tail uses slice indexing. |
### Phase 62 — KV row kernels (`backends/aarch64/src/{lib.rs,kv.rs}`)

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| KV1 | `lib.rs` `kv_scores` / `kv_accumulate` dispatch (2 blocks) | Call `kv::scores` / `kv::accumulate` | Phase 62 | `features.neon` true and `codec.is_valid()`. The kernels assert `rows.len() == count * codec.row_bytes(dims)` before any read. |
| KV2 | `kv.rs` `Lanes::load` for `F32`, `F16`, `Q8`, `Q4`; `no_nan`, `widen_s8`, `scales` | Byte loads of 32/16/8/4 bytes, `FCVTL`/`FCVTL2` (register-only asm), scale loads | Phase 62 | Callers pass eight whole values inside a row, or a 32-byte local buffer. Rows are read as bytes, so no alignment is assumed. |
| KV3 | `kv.rs` `dot_rows`, `scores_as`, `add_columns`, `add_tail`, `accumulate_as` | Pointer reads of `q` and rows, reads and writes of `out` | Phase 62 | Offsets come from `Layout`, built from the valid codec and `dims`. Full chunks end inside a group; a tail copies exactly `tail_bytes(rem)` row bytes and `rem` values of `q` or `out` into local buffers. Row `t < count` starts `t * row_bytes` into `rows`. |

## Agent F — `benchmark::alloc_counter` (`crates/benchmark/src/alloc_counter.rs`)

All other Agent F code (`benchmark` runner/stats/sha256/json/prompt,
`platform/hosted/src/bench.rs`, `tools/benchcmp`) is safe Rust; `tools/benchcmp`
is a host-only std binary. The only `unsafe` in owned paths is the
`GlobalAlloc` forwarding wrapper that predates this task; it was kept frozen
and carries a `// SAFETY:` comment on every block. Per H-S10, every unsafe
item/block in `alloc_counter.rs` has its own row (F1–F9).

| # | Location / item | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| F1 | `alloc_counter.rs:48` `unsafe impl<A: GlobalAlloc> GlobalAlloc for CountingAlloc<A>` | Implements `GlobalAlloc` for the wrapper | Agent F | The impl is sound iff every method forwards the caller's contract unchanged to a valid `inner: A` allocator; `CountingAlloc<A>` can only be constructed with an `A` implementing `GlobalAlloc`. Counters are relaxed-atomic bookkeeping only and never influence returned pointers. |
| F2 | `alloc_counter.rs:49` `unsafe fn alloc` (declaration) | Contract entry point for `GlobalAlloc::alloc` | Agent F | Caller guarantees `layout` is a valid non-zero-size allocation layout per `GlobalAlloc::alloc`; wrapper forwards the same layout unchanged to `inner.alloc` and does not inspect the pointer except for null. |
| F3 | `alloc_counter.rs:51` `unsafe { self.inner.alloc(layout) }` | Unsafe call to `inner.alloc(layout)` | Agent F | Caller's `alloc` contract forwarded unchanged; `inner` is a valid `GlobalAlloc`. On non-null result `added(layout.size())` records `layout.size()` via relaxed atomics (may wrap counters only); on null no counter changes and null is returned. Returned pointer is exactly `inner`'s pointer. |
| F4 | `alloc_counter.rs:57` `unsafe fn alloc_zeroed` (declaration) | Contract entry point for `GlobalAlloc::alloc_zeroed` | Agent F | Caller guarantees valid non-zero-size `layout` per `GlobalAlloc::alloc_zeroed`; wrapper forwards unchanged to `inner.alloc_zeroed`. |
| F5 | `alloc_counter.rs:59` `unsafe { self.inner.alloc_zeroed(layout) }` | Unsafe call to `inner.alloc_zeroed(layout)` | Agent F | Caller's zeroed-allocation contract forwarded unchanged; `inner` is a valid `GlobalAlloc` that provides zeroed memory or returns null. Counter update only on non-null result; null propagates unchanged. |
| F6 | `alloc_counter.rs:65` `unsafe fn dealloc` (declaration) | Contract entry point for `GlobalAlloc::dealloc` | Agent F | Caller guarantees `ptr` is non-null and was allocated by this allocator with `layout`; wrapper calls `inner.dealloc(ptr, layout)` once and subtracts `layout.size()` from live bytes without dereferencing `ptr`. |
| F7 | `alloc_counter.rs:67` `unsafe { self.inner.dealloc(ptr, layout) }` | Unsafe call to `inner.dealloc(ptr, layout)` | Agent F | Caller's deallocation contract forwarded unchanged; `inner` is a valid `GlobalAlloc`. No pointer dereference or pointer escape occurs in the wrapper; bookkeeping uses only `layout.size()`. Live-byte subtraction may wrap only under extreme sizes/bookkeeping errors, never memory safety. |
| F8 | `alloc_counter.rs:70` `unsafe fn realloc` (declaration) | Contract entry point for `GlobalAlloc::realloc` | Agent F | Caller guarantees `ptr` came from this allocator with `layout` and `new_size > 0` per the `GlobalAlloc::realloc` contract; wrapper forwards unchanged to `inner.realloc`. |
| F9 | `alloc_counter.rs:72` `unsafe { self.inner.realloc(ptr, layout, new_size) }` | Unsafe call to `inner.realloc(ptr, layout, new_size)` | Agent F | Caller's `realloc` contract forwarded unchanged; `inner` is a valid `GlobalAlloc`. Only on a non-null result does the wrapper subtract `layout.size()` and add `new_size` to live/peak bytes; on null the old allocation remains owned by the caller and counters are unchanged. No pointer dereference in the wrapper. |

## Agent E — `platform/android` JNI handles and zero-copy model views

All blocks carry an adjacent `// SAFETY:` comment.
`platform/android/src/lib.rs` and `src/engine.rs` are the only Agent E files
with `unsafe`; `apps/android` Kotlin has none.

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| E1 | `platform/android/src/engine.rs` `open_model` | `slice::from_raw_parts(ptr, len)` turning the `Box<[u8]>` model bytes into `&'static [u8]` | Agent E | `bytes` is a heap allocation owned by the returned `ModelHandle` (its last field, dropped last); the buffer is never mutated or resized and moving the `Box` does not move the heap allocation. The `Model`/`Gguf` views borrow the same bytes and the `Gguf` is dropped before returning; `ModelHandle` is only freed via `nativeFreeModel` after all users/sessions release it. `len` is the exact `Box` length. |
| E2 | `platform/android/src/engine.rs` `create_session` | `&*(&model.model as *const Model<'static>)` extending the model borrow to `'static` for `Session<'static,'static>` | Agent E | `model` is an `Arc<ModelHandle>`; the `ModelHandle` lives in the Arc's heap allocation and is never moved or mutated while any Arc exists. The returned `SessionHandle` stores a clone of that Arc and declares `state` (holding `Session`) before `model`, so the `Session` is always dropped before the last Arc; if the JNI model handle is freed early, outstanding sessions keep the Arc alive. |
| E3 | `platform/android/src/lib.rs` `with_model` | `&*(handle as *const Arc<ModelHandle>)` | Agent E | `handle` is checked non-zero and is an opaque pointer created by `Box::into_raw(Box::new(Arc::new(ModelHandle)))` in `nativeOpenModel`; Kotlin frees it exactly once via `nativeFreeModel` after use. Borrow does not escape the callback closure. |
| E4 | `platform/android/src/lib.rs` `with_session` | `&*(handle as *const SessionHandle)` | Agent E | `handle` is checked non-zero and came from `Box::into_raw(Box::new(SessionHandle))` in `nativeCreateSession`; Kotlin frees it once via `nativeFreeSession` only after generation is cancelled/joined. `nativeCancel` only writes the session's `AtomicBool` and may run concurrently with generation; other access is serialized by the session mutex and Kotlin ownership. |
| E5 | `platform/android/src/lib.rs` `nativeFreeModel` | `Box::from_raw(handle as *mut Arc<ModelHandle>)` | Agent E | Pointer came from `Box::into_raw` in `nativeOpenModel`; `0` is a no-op and Kotlin calls free exactly once. Dropping the `Arc` keeps the model alive if any `SessionHandle` still holds a clone. |
| E6 | `platform/android/src/lib.rs` `nativeFreeSession` | `Box::from_raw(handle as *mut SessionHandle)` | Agent E | Pointer came from `Box::into_raw` in `nativeCreateSession`; `0` is a no-op and Kotlin calls free exactly once after the generation/benchmark jobs using it are joined. Dropping `SessionHandle` drops `state` (including `ThreadPool` join) before the model `Arc`. |
| E7 | `platform/android/src/engine.rs` `create_session` | `&*(&*backend as *const BackendImpl)` and `&*(&*pool as *const ThreadPool)` extending Box-backed borrows to `'static` for the stored `Conversation` | Agent G | `backend` and `_pool` are Box allocations owned by the returned `SessionState` and are never moved or reallocated while it exists; `SessionState` declares `conversation` before `backend`/`_pool`, so the `Conversation` holding these trait-object references is dropped before either Box, and access is serialized by the `SessionHandle::state` mutex. |


## Phase 15 — kernel stack guard and alioth stage-2 diagnostics

| Location | Operation | Owner | Justification |
|--|--|--|--|
| `kernel/src/stack_guard.rs` `paint`/`report` | `write_volatile`/`read_volatile` of the first `u64` of each 256 KiB `.stacks` slot | Phase 15 | Address derived from linker symbols `__stacks_start`/`__stacks_end`; slot count × size asserted against the linker layout; written on core 0 before secondaries start; the word is only reached by a core's own stack on overflow. Detected the 64 KiB core-0 overflow that corrupted `.bss`. |
| `platform/alioth/src/stage1.rs` `status` | `slice::from_raw_parts_mut(CONT_SPLASH_BASE, FB_FRAME_BYTES)` | Phase 15 | Same bounded continuous-splash range as `paint_framebuffer` (bounds asserted); valid with the MMU off (Device) and under the stage-2 identity Normal-NC framebuffer mapping; single core at that point. |
| `platform/alioth/src/usb/dwc3.rs` `qscratch_read`/`qscratch_write` | volatile 32-bit MMIO at `0xa600000 + 0xf8800 + off` | Phase 16 | Offset bounded by `QSCRATCH_SIZE` (asserted); inside the `ssusb@a600000` 1 MiB window mapped Device-nGnRE; only `HS_PHY_CTRL`/`SS_PHY_CTRL` are written (VBUS/session-valid override bits). |
| `platform/alioth/src/uart.rs` `RAMOOPS_SINK` (`static mut`) | exclusive access under the `RAMOOPS_LOCK` try-lock | Phase 16 | Opt-in `bmllm.ramoops=1`; set once after `mmu::init`; nested writers (IRQ) skip instead of deadlocking. |
| `platform/alioth/src/boot.rs` `RamoopsLog::new` (stage 2) | ramoops console zone `0xb0000000`, Normal-WB, cleaned to PoC per write | Phase 16 | Reserved/excluded from heap; `open_fresh` discards the previous record only when `bmllm.ramoops=1` is requested. |
| `platform/alioth/src/usb/mod.rs` `smmu_read` | volatile 32-bit reads of apps SMMU global space `0x15000000 + off` (< 4 KiB) | Phase 16 | Opt-in `bmllm.smmu=dump`; read-only (sCR0, IDR0, sGFSR, SMR/S2CR); Device-nGnRE default map. |
| `platform/alioth/src/usb/mod.rs` `smmu_write` / `smmu_usb_bypass` | volatile 32-bit writes to the apps SMMU (`0x15000000`, < 1 MiB) | Phase 16 | Opt-in `bmllm.smmu=usb-bypass`; writes only a free SMR, its S2CR, and the highest unreferenced context bank with SCTLR.M=0 (CBAR/CBA2R/SCTLR); identity path for USB SID 0. |
| `platform/alioth/src/platform.rs` `reboot` | one volatile 32-bit write of 0x77665500 to IMEM `restart_reason` 0x146bf65c | Phase 16 | Only on the host's `reboot bootloader` serial command; address from the alioth DT `qcom,msm-imem-restart_reason`; followed by PSCI SYSTEM_RESET. |
| `platform/alioth/src/failsafe.rs` `wdt_write` | volatile 32-bit writes to APSS WDT `0x17c10000` (RST/EN/BARK/BITE) | Phase 16 | Opt-in `bmllm.wdt=on`; bark 11 s / bite 13 s at 32.768 kHz, petted from the 100 Hz timer tick; a bite resets the SoC (the intended failsafe). |
| `platform/alioth/src/failsafe.rs` `PSCI` (`static mut`) | written once in `configure` before `PSCI_SET` (Release) | Phase 16 | Read only after `PSCI_SET` (Acquire); used for SYSTEM_RESET from panic/exception/deadline paths. |
| `kernel/src/main.rs` `test-hang` drill | `msr daifset, #2` | Phase 16 | Only with `bmllm.mode=test-hang`; deliberately masks IRQs so only the hardware watchdog can recover. |
| `platform/alioth/src/cpufreq.rs` `read32` / `write_perf_state` | volatile 32-bit MMIO in EPSS domains `0x18591000/2000/3000` | Phase 16 | Reads ENABLE/DOMAIN_STATE/FREQ_LUT/PERF_STATE; writes PERF_STATE only with `bmllm.cpufreq=max|<idx>`, index bounded to the domain's valid LUT rows; EPSS sequences voltage and LMh itself. |
| `platform/alioth/src/cpufreq.rs` `THERMAL` (`static mut`) | written once in `configure` before `ACTIVE` (Release) | Phase 16 | TSENS0 handle read by the timer-tick thermal guard. |
| `platform/qemu-virt/src/uart.rs` `read_byte` | volatile PL011 FR/DR reads | chat mode | DR is read only when FR.RXFE is clear (one byte popped per call); used by `bmllm.mode=chat` console input. |
| `platform/qemu-virt/src/worker.rs` `run_chunked` / `ChunkBase` | disjoint `from_raw_parts_mut` sub-slices handed to pool tasks | Phase 16 | Each index runs exactly once; `n * chunk_len <= len`; the `&mut` borrow outlives `run`. Makes pooled attention parallel on bare metal. |
| `platform/qemu-virt/src/worker.rs` `handoff_main` / `HANDOFF` | stack descriptor published to another core | Phase 16 | The publishing core never returns (enters the worker loop), so the descriptor and closure outlive the target core's use. |
| `kernel/src/main.rs` `PlatformPtr` (`unsafe impl Sync`) | `&mut KernelPlatform` used by the main-program core | Phase 16 | Pointee on core 0's never-returning frame; exactly one core runs the main closure. |
| `backends/aarch64/src/neon.rs` `ld_u8x16` / `ld_f32x4` / `ld_u16x4` / `st_f32x4` / `st_s8x16` | inline-asm LD1/ST1 | Phase 16 | Same bounds contracts as the `vld1q_*`/`vst1q_*` they replace (callers guarantee readable/writable lanes, element alignment). Emitted explicitly because `+strict-align` (bare-metal target) made LLVM split them into byte accesses. |

## Phase 17 Agent B — virtio-blk (`platform/qemu-virt/src/virtio_blk.rs`)

Every `unsafe` block carries an adjacent `// SAFETY:` comment. MMIO register
facts come from VIRTIO 1.2 §4.2/§5.2 (see `docs/provenance.md`); DMA buffers
are private fields carved by `DmaBlkMemory::from_block` from one 16-byte
aligned identity-mapped block, with length and alignment validated before
use.

| # | Item / block | Operation | Invariant / bounds |
|---|---|---|---|
| B17-1 | `Mmio::read32` | volatile `u32` read at `base + off` | Caller supplies a live identity-mapped virtio-mmio window and one of the fixed 4-byte-aligned register offsets in this file. |
| B17-2 | `Mmio::write32` | volatile `u32` write at `base + off` | Same window/offset contract; writes only documented transport registers (status, feature select/values, queue select/num/ready/notify/address halves, interrupt ack). |
| B17-3 | `Mmio::write64` | two adjacent `write32` writes | Pair is a 64-bit queue address register at `0x080`, `0x090` or `0x0a0`; value comes from the validated DMA slices. |
| B17-4 | `VirtioBlk::probe` | reads `REG_MAGIC`, `REG_VERSION`, `REG_DEVICE_ID` for each DTB `virtio,mmio` base | Every base came from `find_virtio_mmio` on the platform's validated DTB; only fixed aligned probe registers are read; non-block/mismatched slots are skipped. |
| B17-5 | `VirtioBlk::new` probe reads | reads magic/version/device id | Same live-window contract as `new`; rejects non-block or legacy transports before any register write. |
| B17-6 | `VirtioBlk::new` status/feature block | reset/status writes, feature select/read/write | Live v2 virtio-mmio window for device id 2; writes only VIRTIO 1.x status bits, `VIRTIO_F_VERSION_1` high feature bit, and optional RO/FLUSH bits the device offered. |
| B17-7 | `VirtioBlk::new` features-ok poll | status reads bounded by a monotonic-clock deadline (`POLL_TIMEOUT_NS = 5 s`) | Live window; loop exits on FEATURES_OK, FAILED or the timer deadline; no side effects. |
| B17-8 | `VirtioBlk::new` queue setup/config block | queue select/num/ready, 64-bit desc/avail/used addresses, status DRIVER_OK, config capacity reads | Queue 0 only after `QUEUE_NUM_MAX >= 8`; addresses are the three validated DMA regions (`from_block` aligned/length checked); config reads are the two aligned 32-bit halves at `0x100`. |
| B17-9 | `VirtioBlk::req_byte` | volatile status byte read | `offset < req.len()` checked; called only after the used-ring entry for the request was observed. |
| B17-10 | `VirtioBlk::used_index` | volatile `u16` read at used ring offset 2 | `used` region is at least 4 bytes, 4-byte aligned, privately carved from the validated DMA block. |
| B17-11 | `VirtioBlk::submit` avail slot write | volatile `u16` write at `avail + 4 + 2*slot` | `slot = avail_idx % 8 < QUEUE_SIZE`; avail ring is `>= 4 + 2*qsize = 20` bytes, 2-byte aligned, private DMA. |
| B17-12 | `VirtioBlk::submit` avail index write | volatile `u16` write at `avail + 2` after `SeqCst` fence | Same >=20-byte avail ring; descriptor table and ring entry were written before the index publication fence. |
| B17-13 | `VirtioBlk::submit` queue notify | volatile `u32` write `REG_QUEUE_NOTIFY = 0` | Live window; queue 0 is configured and DRIVER_OK status set, after the avail-index fence. |
| B17-14 | `VirtioBlk::submit` used ring read | volatile `u32` id/len at `used + 4 + 8*slot` | `slot = last_used % 8 < QUEUE_SIZE`; used ring is `>= 4 + 8*qsize = 68` bytes, 4-byte aligned; read only after the used index changed past `last_used` with `SeqCst` fence. |
| B17-15 | `VirtioBlk::submit` interrupt ack | volatile `u32` write `REG_INTERRUPT_ACK = u32::MAX` | Live window; acknowledges queue interrupts after completing a polled request. |
| B17-20 | `VirtioBlk::submit` timeout reset (`reset_device`) | `REG_STATUS = 0` write, then status reads bounded by `RESET_TIMEOUT_NS = 1 s` | Live window and documented VIRTIO 1.2 3.1.1 device reset; confirms status reads 0 before the driver reports quiescent so the caller may free DMA. |

No other `unsafe` exists in `crates/fs-fat32` or `tools/mkdisk` (host tool is
safe std Rust).

### Phase 17 Agent B — kernel disk self-test (`kernel/src/disk_mode.rs`)

| # | Item / block | Operation | Invariant / bounds |
|---|---|---|---|
| B17-16 | `run_inner` DMA allocation | `alloc_zeroed(Layout::from_size_align(DmaBlkMemory::REQUIRED_BYTES, 4096))` | Size is the compile-time 8192-byte DMA requirement; alignment is a valid power of two; pointer checked non-null before use. |
| B17-17 | `run_inner` DMA slice | `slice::from_raw_parts_mut(ptr, DmaBlkMemory::REQUIRED_BYTES)` | Pointer came from the fresh zeroed allocation above and is exclusively owned; length equals the allocated size; slice is only used to build `DmaBlkMemory` and freed after the driver is dropped. |
| B17-18 | `run_inner` error-path `dealloc` (DMA validation, probe failure, mount failure) | `dealloc(ptr, layout)` | Each path runs only after the `DmaBlkMemory`/`VirtioBlk`/`Fat32` that borrowed the block was dropped by the failed call, so no live references remain; same pointer/layout as allocation. |
| B17-19 | `run_inner` normal `dealloc` after `store.into_device()` | `dealloc(ptr, layout)` | `into_device` returns the `VirtioBlk`, which is dropped at the end of the statement (ending the DMA slice borrows); only then is the original allocation freed with its original layout. |

### Phase 17 Agent A — UFS read-only probe (`drivers/sm8250/src/ufs_probe.rs`)

The probe is opt-in through the exact `bmllm.ufs=probe` token and performs no
writes, DMA or retries. Register offsets are JESD223 UFSHCI facts recorded in
`docs/provenance.md` (`CAP` 0x00, `VER` 0x08, `HCS` 0x30, `HCE` 0x34).

| # | Item / block | Operation | Owner | Invariant / bounds |
|---|---|---|---|---|
| A119 | `ufs_probe::snapshot` local `read` closure | four aligned volatile `u32` reads at `0x01d8_4000 + {0x00,0x08,0x30,0x34}` | Agent A | Caller contract: on alioth with the vendor UFSHCI window mapped as Device memory and an owner-approved opt-in; the four offsets are aligned 32-bit registers inside the 0x3000-byte window, and no write/DMA/retry path exists. Physical execution remains BLOCKED. |
| A120 | `platform/alioth/src/boot.rs` `ufs_probe::snapshot()` call | calls the unsafe read-only snapshot when `bmllm.ufs=probe` is present | Agent A | Reached only from stage 2 after `mmu::init` mapped the low UFSHCI window Device-nGnRE and after `requested()` matched the exact token; result is only printed. |

## Phase 20

Added by Phase 20 (audit finding P20-A-01). All blocks have an
adjacent `// SAFETY:` comment. Line numbers are at commit 972dadb.

| # | Item / block | Operation | Invariant / bounds |
|---|---|---|---|
| P20-U01 | `backends/aarch64/src/lib.rs` `Aarch64::matvec` → `neon::matvec_q4_0x4_sdot` | NEON/SDOT Q4_0x4 matvec | Called only when `neon && dotprod`; `out.len() == rows.len()`, `rows.end <= w.rows()`, `x.len() == cols`, `xq.len() == cols/32*34`; `WeightMatrix::new` checked `rows*row_bytes == data.len()`. |
| P20-U02 | `backends/aarch64/src/lib.rs` `matmul` → `neon::matmul_q4_0x4_sdot` | NEON/SDOT Q4_0x4 matmul | Same gates; `out.len() == tokens*row_count`, `x.len() == tokens*cols`, `xq.len() == tokens*cols/32*34`. |
| P20-U03 | `backends/aarch64/src/lib.rs` `attention_head_f16` → `neon::attention_head_f16_fp16` | FP16 attention head | `neon && fp16`; `q.len() == out.len() == head_dim`, `k.len() == v.len() == kv_len*head_dim`, `scores.len() >= kv_len`. |
| P20-U04 | `backends/aarch64/src/lib.rs` `attention_head_q8` → `neon::attention_head_q8` | Q8_0 KV attention head | `neon`; `head_dim % 32 == 0`, rows of `head_dim/32*34` bytes, same length checks. |
| P20-U05 | `neon::attention_head_f16_fp16` body | pointer loads/stores over q/k/v/out | Loads bounded by `d+8 <= head_dim` / `d+4 <= head_dim` / `t < kv_len`; tails use slice indexing. |
| P20-U06 | `neon::attention_head_q8` body | 16-byte loads in 34-byte blocks | `qs_off ∈ {0,16}`, block slices checked by slicing. |
| P20-U07 | `neon` `sdot_lane!` asm | register-only `sdot` | Callers are `#[target_feature(enable = "neon,dotprod")]`. |
| P20-U08 | `neon::load_q4x4_block` asm `ldr d` + 4×16-byte loads | reads one 72-byte group block | Caller passes a complete in-bounds group (`b < nb`, `r+4 <= rows/4*4`); unaligned access relies on Normal memory / SCTLR_EL1.A clear (P20-A-05). |
| P20-U09 | `neon::group_sum_q4x4` | register-only | `neon,dotprod` target feature. |
| P20-U10 | `neon::q4x4_row` | tail-row gather + SDOT | `q4_0_block(r,b)` bounds-checked; `tokens <= MATMUL_BATCH` at both private call sites (`debug_assert!` only). |
| P20-U11 | `neon::matvec_q4_0x4_sdot` | group/tail loops, `st_f32x4` | Group path only when `r % 4 == 0`, `r+4 <= full`, `idx+4 <= out.len()`. |
| P20-U12 | `neon::matmul_q4_0x4_sdot` | tiled group/tail loops | `tile <= MATMUL_BATCH`; writes at `(t0+t)*row_count+idx` with `idx+4 <= row_count`, `t0+t < tokens`. |
| P20-U13 | `platform/android/src/npu/ounpu_ffi.rs` (feature `npu`, Android only) | `dlopen`/`dlsym`/`dlclose`, 12 transmuted C ABI v1 function pointers, tensor create/copy/execute/destroy | Null checks on every handle/symbol; `size_of` check before each transmute; compile-time layout asserts for `OunpuRuntimeOptions` (32 B) and `OunpuOperation` (96 B); runtime destroyed before libraries close; error messages capped at 16 KiB (P20-A-03); zero handles on success rejected (P20-A-04). Never linked into bare metal (contract 11). |
| P20-U14 | `crates/tui/src/model_host.rs` `pub unsafe fn ModelSlot::with_owner` and its kernel caller `kernel/src/tui_mode.rs` | ties engine/bench borrows to a heap-pinned owner | Field order drops engine, bench, then owner; owner is `Box<PinnedModel>` whose `model` drops before `bytes`; no accessor moves a box out. |
| P20-U15 | `platform/qemu-virt/src/heap.rs` `free_summary` `read_link` | reads free-list next pointers | Called only under the heap spinlock via `with_state`; chunks are 16-byte aligned, ≥ 16 B, written by `small_free`. |
| P27-U1 | `kernel/src/gpu_mode.rs` `Owned`, `loaded`, `unload`, the slice `pin` in `load_into`; its callers in `kernel/src/tui_mode.rs` | lets the GPU's model be freed | The bytes are in `Kept`, never resized, last field of `GpuModel`, so dropped after model, backend and GGUF. The box is made with `Box::into_raw` and taken back once, by `unload`, which refuses while an `InUse` exists. The TUI's slot owns an `InUse` that is dropped after engine and benchmark runner; the App drops the slot before it selects. The console modes never call `unload`. |
| P27-U2 | `platform/alioth/src/usb/mod.rs` `NET_RX`, `NET_TX`; `usb/dwc3.rs` `dma_read_bytes`, `dma_write_bytes` in words | frame queues of the USB network card; faster copies of uncached memory | The statics are borrowed once, in the boot-time `init`, and only the driver has them, behind its lock. Word accesses only where the offset is a multiple of 8 in a pool that starts on a page; the same bounds as the byte accesses. |
| P20-U16 | test-only `GlobalAlloc` wrappers: `crates/exec-graph/tests/zero_alloc.rs`, `crates/inference-core/tests/qwen35_zero_alloc.rs`, `crates/paged-weights/tests/alloc.rs`, `crates/tokenizer/tests/alloc_bounds.rs` | forward to `System` | Unchanged layout/pointer/size forwarded; only atomics updated or null injected. |

## Phase 21 Q3 — `backend-aarch64` K-quant kernels

Added by Phase 21 Q3 in `backends/aarch64/src/{lib.rs,neon.rs}`. All blocks
carry adjacent `// SAFETY:` comments; runtime dispatch checks `features.neon`
(or `neon && dotprod` for the SDOT K kernels) after validating shapes.

| # | Item / block | Operation | Invariant / bounds |
|---|---|---|---|
| Q3-U1 | `lib.rs` `Aarch64::matvec` K arm | Dispatches `neon::matvec_q{4,5,6}_k` when `neon && dotprod`, scalar fallback otherwise | `out.len() == rows.len()`, `rows.end <= w.rows()`, `x.f32.len() == w.cols()` checked before dispatch; `x.q8_k` required and asserted `== cols/256*292`; per-type block bytes validated by `WeightMatrix::new`. |
| Q3-U2 | `lib.rs` free `matmul` K arm | Dispatches `neon::matmul_q{4,5,6}_k` when `neon && dotprod`, scalar fallback otherwise | `out.len() == tokens*rows.len()`, `rows.end <= w.rows()`, `x.len() == tokens*cols`, `xq_k == tokens*cols/256*292` validated before dispatch; `tokens == 1` routes to safe `matvec`; empty output returns early. |
| Q3-U3 | `lib.rs` `quantize_row_q8_k` | Dispatches NEON quantizer when `neon`, scalar otherwise | `x.len() % 256 == 0` and `out.len() == x.len()/256*292` asserted before dispatch. |
| Q3-U4 | `neon.rs` K block helpers: `load_f32_le` asm `ldr w`, `decode_qk_scales`, `q8k_bsum_pairs`/`q8k_bsum_pair_vecs`, `extract_q4_both`/`load_q4_subblock`, `unpack_q5k_chunk`, `unpack_q6k_group{,_u}`, `ld_u32` asm `ldr w`, `ld_f16_scale` asm `ldr h`/`fcvt`, `hsum4`, `pair_sdot`, `sdot_nibbles4`, `nearest_int127`, `i32x4_from` | Unaligned scalar/NEON loads, mask/shift unpack, register-only SDOT/vector construction | Pointer helpers only called at validated block offsets: Q4_K/Q5_K/Q6_K blocks are 144/176/210 bytes (`decode_qk_scales` reads 12 scale bytes at `+4`; Q4_K `qs` at `+16`, Q5_K `qh` at `+16` / `qs` at `+48`, Q6_K `ql`/`qh`/scales at `+0/+128/+192`, `d` at `+208`); activation Q8_K blocks are 292 bytes (`d` at `+0`, `qs` at `+4..260`, `bsums` at `+260..292`). `sdot` and `pair_sdot` are compiled only under `neon,dotprod`; unaligned loads rely on Normal memory / `SCTLR.A` clear as for existing `load_scale`. |
| Q3-U5 | `neon.rs` `matvec_q5_k` | Four-row grouped block pointers, SDOT sums, bias/scales, `st_f32x4` output | Require `neon,dotprod`; callers validated row/activation lengths. `while idx + 4 <= out.len()` guarantees rows `rows.start+idx..+3` exist (`rows.start+idx+3 < rows.end <= w.rows()`); block loop `b < nb = cols/256`, chunk offsets stay inside each 176-byte block and 292-byte activation block; `st_f32x4` writes exactly `idx..idx+4` inside `out`; remainder rows use scalar canonical `dot_row` on safe `w.row`. |
| P22-U5 | `neon.rs` `matvec_q4_k`/`dot_row_q4_k_sdot`, `matvec_q6_k`/`dot_row_q6_k_sdot` | One row pointer from safe `w.row(r)`, block loads, SDOT sums, scalar f32 result stored through a safe `&mut f32` | Require `neon,dotprod`; callers validated row/activation lengths. `b < nb = cols/256`; Q4_K reads `+0..4`, `+4..16`, `+16..144` of the 144-byte block, Q6_K reads `+0..128`, `+128..192`, `+192..208`, `+208..210` of the 210-byte block; activation reads `+0..4`, `+4..260`, `+260..292` of the 292-byte block. No pointer writes. |
| Q3-U6 | `neon.rs` `matmul_q4_k`, `matmul_q5_k`, `matmul_q6_k` | Four-token/four-row (Q4_K) and four-token (Q5_K/Q6_K) tiles over validated row/activation block pointers, SDOT sums, output stores | Require `neon,dotprod`; callers validated shapes. `t0+4 <= tokens` bounds token pointers `(t0+t)*qrow+b*292`; Q4_K `idx+4 <= row_count` bounds four row pointers and each `st_f32x4(out_p.add((t0+t)*row_count+idx))` writes four contiguous rows within `tokens*row_count`; Q5_K/Q6_K `idx < row_count` writes one output per token/row; row/token tails use scalar canonical kernels. |
| Q3-U7 | `neon.rs` `quantize_row_q8_k` | NEON loads from 256-element f32 chunks, magic-add/round/narrow, 16-byte `st_s8x16` stores to 292-byte output block, bsum scalar-byte stores | Iterates `chunks_exact(256)` / `chunks_exact_mut(292)`; `xp.add(g*16+{0,4,8,12})` reads within the 256 f32 chunk; `st_s8x16` at `ob+4+g*16` writes 16 bytes for `g<16` inside `qs` (`4..260`), bsum bytes at `260+2g` inside `ob` (`260..292`); zero blocks `ob.fill(0)`. Non-finite/overflowing blocks delegate to `backend_scalar::quantize_row_q8_k(xb, ob)` on the same valid slices; no pointer escapes the chunk. |

## Phase 21 memory clock request and memory probe

| ID | Item | Operation | Why it is sound |
|---|---|---|---|
| MC-U1 | `platform/alioth/src/memclk.rs` `request` | RSC version read, cmd-db byte reads, one active TCS | Same windows as the touch rail votes; cmd-db offsets are bounds-checked by `cmd_db_bcm`; `send_active` refuses a TCS in use; called once from the boot core, opt-in. |
| MC-U2 | `backends/aarch64/src/probe.rs` `stream_read` | `ld1` asm over a slice | Reads exactly `len / 128 * 128` bytes of the slice; v0-v7 declared clobbered. |
| MC-U3 | `backends/aarch64/src/probe.rs` `mem_probe` | views `[u64]` as bytes | Same allocation and length, shared borrow, every bit pattern valid. |
| MC-U4 | `platform/alioth/src/cpufreq.rs` `on_tick` ramp state | `&mut` to a `static mut` | Only the boot core's timer tick reaches it and the tick does not nest; other cores only set an atomic restart flag. |

## Phase 22

| ID | Item | Operation | Why it is sound |
|---|---|---|---|
| P22-U1 | `crates/qcom-ipc/src/dma.rs` (crate not in the public snapshot) `unregister`, `cpu_slice`, `cpu_slice_mut` | slices rebuilt from a stored pointer and length | Both came from the `&'static mut [u8]` moved into `register`, so the table is the only owner. Slices are given only in the `CpuOwned` state, tied to the table's borrow; `unregister` empties the slot first. The crate is otherwise `deny(unsafe_code)`. |
| P22-U2 | `backends/aarch64/src/neon.rs` `attention_head_batch`, `attention_head_batch_n` | NEON loads and stores over K/V, scores and outputs of up to four tokens | Lengths are the documented contract of the function and are checked by the safe wrapper in `lib.rs` before the call; bit-identical to the single-token kernel (`attention_batch_parity`). |
| P22-U3 | `crates/inference-core/src/lib.rs` `as_atomic_bits` | `&mut [f32]` viewed as `&[AtomicU32]` | See the row in the Agent D section. |
| P22-U5 | `backends/aarch64/src/neon.rs` `transpose_rows4`, `sdot_lane`, `unpack_q4_k_block4`, `unpack_q6_k_block4`, 16-token tiles of `matmul_q4_k` and `matmul_q6_k` | NEON loads from validated rows and activations, stores into a 1024-byte stack buffer, one register-only `sdot` by element | Offsets are bounded by the block and buffer sizes (largest store ends at 1024); row, activation and output lengths are checked by the safe wrapper. i32 sums stay below 4e8. Bit-identical to scalar, including extreme values (`kquant_matmul_extreme_bit_identical_to_scalar`). |
| P22-U4 | `crates/inference-core/tests/accelerator_quarantine.rs` `CountingAlloc` | test-only `GlobalAlloc` | Forwards every call unchanged to `System` and counts. |

No unsafe code was added for the transport state machine, the quarantine depot,
the governor, backend provenance or the prepared-region adapters.

## Phase 26: `crates/kgsl` (used by `tools/kgsl-run` and `bmllm --gpu` on Android)

| ID | Item | Operation | Why it is sound |
|---|---|---|---|
| P26-KR1 | `crates/kgsl/src/device.rs` `call`, `extern` block | `ioctl` with a `#[repr(C)]` argument | The request encodes `size_of::<T>()`; each struct size is checked at compile time; pointed-to data outlives the call. |
| P26-KR2 | `crates/kgsl/src/device.rs` `Bo::new` | `mmap` of a KGSL object | The kernel picks the address; failure is checked; the mapping is unmapped only by P26-KR6. |
| P26-KR3 | `crates/kgsl/src/device.rs` `Bo::words`, `Bo::copy_out`, `Bo::atomic` | slice over, bulk copy from, and atomic poll of, the mapping | Bounds are asserted; `&mut self` makes the slice unique; the slice and the copy are used only while no submission runs (`Device` refuses otherwise), after cache flush and either uncached or I/O-coherent memory; during a submission the CPU only loads the marker word atomically. |
| P26-KR4 | `crates/kgsl/src/device.rs` `Device::open` | volatile read of the device info the kernel wrote | A live local of the right type. |
| P26-KR5 | `crates/kgsl/src/device.rs` `unsafe impl Send for Bo` | a raw pointer moved between threads | The mapping is process-wide and unmapped only by P26-KR6, which needs `&mut Device`; writes go through `&mut Device`. |
| P26-KR6 | `crates/kgsl/src/device.rs` `Device::free` | `munmap` of a buffer's mapping before the free ioctl | Refused while a submission may run; the exact mapping of `Bo::new`; `&mut self` means no slice of it is borrowed; the `Bo` is emptied so no access follows. |
| P26-GM1 | `platform/hosted/src/gpu.rs` `Mapping::new`, `drop`, `extern` block | `mmap`/`munmap` of the model file (`--gpu` only) | The kernel picks the address; failure is checked; unmapped only on drop. |
| P26-GM2 | `platform/hosted/src/gpu.rs` `Mapping::deref`, `deref_mut` | slices over the mapping | Length is the mapped length; private writable mapping, `&mut self` for the mutable slice; the file must not change while mapped. |
| P26-GM3 | `platform/hosted/src/gpu.rs` `drop_pages` | `madvise(MADV_DONTNEED)` | Only whole pages inside an unwritten file mapping (the slice is checked to lie in it): the next access reads the same bytes. |
| P26-AF1 | `platform/hosted/src/affinity.rs` `set_mask`, `extern` block | `sched_setaffinity` on the calling thread | The bionic/glibc declaration; a live 128-byte, 8-aligned mask whose size is passed; the call only reads it. |
| EP5-IO1 | `platform/hosted/src/disk_io.rs` `bypass_cache`, `extern` block | `fcntl(F_NOCACHE)` on macOS | The variadic declaration of `<fcntl.h>`; the borrowed `File` keeps the descriptor open; one `int` argument. |
| EP5-IO2 | `platform/hosted/src/disk_io.rs` `disk_bytes`, `extern` block | `proc_pid_rusage`, flavor 2, on macOS | Fills a live 160-byte `repr(C)` struct laid out as `rusage_info_v2`; the pointer is not kept. |

## Phase 26E review of the Phase 24 and 25 additions

These were merged without a review record and reviewed afterwards, on the
merged code: bounds, alignment, aliasing, asm operands and options, and the
safe callers. No out-of-bounds, alignment or asm-operand fault was found. Two
safe APIs did not enforce what their unsafe code needs (R26-G1, R26-G2); see
below for what has since been closed. `drivers/sm8250/src/geni_spi.rs` was not reviewed.

| ID | Item | Operation | Why it is sound |
|---|---|---|---|
| R26-U1 | `backends/aarch64/src/neon.rs` `ld_u8x8`, `ld_u16`, `ld_u32` reads in `decode_qk_scales`, `q8k_bsum_pairs`; F16, F32 tail and Q8_0 scale reads | `LD1 .8b`, `LDRH`, `LDR` asm (`pure, readonly, nostack`) replacing byte loads | Same bytes as before: two per f16 (`off + 2 <= row.len()`), four per f32 tail, 12 scale bytes, `o + 4 <= 292`. Unaligned `LDRH`/`LDR` need Normal memory with SCTLR.A clear, as `ld_u32` already did. |
| R26-U2 | `neon.rs` `dot_neon`, `load_f16x4`, `drive!`; `pub(crate)` on existing loads and stores | Register-only NEON; four halves from a local array; row/token tiling over kernel pointers | `load_f16x4` reads inside `[u16; 4]`. `drive!` asserts `xq` and `out` lengths, takes pointers only from checked slices (`w.row`, `xq[..]`) and writes `out` by checked index. It must expand inside an `unsafe fn` that guarantees features and weight type. |
| R26-U3 | `backends/aarch64/src/ternary.rs` kernels (`sources`, `scales`, `reduce`, `unpack`, interleaved, tiled, stage) | NEON loads from weight and activation rows | `WeightMatrix::new` fixes the row length (`cols / 256` blocks, `cols` a multiple of 256). Block reads end by byte 54 of a weight block and by byte 260 of a 292-byte activation block. Row and token pointers come from checked slices; `R <= 4`; the tiled kernel takes at most `TILE` tokens. `run_stage` asserts 4 rows and 4 activation rows. |
| R26-U4 | `ternary.rs` `opaque!` and the unpack barrier | Comment-only asm | `opaque!`: one `inout(vreg)` operand, `pure, nomem`. The barrier takes the trit buffer's address with `readonly` and is not `pure`, so the stores stay. |
| R26-U5 | `backends/aarch64/src/kquant_low.rs` `by_lane`, `q3_scales`, `q3_weight`, Q3_K and Q2_K kernels | NEON loads; `ST1` into local arrays | Q3_K block reads end by 110, Q2_K by 84, activation reads by 292. `q3_scales` writes 32 bytes of `[u32; 8]`; the lane stores write 8 f32 of `[f32; 8]`, f32 aligned. Entered through `drive!` (R26-U2). |
| R26-U6 | `backends/aarch64/src/lib.rs` `low_bit_matmul` and its two callers | Calls the kernels above by `w.ty()` | Under `neon()`; `dotprod()` implies `neon()`. `matvec` and `matmul` assert activation, row and output lengths first. |
| R26-U7 | `backends/aarch64/src/tq1_bench.rs` `matmul`, `stage`, `q3k`, `run_q3k`, `run` | `unsafe fn` wrappers around the kernels | Build the matrix with the right type from an exactly sized slice; slices are length-checked. A token count large enough to wrap the length products ends in a slice panic, not an out-of-bounds access. `dotprod` is the caller's contract (R26-G1). |
| R26-U8 | `backends/aarch64/src/tests.rs` `TQ1_0` parity calls | Test-only kernel calls | `dotprod` cases are skipped unless detected. |
| R26-U9 | `kernel/src/perf_probe.rs` `pmu_start`, `pmu_read` | `MSR`/`MRS` of the PMU, `ISB` | EL1 counter registers of the calling core; no memory operands, so `nomem, nostack` hold. Counter values are measurements only. `run_tq1` passes the detected `dotprod`. |
| R26-U10 | `platform/alioth/src/cpufreq.rs` `GOVERNOR` | `&mut` to a `static mut` in `on_tick` | Only the boot core unmasks IRQs and they do not nest; other code sets the atomic restart flag. |
| R26-U11 | `platform/alioth/src/ufs_dsu.rs` `EXTENTS`, `EXTRA`, `CANDIDATE` | `static mut` extent tables | `find` takes `&mut` to both, only while `FOUND` is `None`. `with_store` takes `&` to `EXTENTS` only after `FOUND` is set, and `count` comes from `map_extents`, which bounds it by the table size. Re-entry is refused (R26-G2). |

Open gaps:

* **R26-G1, closed for `tq1_bench`.** `matmul`, `stage`, `q3k`, `run_q3k` and
  `run` are `unsafe fn`: `dotprod` may be true only on a core that has
  `FEAT_DotProd`. The callers are `kernel/src/perf_probe.rs`, which passes the
  detected value to the boot core and the pool, and the `tq1_bench` example,
  which detects it on the host.
* **R26-G1, still open for `Aarch64::new`.** It is a safe `const fn` that trusts
  a `CpuFeatures`, a plain public struct. A forged `neon`, `dotprod` or `fp16`
  reaches the matching instructions from safe code. It has 86 call sites in 47
  files, tests included, so it is not changed here. Closing it takes one of:
  (a) `Aarch64::new` becomes `unsafe fn` and every call states where the
  features came from; (b) `CpuFeatures` gets private fields, built only by the
  detection code (`platform-hosted`, `platform-qemu-virt`, alioth, Android)
  through an `unsafe` constructor, and tests use that constructor. (b) keeps
  `Aarch64::new` and its callers safe and puts the `unsafe` where detection
  happens.
* **R26-G2, closed.** `ufs_dsu::with_store` takes an `AtomicBool` before it
  makes any reference to its statics and releases it from a drop guard, so a
  nested call returns `Err`. Tested on the host (`ufs_dsu::tests`).

## Added on 2026-12-24 (USB resume and network)

Reviewed by reading each site; no external audit.

| Site | Invariant |
|---|---|
| `platform/alioth/src/usb/dwc3.rs`: 64-bit reads and writes of the DMA pool | Only at offsets that are multiples of 8 in a page-aligned pool; the length is the caller's slice, inside the pool. |
| `platform/alioth/src/usb/mod.rs`: `LOG_BUFFER`, `NET_RX`, `NET_TX` | Borrowed once, by `init`, which has one caller, in `boot.rs`; the driver then owns them and is used under `LOCK`. |

## Added on 2026-12-26 (guest programs)

| Id | Where | What | Why it is sound |
|---|---|---|---|
| SE-U1 | `kernel/src/guest.rs` `factory`, `extern` block (feature `guest` only, off by default) | calls `bmllm_guest_factory`, which the final binary defines | As `bmllm_accelerator_factory`: without the symbol the image does not link, and its signature is that binary's duty; the linker does not check it. |
| SE-U2 | `integrations/browser-kernel/src/variant_bin.rs` | defines the two factories with `#[no_mangle]` | Both have the signatures the kernel declares; their bodies are safe code. |

The crates `agent`, `applang` and `app-host` forbid unsafe code; test files there have a counting `GlobalAlloc` as P20-U16.
