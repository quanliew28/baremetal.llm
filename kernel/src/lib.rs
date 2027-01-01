//! baremetal.llm freestanding AArch64 kernel for QEMU `virt`.
//!
//! The binary starts with a 64-byte Linux arm64 `Image` header, is position
//! independent (self-relocated from `.rela.dyn` at boot) and boots at EL1
//! directly (or drops from EL2 when entered there). `x0` carries the DTB.

#![no_std]

extern crate alloc;

#[macro_use]
mod console;
#[cfg(feature = "alioth")]
mod adsp;
#[cfg(feature = "apps")]
mod apps;
#[cfg(feature = "alioth")]
mod audio;
mod bench_mode;
mod boot_options;
#[cfg(feature = "alioth")]
mod camera;
mod chat_mode;
#[cfg(not(feature = "alioth"))]
mod disk_mode;
mod exceptions;
#[cfg(feature = "alioth")]
mod files;
#[cfg(feature = "alioth-gpu-infer")]
mod gpu_mode;
mod guest;
mod infer;
#[cfg(feature = "alioth-gpu-infer")]
mod membench_mode;
#[cfg(feature = "alioth")]
mod memory_report;
mod model_store;
mod perf_probe;
#[cfg(feature = "alioth")]
mod random;
mod result_sink;
mod selftests;
mod stack_guard;
mod thermal;
mod tui_mode;
#[cfg(feature = "tune")]
mod tune;
#[cfg(feature = "alioth")]
mod voice;
#[cfg(feature = "alioth")]
mod web;
#[cfg(feature = "alioth")]
mod wifi;
#[cfg(feature = "alioth")]
mod wifi_station;
#[cfg(any(feature = "alioth", feature = "ipad-mini4"))]
mod work_mode;

use core::arch::global_asm;

#[cfg(all(feature = "alioth", feature = "embed-model"))]
compile_error!("kernel features `alioth` and `embed-model` are mutually exclusive (the QEMU default is no feature)");

#[cfg(all(
    feature = "ipad-mini4",
    any(feature = "alioth", feature = "embed-model")
))]
compile_error!("kernel feature `ipad-mini4` is a board of its own: no `alioth`, no `embed-model`");

use board::KernelPlatform;
#[cfg(feature = "alioth")]
use platform_alioth as board;
#[cfg(feature = "ipad-mini4")]
use platform_ipad_mini4 as board;
#[cfg(not(any(feature = "alioth", feature = "ipad-mini4")))]
use platform_qemu_virt as board;

#[global_allocator]
static ALLOC: benchmark::alloc_counter::CountingAlloc<board::heap::HeapAllocator> =
    benchmark::alloc_counter::CountingAlloc::new(board::heap::HeapAllocator::new());

use alloc::boxed::Box;

/// Plain-text platform marker embedded in the raw kernel Image (scanned by
/// `tools/alioth-bootimg.sh` and `tools/alioth-run.sh`). Referenced through
/// `black_box` in both entry points so LTO/`--gc-sections` cannot drop it.
#[cfg(feature = "alioth")]
static VARIANT_MARKER: &[u8] = b"BMLLM_VARIANT:alioth\0";
#[cfg(feature = "ipad-mini4")]
static VARIANT_MARKER: &[u8] = b"BMLLM_VARIANT:ipad-mini4\0";
#[cfg(not(any(feature = "alioth", feature = "ipad-mini4")))]
static VARIANT_MARKER: &[u8] = b"BMLLM_VARIANT:qemu-virt\0";

/// OUNPU accelerator factory hook result supplied by the final binary.
///
/// The kernel library declares the `bmllm_accelerator_factory` symbol but
/// never defines it. The default `bmllm-kernel` binary defines it returning
/// `None`; an excluded integration image may define it to return the OUNPU
/// adapter. This keeps the default kernel graph free of OUNPU (C21-2).
pub struct AcceleratorHook {
    /// Backend to attach to a session when the variant wires attachment.
    pub backend: Box<dyn backend_api::AcceleratorBackend>,
    /// Kernel id printed as provenance (the adapter defines
    /// `KERNEL_MATMUL_F32_PREPARED`).
    pub kernel_id: &'static str,
}

/// Result of the link-time accelerator factory symbol.
pub type AcceleratorFactoryResult = Option<AcceleratorHook>;

extern "Rust" {
    fn bmllm_accelerator_factory(
        workers: &'static dyn platform_api::WorkerPool,
    ) -> AcceleratorFactoryResult;
}

/// Calls the link-time accelerator factory supplied by the final binary.
///
/// # Safety
/// The final binary must define `bmllm_accelerator_factory` with the Rust ABI
/// signature declared above. In this kernel that definition is linked into
/// the same image; there is no dynamic loading.
fn accelerator_factory(workers: &'static dyn platform_api::WorkerPool) -> AcceleratorFactoryResult {
    // SAFETY: the symbol is provided by the final binary at link time (the
    // default bin returns None; a variant bin can provide the OUNPU adapter).
    unsafe { bmllm_accelerator_factory(workers) }
}

static ACCELERATOR_WORKER_POOL: board::worker::WorkerPool = board::worker::WorkerPool::new();

fn accelerator_worker_pool() -> &'static dyn platform_api::WorkerPool {
    &ACCELERATOR_WORKER_POOL
}

/// `bmllm.accel=` boot-arg value (`none` default, or `ounpu-f32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelRequest<'a> {
    /// No accelerator requested (absent or `none`).
    None,
    /// OUNPU f32 matmul opt-in (C21-5 tolerance path).
    OunpuF32,
    /// Unknown value; must be refused explicitly, never silently ignored.
    Unknown(&'a str),
}

/// Placement policy for an infer-mode accelerator attach. Defaults to
/// `PlacementPolicy::default()` (`CpuOnly`); the explicit `ounpu-f32` boot
/// opt-in maps to explicit-attached placement so legacy explicit-attach
/// routing is preserved without adding a UI setting.
pub fn infer_placement_policy(bootargs: Option<&str>) -> inference_core::PlacementPolicy {
    match parse_accel_request(bootargs) {
        AccelRequest::OunpuF32 => inference_core::PlacementPolicy::with_modes(
            inference_core::PlacementMode::ExplicitAttached,
            inference_core::PlacementMode::ExplicitAttached,
        ),
        AccelRequest::None | AccelRequest::Unknown(_) => inference_core::PlacementPolicy::default(),
    }
}

/// Parses `bmllm.accel=none|ounpu-f32` from bootargs (first occurrence wins,
/// matching the other `bmllm.*` boot-arg parsers).
pub fn parse_accel_request(bootargs: Option<&str>) -> AccelRequest<'_> {
    let Some(args) = bootargs else {
        return AccelRequest::None;
    };
    let Some(value) = args
        .split_whitespace()
        .find_map(|token| token.strip_prefix("bmllm.accel="))
    else {
        return AccelRequest::None;
    };
    match value {
        "none" => AccelRequest::None,
        "ounpu-f32" => AccelRequest::OunpuF32,
        other => AccelRequest::Unknown(other),
    }
}

/// Typed reason an explicit `bmllm.accel=` request was refused (CPU-only,
/// counted once). Printed as `reason=<as_str>` in `BMLLM: ACCEL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelRefusalReason {
    NoFactory,
    InvalidValue,
    NonF32Model,
    UnsupportedArchitecture,
    UnsupportedModel,
    PlanFailed,
    PreparedSetMismatch,
    AdmissionRefused,
    AttachFailed,
}

impl AccelRefusalReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoFactory => "no-factory",
            Self::InvalidValue => "invalid-value",
            Self::NonF32Model => "non-f32-model",
            Self::UnsupportedArchitecture => "unsupported-architecture",
            Self::UnsupportedModel => "unsupported-model",
            Self::PlanFailed => "plan-failed",
            Self::PreparedSetMismatch => "prepared-set-mismatch",
            Self::AdmissionRefused => "admission-refused",
            Self::AttachFailed => "attach-failed",
        }
    }
}

pub(crate) fn accelerator_factory_hook() -> AcceleratorFactoryResult {
    accelerator_factory(accelerator_worker_pool())
}

/// Logs an explicit, counted CPU-only refusal for `bmllm.accel=` and returns
/// the fallback count to append to the TIMINGS line.
pub(crate) fn log_accel_refusal(requested: &str, reason: AccelRefusalReason) -> u64 {
    println!(
        "BMLLM: ACCEL requested={} status=refused reason={} fallback=cpu accel_fallbacks=1",
        requested,
        reason.as_str()
    );
    1
}

// Secondary entry derives the worker index (0..7) from MPIDR Aff0 on QEMU
// virt; alioth's DTB encodes cores 0..7 as 0x0, 0x100 .. 0x700 (Aff1), so
// shift Aff1 down into the low byte for the alioth build.
const SECONDARY_CORE_ID_SHIFT: u32 = if cfg!(feature = "alioth") { 8 } else { 0 };

// Apple's cores deliver the timer as an FIQ, past any interrupt controller.
// On the other boards an FIQ is a fault.
const FIQ_IS_THE_TICK: u32 = if cfg!(feature = "ipad-mini4") { 1 } else { 0 };

global_asm!(
    r#"
// ---------------------------------------------------------------- image header
.section .text.boot, "ax"
.global _image_start
_image_start:
    b _entry                    // code0: branch over the 64-byte header
    .word 0                     // code1
    .quad 0x80000               // text_offset (QEMU virt: 0x40000000 + 0x80000)
    .quad __image_size          // image_size (effective, incl. .bss/.stacks)
    .quad 0                     // flags: little-endian, 4 KiB granule
    .quad 0                     // res2
    .quad 0                     // res3
    .quad 0                     // res4
    .word 0x644d5241            // magic "ARM\x64" (little-endian 0x644d5241)
    .word 0                     // res5

// ------------------------------------------------------------------ boot entry
.global _entry
_entry:
    mov x19, x0                 // preserve DTB pointer across init
    mrs x0, CurrentEL
    lsr x0, x0, #2
    cmp x0, #2
    b.eq .Ldrop_el2
    cmp x0, #1
    b.eq .Lel1_boot
    b .Lbad_el

.Ldrop_el2:
    mov x0, #0x80000000         // HCR_EL2.RW = 1 (EL1 is AArch64)
    msr hcr_el2, x0
    msr cptr_el2, xzr           // no FP/SIMD traps to EL2
    mov x0, #3                  // CNTHCTL_EL2: allow EL1 timer/counter access
    msr cnthctl_el2, x0
    mov x0, #0x3c5              // SPSR_EL2: EL1h, DAIF masked
    msr spsr_el2, x0
    adr x0, .Lel1_boot
    msr elr_el2, x0
    isb
    eret

.Lel1_boot:
    adrp x0, __stacks_start
    add x0, x0, :lo12:__stacks_start
    add x0, x0, #0x40000        // core 0 stack = stack slot 0 top (256 KiB slots)
    mov sp, x0
    mov x0, #0x300000           // CPACR_EL1.FPEN = 0b11
    msr cpacr_el1, x0
    isb
    msr fpcr, xzr               // deterministic FP/default NaN, no FZ
    msr fpsr, xzr
    adrp x0, __vectors
    add x0, x0, :lo12:__vectors
    msr vbar_el1, x0
    isb

    // Self-relocate relative relocations when loaded away from 0x40080000.
    adr x0, _image_start
    movz x1, #0x4008, lsl #16
    subs x2, x0, x1
    adrp x3, __rela_start
    add x3, x3, :lo12:__rela_start
    adrp x4, __rela_end
    add x4, x4, :lo12:__rela_end
.Lrela_loop:
    cmp x3, x4
    b.hs .Lreloc_done
    ldr x5, [x3, #0]            // r_offset (link address)
    ldr x6, [x3, #8]            // r_info
    ldr x7, [x3, #16]           // r_addend
    add x5, x5, x2              // runtime location
    and x8, x6, #0xffffffff
    cmp x8, #1027               // R_AARCH64_RELATIVE
    b.ne .Lrela_abs
    add x7, x7, x2
    str x7, [x5]
    b .Lrela_next
.Lrela_abs:
    cmp x8, #257                // R_AARCH64_ABS64
    b.ne .Lrela_next
    ldr x9, [x5]
    add x9, x9, x2
    str x9, [x5]
.Lrela_next:
    add x3, x3, #24
    b .Lrela_loop

.Lreloc_done:
    // Clear BSS (8-byte aligned start/end from linker script).
    adrp x0, __bss_start
    add x0, x0, :lo12:__bss_start
    adrp x1, __bss_end
    add x1, x1, :lo12:__bss_end
.Lbss_loop:
    cmp x0, x1
    b.hs .Lbss_done
    str xzr, [x0], #8
    b .Lbss_loop
.Lbss_done:
    dsb ish
    isb
    mov x0, x19                 // x0 = DTB physical address
    bl kernel_main
.Lhalt_forever:
    wfi
    b .Lhalt_forever

.Lbad_el:
    wfi
    b .Lbad_el

// ------------------------------------------------------- secondary core entry
.section .text.secondary, "ax"
.global secondary_entry
secondary_entry:
    mrs x0, CurrentEL
    lsr x0, x0, #2
    cmp x0, #2
    b.ne .Lsec_el1
    mov x0, #0x80000000
    msr hcr_el2, x0
    msr cptr_el2, xzr
    mov x0, #3
    msr cnthctl_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    adr x0, .Lsec_el1
    msr elr_el2, x0
    isb
    eret
.Lsec_el1:
    msr daifset, #0xf
    mrs x0, mpidr_el1
    lsr x0, x0, {secondary_shift}
    and x0, x0, #0xff           // core_id = Aff0 (alioth: Aff1)
    cmp x0, #7
    b.hi .Lsec_bad
    add x1, x0, #1
    lsl x1, x1, #18             // (core_id + 1) * 256 KiB
    adrp x2, __stacks_start
    add x2, x2, :lo12:__stacks_start
    add x2, x2, x1
    mov sp, x2
    mov x2, #0x300000
    msr cpacr_el1, x2
    isb
    msr fpcr, xzr
    msr fpsr, xzr
    adrp x2, __vectors
    add x2, x2, :lo12:__vectors
    msr vbar_el1, x2
    isb
    // Enable the MMU with core 0's regime when the platform published one
    // (alioth: core 0 runs cached, so secondaries must too before touching
    // shared data or atomics). Read with the MMU off: core 0 cleaned it.
    adrp x3, BMLLM_SECONDARY_MMU
    add x3, x3, :lo12:BMLLM_SECONDARY_MMU
    ldr x4, [x3, #24]
    cbz x4, .Lsec_mmu_done
    ldr x5, [x3]
    msr mair_el1, x5
    ldr x5, [x3, #8]
    msr tcr_el1, x5
    ldr x5, [x3, #16]
    msr ttbr0_el1, x5
    dsb ish
    isb
    tlbi vmalle1
    ic iallu
    dsb ish
    isb
    msr sctlr_el1, x4
    isb
.Lsec_mmu_done:
    bl secondary_main
.Lsec_bad:
    wfi
    b .Lsec_bad

// ------------------------------------------------------------------ vectors
.section .text.vectors, "ax"
.balign 2048
.global __vectors
__vectors:
    // Current EL with SP0
    .balign 128
    b .Lvec_sync_full
    .balign 128
    b .Lvec_irq_full
    .balign 128
    b .Lvec_fiq_full
    .balign 128
    b .Lvec_serror_full
    // Current EL with SPx
    .balign 128
    b .Lvec_sync_full
    .balign 128
    b .Lvec_irq
    .balign 128
    .if {fiq_is_the_tick}
    b .Lvec_irq
    .else
    b .Lvec_fiq_full
    .endif
    .balign 128
    b .Lvec_serror_full
    // Lower EL using AArch64
    .balign 128
    b .Lvec_sync_full
    .balign 128
    b .Lvec_irq_full
    .balign 128
    b .Lvec_fiq_full
    .balign 128
    b .Lvec_serror_full
    // Lower EL using AArch32
    .balign 128
    b .Lvec_sync_full
    .balign 128
    b .Lvec_irq_full
    .balign 128
    b .Lvec_fiq_full
    .balign 128
    b .Lvec_serror_full

.section .text.vecstubs, "ax"
.balign 4
.Lvec_sync_full:
.Lvec_fiq_full:
.Lvec_serror_full:
.Lvec_irq_full:
    sub sp, sp, #288
    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30, [sp, #240]
    add x0, sp, #288
    str x0, [sp, #248]
    mrs x0, elr_el1
    str x0, [sp, #256]
    mrs x0, spsr_el1
    str x0, [sp, #264]
    mrs x0, esr_el1
    str x0, [sp, #272]
    mrs x0, far_el1
    str x0, [sp, #280]
    mov x0, sp
    bl unexpected_exception
    b .Lhalt_forever

.Lvec_irq:
    sub sp, sp, #704
    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x30, [sp, #144]
    mrs x0, elr_el1
    str x0, [sp, #160]
    mrs x0, spsr_el1
    str x0, [sp, #168]
    mrs x0, fpcr
    str x0, [sp, #688]
    mrs x0, fpsr
    str x0, [sp, #696]
    // Save all 32 SIMD/FP registers (each stp qN,qM is 32 bytes).
    stp q0, q1, [sp, #176]
    stp q2, q3, [sp, #208]
    stp q4, q5, [sp, #240]
    stp q6, q7, [sp, #272]
    stp q8, q9, [sp, #304]
    stp q10, q11, [sp, #336]
    stp q12, q13, [sp, #368]
    stp q14, q15, [sp, #400]
    stp q16, q17, [sp, #432]
    stp q18, q19, [sp, #464]
    stp q20, q21, [sp, #496]
    stp q22, q23, [sp, #528]
    stp q24, q25, [sp, #560]
    stp q26, q27, [sp, #592]
    stp q28, q29, [sp, #624]
    stp q30, q31, [sp, #656]
    // Deterministic SIMD clobber in the handler path: makes the live-NEON
    // selftest fail if the save/restore above ever omits q8..q15. Restored
    // original values are loaded back below.
    bl .Lirq_clobber_fp
    bl irq_handler
    ldr x0, [sp, #160]
    msr elr_el1, x0
    ldr x0, [sp, #168]
    msr spsr_el1, x0
    ldr x0, [sp, #688]
    msr fpcr, x0
    ldr x0, [sp, #696]
    msr fpsr, x0
    ldp q0, q1, [sp, #176]
    ldp q2, q3, [sp, #208]
    ldp q4, q5, [sp, #240]
    ldp q6, q7, [sp, #272]
    ldp q8, q9, [sp, #304]
    ldp q10, q11, [sp, #336]
    ldp q12, q13, [sp, #368]
    ldp q14, q15, [sp, #400]
    ldp q16, q17, [sp, #432]
    ldp q18, q19, [sp, #464]
    ldp q20, q21, [sp, #496]
    ldp q22, q23, [sp, #528]
    ldp q24, q25, [sp, #560]
    ldp q26, q27, [sp, #592]
    ldp q28, q29, [sp, #624]
    ldp q30, q31, [sp, #656]
    ldp x0, x1, [sp, #0]
    ldp x2, x3, [sp, #16]
    ldp x4, x5, [sp, #32]
    ldp x6, x7, [sp, #48]
    ldp x8, x9, [sp, #64]
    ldp x10, x11, [sp, #80]
    ldp x12, x13, [sp, #96]
    ldp x14, x15, [sp, #112]
    ldp x16, x17, [sp, #128]
    ldp x18, x30, [sp, #144]
    add sp, sp, #704
    eret

.Lirq_clobber_fp:
    movi v8.16b, #0x11
    movi v9.16b, #0x22
    movi v10.16b, #0x33
    movi v11.16b, #0x44
    movi v12.16b, #0x55
    movi v13.16b, #0x66
    movi v14.16b, #0x77
    movi v15.16b, #0x88
    ret
"#,
    secondary_shift = const SECONDARY_CORE_ID_SHIFT,
    fiq_is_the_tick = const FIQ_IS_THE_TICK
);

// SAFETY: these symbols are supplied by `linker.ld` (bracketing the image) and
// by the `global_asm!` block above (`secondary_entry`).
unsafe extern "C" {
    static __image_start: u8;
    static __image_end: u8;
    fn secondary_entry();
}

fn bootarg_mode(bootargs: Option<&str>) -> Option<&str> {
    let args = bootargs?;
    for part in args.split_whitespace() {
        if let Some(mode) = part.strip_prefix("bmllm.mode=") {
            return Some(mode);
        }
    }
    None
}

/// `bmllm.batch=<16..=128>`: the prefill chunk of CPU sessions, for
/// measurements; 0 when the engine's policy chooses.
static PREFILL_BATCH: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

fn prefill_batch_override() -> Option<usize> {
    let batch = PREFILL_BATCH.load(core::sync::atomic::Ordering::Relaxed);
    (batch != 0).then_some(batch)
}

/// The prefill chunk a CPU session of this boot takes before free memory is
/// looked at.
pub(crate) fn prefill_batch(model_bytes: u64, layers: usize, workers: usize) -> usize {
    prefill_batch_override()
        .unwrap_or_else(|| inference_core::prefill_batch_for(model_bytes, layers, workers))
}

/// The prefill chunk and session plan of a CPU session: `bmllm.batch=`, else
/// [`inference_core::Session::plan_for_policy`].
pub(crate) fn session_plan(
    model: &inference_core::Model<'_>,
    opts: &inference_core::SessionOptions,
    model_bytes: u64,
    workers: usize,
    largest_free_block: u64,
) -> Result<(usize, inference_core::SessionPlan), inference_core::InferenceError> {
    use inference_core::Session;
    match prefill_batch_override() {
        Some(batch) => {
            Session::plan_with_prefill_batch(model, opts, batch).map(|plan| (batch, plan))
        }
        None => {
            Session::plan_for_policy(model, opts, model_bytes, workers, Some(largest_free_block))
        }
    }
}

/// `bmllm.kv=`: the K/V storage of every session of this boot.
static KV_TYPE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

fn asked_kv_type() -> inference_core::KvType {
    use inference_core::KvType;
    match KV_TYPE.load(core::sync::atomic::Ordering::Relaxed) {
        1 => KvType::F16,
        2 => KvType::Q8_0,
        _ => KvType::F32,
    }
}

/// The K/V storage of a session over a model with heads of `head_dim`.
pub(crate) fn kv_type(head_dim: usize) -> inference_core::KvType {
    let asked = asked_kv_type();
    let kv = boot_options::kv_for_head(asked, head_dim);
    if kv != asked {
        println!(
            "BMLLM: KV {} needs heads of whole 32s, not {}: f32",
            asked.name(),
            head_dim
        );
    }
    kv
}

/// [`kv_type`] for a memory estimate from a model's header.
pub(crate) fn estimate_kv(info: &::model_store::ModelInfo) -> ::model_store::KvPrecision {
    use inference_core::KvType;
    let head_dim = info
        .head_dim
        .or_else(|| info.embedding?.checked_div(info.n_heads?))
        .unwrap_or(0);
    match boot_options::kv_for_head(asked_kv_type(), head_dim as usize) {
        KvType::F32 => ::model_store::KvPrecision::F32,
        KvType::F16 => ::model_store::KvPrecision::F16,
        KvType::Q8_0 => ::model_store::KvPrecision::Q8_0,
    }
}

/// The quantization the interface shows, with the K/V storage when it is not
/// the default.
pub(crate) fn quant_facts(quant: &str, head_dim: usize) -> alloc::string::String {
    use inference_core::KvType;
    let mut facts = quant.to_ascii_uppercase();
    let kv = boot_options::kv_for_head(asked_kv_type(), head_dim);
    if kv != KvType::F16 {
        facts.push_str(" KV ");
        facts.push_str(&kv.name().to_ascii_uppercase());
    }
    facts
}

/// Reads `bmllm.kv=` and `bmllm.attn=`, before any session is made.
fn apply_session_options(args: &str) {
    use inference_core::KvType;
    let kv = boot_options::kv_type(args).unwrap_or_else(|value| {
        println!("BMLLM: bad bmllm.kv={} (f32|f16|q8_0): f16", value);
        KvType::F16
    });
    let code = match kv {
        KvType::F32 => 0,
        KvType::F16 => 1,
        KvType::Q8_0 => 2,
    };
    KV_TYPE.store(code, core::sync::atomic::Ordering::Relaxed);
    match boot_options::attention(args) {
        Ok(boot_options::Attention::Gemm) => {}
        Ok(boot_options::Attention::Shared) => backend_aarch64::set_gemm_attention(false),
        Ok(boot_options::Attention::Old) => {
            backend_aarch64::set_gemm_attention(false);
            backend_aarch64::set_shared_attention(false);
        }
        Err(value) => println!("BMLLM: bad bmllm.attn={} (old|shared|gemm): gemm", value),
    }
}

/// Runs the selected mode once the platform is initialised. Mode is selected
/// by `/chosen/bootargs` (`bmllm.mode=infer`, `bmllm.mode=tui`); the default
/// runs the boot self-tests.
fn run_platform(platform: &mut KernelPlatform) {
    #[cfg(feature = "alioth")]
    apply_pool_mask(platform);
    if let Some(batch) = platform
        .bootargs()
        .into_iter()
        .flat_map(str::split_whitespace)
        .find_map(|t| t.strip_prefix("bmllm.batch="))
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|b| (16..=inference_core::MAX_PREFILL_BATCH).contains(b))
    {
        PREFILL_BATCH.store(batch, core::sync::atomic::Ordering::Relaxed);
    }
    apply_session_options(platform.bootargs().unwrap_or(""));
    run_mode(platform);
    stack_guard::report();
}

fn run_mode(platform: &mut KernelPlatform) {
    println!(
        "BMLLM: bmllm_main device={} env={} cpus={} clock_freq={}Hz",
        platform.info.device,
        platform.info.boot_env.as_str(),
        platform.info.cpu_count,
        platform.clock.frequency_hz(),
    );
    // Only our own `bmllm.*` tokens: on alioth ABL prepends ~1.3 KiB of
    // androidboot.* arguments that would flood the screen console.
    let args = platform.bootargs().unwrap_or("");
    let others = args
        .split_whitespace()
        .filter(|t| !t.starts_with("bmllm."))
        .count();
    print!("BMLLM: bootargs:");
    for tok in args.split_whitespace().filter(|t| t.starts_with("bmllm.")) {
        print!(" {}", tok);
    }
    println!(" (+{} other)", others);
    #[cfg(not(feature = "alioth"))]
    {
        disk_mode::allow_writes(platform.bootargs());
        let action = args
            .split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.disk="))
            .map(|value| match value {
                "selftest" => crate::disk_mode::Action::Selftest,
                "verify" => crate::disk_mode::Action::Verify,
                _ => crate::disk_mode::Action::Unknown,
            });
        if let Some(action) = action {
            crate::disk_mode::run(platform, action);
            return;
        }
    }
    match bootarg_mode(platform.bootargs()) {
        Some("infer") => {
            let _ = infer::run(platform);
        }
        #[cfg(feature = "alioth-gpu-infer")]
        Some("gpuinfer") => {
            let _ = gpu_mode::run(platform);
        }
        #[cfg(feature = "alioth-gpu-infer")]
        Some("gpuchat") => {
            let _ = gpu_mode::chat(platform);
        }
        #[cfg(feature = "alioth-gpu-infer")]
        Some("membench") => {
            let _ = membench_mode::run(platform);
        }
        Some("perfprobe") => {
            let _ = perf_probe::run(platform);
        }
        Some("tq1probe") => {
            let _ = perf_probe::run_tq1(platform);
        }
        Some("memprobe") => {
            let _ = perf_probe::run_memory(platform);
        }
        Some("chat") => {
            let _ = chat_mode::run(platform);
        }
        #[cfg(any(feature = "alioth", feature = "ipad-mini4"))]
        Some("work") => {
            let _ = chat_mode::run(platform);
        }
        Some("tui") => {
            let _ = tui_mode::run(platform);
        }
        Some("bench") => {
            let _ = bench_mode::run(platform);
        }
        // Failsafe drills (alioth unattended testing): each must end in a
        // reset when the matching `bmllm.failsafe` / `deadline` / `wdt`
        // bootarg is set.
        Some("soak") => {
            let seconds = platform
                .bootargs()
                .and_then(|a| {
                    a.split_whitespace()
                        .find_map(|t| t.strip_prefix("bmllm.soak="))
                })
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(60);
            let _ = infer::soak(platform, seconds);
        }
        Some("test-panic") => {
            println!("BMLLM: drill: panicking on purpose");
            panic!("failsafe drill");
        }
        Some("test-loop") => {
            println!("BMLLM: drill: spinning forever with IRQs enabled");
            loop {
                core::hint::spin_loop();
            }
        }
        Some("test-hang") => {
            println!("BMLLM: drill: spinning forever with IRQs masked");
            // SAFETY: masking IRQs is the point of the drill; only the
            // hardware watchdog can end this loop.
            unsafe { core::arch::asm!("msr daifset, #2", options(nostack)) };
            loop {
                core::hint::spin_loop();
            }
        }
        _ => selftests::run(platform),
    }
}

/// QEMU-virt entry: platform bring-up first, then the selected mode.
#[cfg(not(feature = "alioth"))]
pub fn bmllm_main(platform: &mut KernelPlatform) {
    run_platform(platform);
}

/// alioth entry: stage 1 runs before anything risky (facts capture, optional
/// DTB check, framebuffer test pattern, ramoops record) and then either idles
/// in WFE (default first boot) or continues to stage 2 when explicitly enabled.
/// `&mut KernelPlatform` handed to the core that runs the main program.
#[cfg(feature = "alioth")]
#[derive(Clone, Copy)]
struct PlatformPtr(*mut KernelPlatform);

#[cfg(feature = "alioth")]
impl PlatformPtr {
    fn get(self) -> *mut KernelPlatform {
        self.0
    }
}

// SAFETY: the pointer is dereferenced by exactly one core (the main-program
// core) while the pointee stays alive on core 0's never-returning frame.
#[cfg(feature = "alioth")]
unsafe impl Sync for PlatformPtr {}

fn bootarg_value<'a>(platform: &'a KernelPlatform, key: &str) -> Option<&'a str> {
    platform
        .bootargs()?
        .split_whitespace()
        .find_map(|t| t.strip_prefix(key))
}

/// Core that runs the main program. Default (when core 7 is online, i.e.
/// `bmllm.smp=on`): the Cortex-A77 Prime core 7 instead of the boot core 0
/// (a Cortex-A55). `bmllm.main=<core>` overrides; `bmllm.main=0` keeps core 0.
#[cfg(feature = "alioth")]
fn main_core(platform: &KernelPlatform) -> Option<usize> {
    let core = match bootarg_value(platform, "bmllm.main=") {
        None | Some("prime") => 7,
        Some(v) => v.parse::<usize>().ok()?,
    };
    (core != 0 && board::worker::online_mask() & (1u64 << core) != 0).then_some(core)
}

/// `bmllm.pool=<hex mask>`: cores that take part in parallel work besides
/// the main-program core. Default when the main program runs on core 7:
/// `f0` (Gold/Prime only; the A55s slow each fork-join step down more than
/// they add, see benchmarks/results/alioth-baremetal/2026-12-16-cores).
/// `ff` uses every online core. Applied by the main core (`run_platform`).
#[cfg(feature = "alioth")]
fn configure_cores(platform: &KernelPlatform) {
    let main = main_core(platform).unwrap_or(0);
    println!(
        "BMLLM: cores online_mask={:#x} main_core={}",
        board::worker::online_mask(),
        main
    );
}

#[cfg(feature = "alioth")]
fn apply_pool_mask(platform: &KernelPlatform) {
    let v = match bootarg_value(platform, "bmllm.pool=") {
        Some(v) => v,
        None if board::worker::caller() == 7 => "f0",
        None => return,
    };
    let Ok(mask) = u64::from_str_radix(v.trim_start_matches("0x"), 16) else {
        println!("BMLLM: bad bmllm.pool={} (hex core mask)", v);
        return;
    };
    let n = board::worker::set_participants(mask);
    println!(
        "BMLLM: pool mask={:#x} caller=core {} workers={}",
        mask,
        board::worker::caller(),
        n
    );
}

#[cfg(feature = "alioth")]
pub fn bmllm_main(dtb: usize, kernel_start: usize, kernel_end: usize, secondary: usize) -> ! {
    core::hint::black_box(VARIANT_MARKER);
    let facts = platform_alioth::stage1::run(dtb);
    if platform_alioth::facts::stage2_requested(&facts) {
        platform_alioth::stage1::status(0, "S2 [0] stage 2 starting: parse DTB", 0x00FFFF);
        match board::boot(dtb, kernel_start, kernel_end, secondary) {
            Ok(mut platform) => {
                configure_cores(&platform);
                let ptr = PlatformPtr(&mut platform);
                let main = move || {
                    // SAFETY: `platform` lives on core 0's stack in this
                    // frame, which never returns (`handoff_main` parks core 0
                    // in the worker loop, otherwise `hold` diverges), and
                    // exactly one core runs this closure.
                    let platform = unsafe { &mut *ptr.get() };
                    run_platform(platform);
                    // Hold the screen instead of PSCI SYSTEM_OFF: on the
                    // phone a power-off would erase the on-screen results
                    // before anyone can read them. Hold Power 10-15 s to reset.
                    println!(
                        "BMLLM: alioth stage2 DONE; holding screen (hold Power 10-15 s to reset)"
                    );
                    platform.hold();
                };
                if let Some(core) = main_core(&platform) {
                    board::worker::handoff_main(core, &main);
                    println!(
                        "BMLLM: main handoff to core {} failed; staying on core 0",
                        core
                    );
                }
                main();
                unreachable!();
            }
            Err(err) => {
                println!("BMLLM: alioth stage2 INIT FAIL: {}", err);
                // Also on the stage-1 progress band: the screen console may
                // not exist yet when init fails early.
                platform_alioth::stage1::status_fmt(
                    11,
                    0xFF4040,
                    format_args!("S2 INIT FAIL: {}", err),
                );
                platform_alioth::stage1::idle_forever();
            }
        }
    }
    platform_alioth::stage1::idle_forever();
}

#[cfg(not(feature = "alioth"))]
#[no_mangle]
extern "C" fn kernel_main(dtb: usize) -> ! {
    core::hint::black_box(VARIANT_MARKER);
    stack_guard::paint();
    let kernel_start = core::ptr::addr_of!(__image_start) as usize;
    let kernel_end = core::ptr::addr_of!(__image_end) as usize;
    let secondary = secondary_entry as *const () as usize;
    match board::boot(dtb, kernel_start, kernel_end, secondary) {
        Ok(mut platform) => {
            bmllm_main(&mut platform);
            platform.power_off();
        }
        Err(err) => {
            println!("BMLLM: INIT FAIL: {}", err);
            loop {
                // SAFETY: park the core when bring-up fails.
                unsafe { core::arch::asm!("wfi", options(nomem, nostack)) };
            }
        }
    }
}

#[cfg(feature = "alioth")]
#[no_mangle]
extern "C" fn kernel_main(dtb: usize) -> ! {
    stack_guard::paint();
    let kernel_start = core::ptr::addr_of!(__image_start) as usize;
    let kernel_end = core::ptr::addr_of!(__image_end) as usize;
    let secondary = secondary_entry as *const () as usize;
    bmllm_main(dtb, kernel_start, kernel_end, secondary)
}
