//! Boot-time self-tests exercised by `bmllm_main`.

use alloc::vec::Vec;
use core::alloc::Layout;
use core::arch::global_asm;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::board::{cpu, heap, timer, KernelPlatform};
use backend_scalar::Scalar;
use compute::{Activation, Backend, GgmlType, WeightMatrix};
use platform_api::{Clock, WorkerPool};

use crate::ALLOC;

global_asm!(
    r#"
.section .text
.global bmllm_irq_fp_probe
// void bmllm_irq_fp_probe(uint64_t target_cntvct, const uint8_t in[128], uint8_t out[128])
// Holds distinct 128-bit values in q8..q15 while spinning until CNTVCT reaches
// target, so a timer IRQ fires with live caller-saved upper halves in v8..v15.
bmllm_irq_fp_probe:
    sub sp, sp, #128
    stp q8, q9, [sp, #0]
    stp q10, q11, [sp, #32]
    stp q12, q13, [sp, #64]
    stp q14, q15, [sp, #96]
    ldr q8, [x1, #0]
    ldr q9, [x1, #16]
    ldr q10, [x1, #32]
    ldr q11, [x1, #48]
    ldr q12, [x1, #64]
    ldr q13, [x1, #80]
    ldr q14, [x1, #96]
    ldr q15, [x1, #112]
.Lirq_fp_probe_loop:
    mrs x3, cntvct_el0
    cmp x3, x0
    b.lo .Lirq_fp_probe_loop
    str q8, [x2, #0]
    str q9, [x2, #16]
    str q10, [x2, #32]
    str q11, [x2, #48]
    str q12, [x2, #64]
    str q13, [x2, #80]
    str q14, [x2, #96]
    str q15, [x2, #112]
    ldp q8, q9, [sp, #0]
    ldp q10, q11, [sp, #32]
    ldp q12, q13, [sp, #64]
    ldp q14, q15, [sp, #96]
    add sp, sp, #128
    ret
"#
);

unsafe extern "C" {
    fn bmllm_irq_fp_probe(target: u64, input: *const u8, output: *mut u8);
}

#[repr(align(16))]
struct Aligned16([u8; 128]);

fn test_allocator() -> Result<(), &'static str> {
    let live_before = ALLOC.live_bytes();
    let heap_before = heap::stats();
    if !heap_before.initialized || heap_before.free_bytes == 0 {
        return Err("heap not initialised");
    }

    // Vec allocation, pattern write and drop.
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(4097)
        .map_err(|_| "try_reserve_exact(4097) failed")?;
    for i in 0..4097usize {
        let pattern = (i as u8).wrapping_mul(31).wrapping_add(7);
        v.push(pattern);
    }
    for (i, &byte) in v.iter().enumerate() {
        let pattern = (i as u8).wrapping_mul(31).wrapping_add(7);
        if byte != pattern {
            return Err("vec pattern mismatch");
        }
    }
    drop(v);

    // Growing Vec without pre-reserving exercises realloc paths.
    let mut growing: Vec<u32> = Vec::new();
    for i in 0..2000u32 {
        growing.push(i.wrapping_mul(2654435761));
    }
    for (i, &value) in growing.iter().enumerate() {
        if value != (i as u32).wrapping_mul(2654435761) {
            return Err("growing vec mismatch");
        }
    }
    drop(growing);

    // High-alignment allocation through GlobalAlloc.
    let layout = Layout::from_size_align(8192, 4096).map_err(|_| "bad layout")?;
    // SAFETY: layout has non-zero size; the pointer is checked for null and
    // alignment, used within its 8192-byte bounds, and deallocated with the
    // same layout.
    unsafe {
        let ptr = alloc::alloc::alloc(layout);
        if ptr.is_null() {
            return Err("aligned alloc returned null");
        }
        if !(ptr as usize).is_multiple_of(4096) {
            alloc::alloc::dealloc(ptr, layout);
            return Err("aligned alloc misaligned");
        }
        for i in 0..8192usize {
            ptr.add(i).write((i as u8) ^ 0x5a);
        }
        for i in 0..8192usize {
            if ptr.add(i).read() != (i as u8) ^ 0x5a {
                alloc::alloc::dealloc(ptr, layout);
                return Err("aligned pattern mismatch");
            }
        }
        alloc::alloc::dealloc(ptr, layout);
    }

    // Many live allocations to force splitting, then coalescing on drop.
    let mut vecs: Vec<Vec<u64>> = Vec::new();
    vecs.try_reserve_exact(32)
        .map_err(|_| "outer reserve failed")?;
    for i in 0..32usize {
        let len = 64 + i * 17;
        let mut inner: Vec<u64> = Vec::new();
        inner
            .try_reserve_exact(len)
            .map_err(|_| "inner reserve failed")?;
        for j in 0..len {
            inner.push((i * 1000 + j) as u64);
        }
        vecs.push(inner);
    }
    for (i, inner) in vecs.iter().enumerate() {
        for (j, &value) in inner.iter().enumerate() {
            if value != (i * 1000 + j) as u64 {
                return Err("stress pattern mismatch");
            }
        }
    }
    drop(vecs);

    // Failure paths must return errors/null, never panic. Derive the
    // "larger than the heap" request from the reported free bytes so the test
    // also passes with -m 4G (or any larger RAM size).
    let mut huge: Vec<u8> = Vec::new();
    let over_heap = heap_before
        .free_bytes
        .saturating_add(1024 * 1024 * 1024)
        .max(usize::MAX as u64 / 4);
    let over_heap_usize = usize::try_from(over_heap).unwrap_or(usize::MAX);
    if over_heap_usize <= usize::try_from(heap_before.free_bytes).unwrap_or(usize::MAX) {
        if huge.try_reserve_exact(usize::MAX / 2).is_ok() {
            return Err("overflow-sized reservation succeeded");
        }
    } else if huge.try_reserve_exact(over_heap_usize).is_ok() {
        return Err("reservation larger than heap unexpectedly succeeded");
    }
    if huge.try_reserve_exact(usize::MAX / 2).is_ok() {
        return Err("overflow-sized reservation succeeded");
    }
    if ALLOC.live_bytes() != live_before {
        return Err("live bytes did not return to baseline");
    }
    let heap_after = heap::stats();
    if heap_after.free_bytes != heap_before.free_bytes {
        return Err("heap free bytes changed after freeing all");
    }
    println!(
        "BMLLM: selftest allocator stats total=0x{:x} free=0x{:x} blocks={} live={} peak={}",
        heap_after.total_bytes,
        heap_after.free_bytes,
        heap_after.blocks,
        ALLOC.live_bytes(),
        ALLOC.peak_bytes()
    );
    Ok(())
}

fn test_timer(platform: &mut KernelPlatform) -> Result<(), &'static str> {
    let mut previous = platform.clock.now_ns();
    let start = previous;
    for _ in 0..1000 {
        let now = platform.clock.now_ns();
        if now < previous {
            return Err("clock went backwards");
        }
        previous = now;
    }
    let ticks_before = timer::ticks();
    let deadline = start.saturating_add(2_000_000_000);
    while timer::ticks() == ticks_before {
        if platform.clock.now_ns() > deadline {
            return Err("no timer interrupt within 2 s");
        }
        core::hint::spin_loop();
    }
    let ticks_after = timer::ticks();
    let end = platform.clock.now_ns();
    if end < previous || end <= start {
        return Err("clock did not advance monotonically");
    }
    if ticks_after <= ticks_before {
        return Err("tick counter did not advance");
    }
    println!(
        "BMLLM: selftest timer freq={}Hz delta_ns={} ticks={}",
        platform.clock.frequency_hz(),
        end - start,
        ticks_after
    );
    Ok(())
}

fn test_irq_fp(platform: &mut KernelPlatform) -> Result<(), &'static str> {
    let mut input = Aligned16([0u8; 128]);
    let mut output = Aligned16([0u8; 128]);
    for (i, byte) in input.0.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(37).wrapping_add(0x5b) | 0x11;
    }
    let freq = platform.clock.frequency_hz().max(1);
    let target = timer::counter_value().saturating_add(freq / 20); // ~50 ms
    let ticks_before = timer::ticks();
    // SAFETY: both buffers are 16-byte aligned and valid for 128 bytes; the
    // assembly routine preserves the callee-saved q8..q15 per AAPCS64, only
    // writes the 128-byte output buffer, and the loop deadline is bounded by
    // the timer counter.
    unsafe {
        bmllm_irq_fp_probe(target, input.0.as_ptr(), output.0.as_mut_ptr());
    }
    let ticks_after = timer::ticks();
    if ticks_after <= ticks_before {
        return Err("no timer IRQ fired during live-NEON probe");
    }
    if input.0 != output.0 {
        return Err("q8..q15 upper/lower halves corrupted across IRQ");
    }
    println!(
        "BMLLM: selftest irq_fp ticks={} bytes=128 ok",
        ticks_after - ticks_before
    );
    Ok(())
}

fn test_cpu_features() -> Result<(), &'static str> {
    // QEMU cortex-a76 values observed in boot log (PFR0/ISAR0) with ISAR1=0:
    // FP=1 (fp16), AdvSIMD=1 (neon), DP=1, I8MM from ISAR1 only.
    let f = cpu::decode_features(0x1100_0000_1111_0012, 0x0000_1000_1021_1120, 0);
    if !(f.neon && f.fp16 && f.dotprod && !f.i8mm && !f.sve) {
        return Err("CPU feature decode mismatch on cortex-a76 sample");
    }
    // I8MM must come from ISAR1[55:52], not ISAR0[55:52] (TS/FlagM).
    let g = cpu::decode_features(0x0000_0000_0011_0000, 0, 1u64 << 52);
    if !g.i8mm || !g.neon || !g.fp16 {
        return Err("CPU feature decode reads I8MM from wrong register");
    }
    let h = cpu::decode_features(0x0000_0000_0000_0000, 0, 0);
    if !h.neon || h.fp16 {
        return Err("AdvSIMD == 0 must mean NEON implemented without FP16");
    }
    // QEMU cortex-a57/a72 report PFR0=0x01000022 (FP=0b0010, AdvSIMD=0):
    // NEON is implemented, FP16 is not (H-S3b).
    let a57 = cpu::decode_features(0x0000_0000_0100_0022, 0, 0);
    if !a57.neon || a57.fp16 {
        return Err("cortex-a57/a72 PFR0 decode must report neon=true fp16=false");
    }
    // AdvSIMD == 0b1111 means not implemented; FP16 field 1 stays fp16=true.
    let absent = cpu::decode_features(0x0000_0000_00f1_0011, 0, 0);
    if absent.neon || !absent.fp16 {
        return Err("AdvSIMD == 0b1111 must report neon=false");
    }
    println!("BMLLM: selftest cpu_features decode ok");
    Ok(())
}

fn test_bench_boot_metadata() -> Result<(), &'static str> {
    use crate::bench_mode::boot_metadata;
    use benchmark::EvidenceLevel;
    use platform_api::BootEnvironment;
    if boot_metadata(BootEnvironment::QemuVirt)
        != (BootEnvironment::QemuVirt, EvidenceLevel::Emulated)
    {
        return Err("QEMU bench metadata must be qemu-virt/emulated");
    }
    if boot_metadata(BootEnvironment::PhysicalBareMetal)
        != (
            BootEnvironment::PhysicalBareMetal,
            EvidenceLevel::PhysicalDevice,
        )
    {
        return Err("physical bench metadata must be physical-bare-metal/physical-device");
    }
    println!("BMLLM: selftest bench_boot_metadata ok");
    Ok(())
}

fn test_infer_rate_text() -> Result<(), &'static str> {
    use crate::infer::{rate_text, ttft_text};
    if rate_text(5, 0) != "N/A" || rate_text(0, 10) != "N/A" {
        return Err("zero-ns/zero-token rate must print N/A");
    }
    if rate_text(100, 1_000_000_000) != "100.00" {
        return Err("1e9 ns / 100 tokens rate threshold mismatch");
    }
    if ttft_text(0) != "N/A" || ttft_text(1_000_000) != "1.000" {
        return Err("zero-ns ttft must print N/A");
    }
    println!("BMLLM: selftest infer_rate_text ok");
    Ok(())
}

fn test_worker_pool(platform: &mut KernelPlatform) -> Result<(), &'static str> {
    let workers = platform.workers.workers();
    if workers != platform.info.cpu_count || workers == 0 {
        return Err("worker count does not match PlatformInfo.cpu_count");
    }
    let n = 4096usize;
    let mut slots: Vec<AtomicU64> = Vec::new();
    slots
        .try_reserve_exact(n)
        .map_err(|_| "slots reserve failed")?;
    for _ in 0..n {
        slots.push(AtomicU64::new(0));
    }
    let pool = platform.workers;
    pool.run(n, &|i| {
        slots[i].store(i as u64, Ordering::Relaxed);
    });
    let mut sum = 0u64;
    for (i, slot) in slots.iter().enumerate() {
        let value = slot.load(Ordering::Relaxed);
        if value != i as u64 {
            return Err("worker slot value mismatch");
        }
        sum += value;
    }
    let expected = (n as u64 * (n as u64 - 1)) / 2;
    if sum != expected {
        return Err("worker sum mismatch");
    }
    // Second consecutive run exercises epoch/idle handshakes.
    let m = 300usize;
    pool.run(m, &|i| {
        slots[i].store((i as u64) * 2, Ordering::Relaxed);
    });
    for (i, slot) in slots.iter().enumerate().take(m) {
        if slot.load(Ordering::Relaxed) != (i as u64) * 2 {
            return Err("second worker run mismatch");
        }
    }
    pool.run(0, &|_: usize| {});
    println!(
        "BMLLM: selftest worker_pool workers={} tasks={} sum={}",
        workers, n, sum
    );
    Ok(())
}

fn test_scalar_matvec() -> Result<(), &'static str> {
    const ROWS: usize = 4;
    const COLS: usize = 8;
    let mut weight_bytes = [0u8; ROWS * COLS * 4];
    let mut weights = [[0f32; COLS]; ROWS];
    for (r, row) in weights.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            let value = ((r * COLS + c) as f32 - 11.0) * 0.25;
            *cell = value;
            let offset = (r * COLS + c) * 4;
            weight_bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let x = [0.5f32, -1.0, 2.0, 0.25, -0.75, 1.5, 3.0, -2.0];
    let wm = WeightMatrix::new(GgmlType::F32, ROWS, COLS, &weight_bytes)
        .ok_or("WeightMatrix::new failed")?;
    let mut out = [0f32; ROWS];
    Scalar.matvec(
        &wm,
        &Activation {
            f32: &x,
            q8: None,
            q8_k: None,
        },
        0..ROWS,
        &mut out,
    );
    for (r, &value) in out.iter().enumerate() {
        let mut expected = 0f32;
        for c in 0..COLS {
            expected += weights[r][c] * x[c];
        }
        if (value - expected).abs() > 1e-4 {
            return Err("scalar matvec mismatch");
        }
    }
    if Scalar.name() != "scalar" {
        return Err("unexpected backend name");
    }
    println!("BMLLM: selftest scalar_matvec rows={ROWS} cols={COLS} ok");
    Ok(())
}

fn test_framebuffer(platform: &mut KernelPlatform) -> Result<(), &'static str> {
    match platform.framebuffer {
        Some(fb) => {
            println!(
                "BMLLM: selftest framebuffer base=0x{:x} size=0x{:x} {}x{} stride={} format={:?}",
                fb.base,
                fb.size,
                fb.info.width,
                fb.info.height,
                fb.info.stride_bytes,
                fb.info.format
            );
        }
        None => println!("BMLLM: selftest framebuffer none"),
    }
    Ok(())
}

fn test_model_store(platform: &mut KernelPlatform) -> Result<(), &'static str> {
    if let Some(store) = crate::model_store::embedded(platform) {
        if store.count() == 0 {
            return Err("model store is empty");
        }
        let bytes = store.bytes(0).ok_or("model 0 has no bytes")?;
        println!(
            "BMLLM: selftest model_store name={} bytes={}",
            store.name(0),
            bytes.len()
        );
    }
    Ok(())
}

/// Runs every self-test and prints the `BMLLM: SELFTEST PASS` marker on success.
pub fn run(platform: &mut KernelPlatform) {
    println!(
        "BMLLM: selftest begin device={} env={} cpus={} ram={:?}",
        platform.info.device,
        platform.info.boot_env.as_str(),
        platform.info.cpu_count,
        platform.info.ram_total_bytes
    );
    let mut failed = false;
    macro_rules! run_test {
        ($name:literal, $result:expr) => {
            match $result {
                Ok(()) => println!("BMLLM: selftest {} PASS", $name),
                Err(err) => {
                    println!("BMLLM: selftest {} FAIL: {}", $name, err);
                    failed = true;
                }
            }
        };
    }
    run_test!("allocator", test_allocator());
    run_test!("timer", test_timer(platform));
    run_test!("irq_fp", test_irq_fp(platform));
    run_test!("cpu_features", test_cpu_features());
    run_test!("bench_boot_metadata", test_bench_boot_metadata());
    run_test!("infer_rate_text", test_infer_rate_text());
    run_test!("worker_pool", test_worker_pool(platform));
    run_test!("scalar_matvec", test_scalar_matvec());
    run_test!("framebuffer", test_framebuffer(platform));
    run_test!("model_store", test_model_store(platform));
    if failed {
        println!("BMLLM: SELFTEST FAIL");
    } else {
        println!("BMLLM: SELFTEST PASS");
    }
}
