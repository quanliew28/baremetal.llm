//! Performance probe (`bmllm.mode=perfprobe`): measures where decode time
//! goes on real hardware. Prints, all as `BMLLM: PROBE ...` lines:
//!
//! * `dispatch`: average cost of an empty `WorkerPool::run` across all cores.
//! * `membw`: streaming read bandwidth over the embedded model bytes, on the
//!   calling core alone and across the pool (per-core share from the pool's
//!   worker counters).
//! * `attn`: one `attention_head` call (head_dim 64) at several KV lengths on
//!   the calling core, scaled to a 30-layer x 9-head decode step.
//! * `decode`: a 64-token greedy decode of the embedded model with per-core
//!   busy / wait time and pool dispatch counts.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::board::KernelPlatform;
use backend_aarch64::Aarch64;
use compute::Backend;
use inference_core::{Model, Sampler, SamplerConfig, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{Clock, WorkerPool, WorkerStat};
use tokenizer::Tokenizer;

fn sum_bytes(bytes: &[u8]) -> u64 {
    let (_, words, _) = unsafe_free_words(bytes);
    let mut acc = [0u64; 8];
    for chunk in words.chunks_exact(8) {
        for i in 0..8 {
            acc[i] = acc[i].wrapping_add(chunk[i]);
        }
    }
    acc.iter().fold(0u64, |a, &b| a.wrapping_add(b))
}

/// Reinterprets the aligned middle of `bytes` as u64 words.
fn unsafe_free_words(bytes: &[u8]) -> (&[u8], &[u64], &[u8]) {
    // SAFETY: every bit pattern is a valid u64; `align_to` only returns the
    // correctly aligned middle part.
    unsafe { bytes.align_to::<u64>() }
}

fn print_worker_stats(platform: &KernelPlatform, label: &str) {
    let mut stats = [WorkerStat::default(); 8];
    let n = platform.workers.worker_stats(&mut stats);
    for s in &stats[..n] {
        println!(
            "BMLLM: PROBE {} cpu={} tasks={} busy_ms={:.2} wait_ms={:.2}{}",
            label,
            s.cpu.unwrap_or(0),
            s.tasks,
            s.busy_ns.unwrap_or(0) as f64 / 1e6,
            s.wait_ns.unwrap_or(0) as f64 / 1e6,
            match s.dispatch_ns {
                Some(d) => alloc::format!(" runs={} dispatch_ms={:.2}", s.runs, d as f64 / 1e6),
                None => alloc::string::String::new(),
            }
        );
    }
}

/// Core index of the calling CPU (alioth encodes it in Aff1, QEMU in Aff0).
fn core_index() -> usize {
    let mpidr: u64;
    // SAFETY: reading MPIDR_EL1 has no side effects.
    unsafe { core::arch::asm!("mrs {}, mpidr_el1", out(reg) mpidr, options(nomem, nostack)) };
    let (aff0, aff1) = ((mpidr & 0xff) as usize, ((mpidr >> 8) & 0xff) as usize);
    if aff1 != 0 { aff1 } else { aff0 }.min(7)
}

/// Runs `iters` iterations of 8 dependent integer adds (1-cycle latency on
/// both Cortex-A55 and A77): elapsed cycles ~= 8 * iters.
fn add_chain(iters: u64) -> u64 {
    let mut a = 0u64;
    let mut n = iters;
    // SAFETY: register-only arithmetic loop; no memory access.
    unsafe {
        core::arch::asm!(
            "2:",
            "add {a}, {a}, #1", "add {a}, {a}, #1", "add {a}, {a}, #1", "add {a}, {a}, #1",
            "add {a}, {a}, #1", "add {a}, {a}, #1", "add {a}, {a}, #1", "add {a}, {a}, #1",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            a = inout(reg) a,
            n = inout(reg) n,
            options(nomem, nostack),
        );
    }
    let _ = n;
    a
}

/// The same 8-add dependent chain as [`add_chain`], with 8 independent
/// SDOTs per iteration issued alongside (two NEON pipes absorb them within
/// the 8 chain cycles), so elapsed cycles stay ~= 8 * iters unless the core
/// slows down under vector load.
#[target_feature(enable = "neon,dotprod")]
unsafe fn add_chain_sdot(iters: u64) -> u64 {
    let mut a = 0u64;
    let mut n = iters;
    // SAFETY: register-only arithmetic loop; v0-v9 are declared clobbered.
    unsafe {
        core::arch::asm!(
            "movi v8.16b, #3", "movi v9.16b, #5",
            "2:",
            "add {a}, {a}, #1", "sdot v0.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v1.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v2.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v3.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v4.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v5.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v6.4s, v8.16b, v9.16b",
            "add {a}, {a}, #1", "sdot v7.4s, v8.16b, v9.16b",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            a = inout(reg) a,
            n = inout(reg) n,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
            options(nomem, nostack),
        );
    }
    let _ = n;
    a
}

/// SDOT throughput: 16 independent accumulators, 16 SDOTs per iteration.
/// Returns SDOTs issued.
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_throughput(iters: u64) -> u64 {
    let mut n = iters;
    // SAFETY: register-only loop; v0-v17 are declared clobbered.
    unsafe {
        core::arch::asm!(
            "movi v16.16b, #3", "movi v17.16b, #5",
            "2:",
            "sdot v0.4s, v16.16b, v17.16b", "sdot v1.4s, v16.16b, v17.16b",
            "sdot v2.4s, v16.16b, v17.16b", "sdot v3.4s, v16.16b, v17.16b",
            "sdot v4.4s, v16.16b, v17.16b", "sdot v5.4s, v16.16b, v17.16b",
            "sdot v6.4s, v16.16b, v17.16b", "sdot v7.4s, v16.16b, v17.16b",
            "sdot v8.4s, v16.16b, v17.16b", "sdot v9.4s, v16.16b, v17.16b",
            "sdot v10.4s, v16.16b, v17.16b", "sdot v11.4s, v16.16b, v17.16b",
            "sdot v12.4s, v16.16b, v17.16b", "sdot v13.4s, v16.16b, v17.16b",
            "sdot v14.4s, v16.16b, v17.16b", "sdot v15.4s, v16.16b, v17.16b",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) n,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
            out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
            out("v15") _, out("v16") _, out("v17") _,
            options(nomem, nostack),
        );
    }
    let _ = n;
    iters * 16
}

/// Runs the probe under the shared fail-closed `ThermalGuard`: refuses without
/// a validated sensor unless `bmllm.thermal=allow-nosensor`, and stops on
/// sensor loss or over-temperature like the other inference modes.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let Some(mut guard) = crate::thermal::begin(platform, "perfprobe", usize::MAX, 0) else {
        println!("BMLLM: PROBE FAIL: thermal admission refused");
        return false;
    };
    crate::thermal::phase(crate::thermal::Phase::Sustained);
    let ok = run_inner(platform, &mut guard);
    crate::thermal::finish(&mut guard, "perfprobe");
    ok
}

/// `bmllm.mode=memprobe`: the memory probe shared with `bmllm membench`, over
/// a 256 MiB buffer, under the same thermal guard as [`run`].
pub fn run_memory(platform: &mut KernelPlatform) -> bool {
    let Some(mut guard) = crate::thermal::begin(platform, "memprobe", usize::MAX, 0) else {
        println!("BMLLM: MEMPROBE FAIL: thermal admission refused");
        return false;
    };
    crate::thermal::phase(crate::thermal::Phase::Sustained);
    const WORDS: usize = (256 << 20) / 8;
    let mut buf: Vec<u64> = Vec::new();
    let ok = if buf.try_reserve_exact(WORDS).is_err() {
        println!("BMLLM: MEMPROBE FAIL: no 256 MiB buffer");
        false
    } else {
        buf.resize(WORDS, 1);
        let clock = &platform.clock;
        backend_aarch64::probe::mem_probe(
            &mut buf,
            &platform.workers,
            &|| clock.now_ns(),
            &mut || guard.check_now(),
            &mut |name, v| println!("BMLLM: MEMPROBE {}={:.2}", name, v),
        )
    };
    crate::thermal::finish(&mut guard, "memprobe");
    println!("BMLLM: MEMPROBE {}", if ok { "PASS" } else { "FAIL" });
    ok
}

/// Streamed rows of the `tq1probe` case: 8.8 MB of weights, past the caches.
const TQ1_ROWS: usize = 8192;

/// Token counts of every `tq1probe` kernel case.
const TQ1_TOKENS: [usize; 7] = [1, 2, 4, 5, 8, 16, 32];

/// `bmllm.mode=tq1probe`: the `TQ1_0` kernels and the single stages of a
/// block on synthetic rows, on the calling core and across the pool, under the
/// same thermal guard as [`run`]. Needs no model and stops starting cases
/// after 25 s.
pub fn run_tq1(platform: &mut KernelPlatform) -> bool {
    let Some(mut guard) = crate::thermal::begin(platform, "tq1probe", usize::MAX, 0) else {
        println!("BMLLM: TQ1PROBE INCOMPLETE reason=thermal-admission-refused");
        return false;
    };
    let mut mismatches = 0u32;
    let done = tq1_inner(platform, &mut guard, &mut mismatches);
    crate::thermal::finish(&mut guard, "tq1probe");
    // A wrong output outranks a short run: the two need different responses.
    match done {
        _ if mismatches != 0 => println!("BMLLM: TQ1PROBE FAIL mismatches={mismatches}"),
        Err(why) => println!("BMLLM: TQ1PROBE INCOMPLETE reason={why} mismatches=0"),
        Ok(()) => println!("BMLLM: TQ1PROBE PASS"),
    }
    done.is_ok() && mismatches == 0
}

fn zeroed<T: Clone + Default>(len: usize) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, T::default());
    Some(v)
}

/// Starts the calling core's cycle counter and event counter 0 (instructions
/// retired), as section 8 of [`run_inner`] does.
fn pmu_start() {
    // SAFETY: EL1 PMU programming; counters only, no memory effects.
    unsafe {
        core::arch::asm!("msr pmselr_el0, xzr", "isb", "msr pmxevtyper_el0, {}",
            in(reg) 0x08u64, options(nomem, nostack));
        core::arch::asm!("msr pmccfiltr_el0, xzr", options(nomem, nostack));
        core::arch::asm!("msr pmcntenset_el0, {}", in(reg) (1u64 << 31) | 1, options(nomem, nostack));
        core::arch::asm!("msr pmcr_el0, {}", "isb", in(reg) 0b100_0111u64, options(nomem, nostack));
    }
}

/// The architected timer and the two counters [`pmu_start`] enabled.
fn pmu_read(platform: &KernelPlatform) -> backend_aarch64::tq1_bench::Sample {
    let (cycles, instructions): (u64, u64);
    // SAFETY: counter reads only.
    unsafe {
        core::arch::asm!("isb", "mrs {}, pmccntr_el0", "mrs {}, pmevcntr0_el0",
            out(reg) cycles, out(reg) instructions, options(nomem, nostack));
    }
    backend_aarch64::tq1_bench::Sample {
        ns: platform.clock.now_ns(),
        cycles,
        instructions,
    }
}

/// The calling core's clock now, from about 1 M cycles of dependent adds.
fn mhz_now(platform: &KernelPlatform) -> u64 {
    let start = pmu_read(platform);
    core::hint::black_box(add_chain(125_000));
    let end = pmu_read(platform);
    (end.cycles - start.cycles) * 1000 / end.ns.saturating_sub(start.ns).max(1)
}

/// Lowest and highest clock over the pool's cores, from timed dependent adds
/// (one per cycle), so no counter of another core is needed.
fn pool_mhz(platform: &KernelPlatform) -> (u64, u64) {
    let best: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    let clock = &platform.clock;
    platform.workers.run(platform.workers.workers() * 4, &|_| {
        let iters = 125_000u64;
        let t0 = clock.now_ns();
        core::hint::black_box(add_chain(iters));
        let dt = clock.now_ns().saturating_sub(t0).max(1);
        best[core_index()].fetch_max(8 * iters * 1000 / dt, Ordering::Relaxed);
    });
    let seen = best.iter().map(|b| b.load(Ordering::Relaxed));
    let low = seen.clone().filter(|&m| m != 0).min().unwrap_or(0);
    (low, seen.max().unwrap_or(0))
}

fn tq1_inner(
    platform: &KernelPlatform,
    guard: &mut benchmark::thermal_guard::ThermalGuard<'_>,
    mismatches: &mut u32,
) -> Result<(), &'static str> {
    use backend_aarch64::tq1_bench as tb;

    let clock = &platform.clock;
    let pool: &dyn WorkerPool = &platform.workers;
    // Detected on the boot core. Every SM8250 core has the same ISA features,
    // and QEMU gives all its cores one model, so it holds for the pool too.
    let dotprod = platform.info.cpu_features.dotprod;
    let (Some(mut w), Some(mut xq), Some(mut out), Some(mut want)) = (
        zeroed::<u8>(tb::weight_bytes(TQ1_ROWS)),
        zeroed::<u8>(tb::XQ_BYTES),
        zeroed::<f32>(TQ1_ROWS * tb::TOKENS),
        zeroed::<f32>(TQ1_ROWS * tb::TOKENS),
    ) else {
        return Err("no-buffers");
    };
    tb::fill(&mut w, &mut xq);
    let start = clock.now_ns();
    let in_time = || clock.now_ns().saturating_sub(start) < 25_000_000_000;
    // Why a run stopped early: its own time limit, or else the thermal guard
    // (`thermal::finish` prints which of its rules).
    let why = || if in_time() { "heat" } else { "time" };
    pmu_start();
    let read = || pmu_read(platform);
    println!(
        "BMLLM: TQ1PROBE start dotprod={} core={} workers={} mhz={}",
        dotprod,
        core_index(),
        pool.workers(),
        mhz_now(platform)
    );

    // 1. Single stages of a block on the calling core, everything cached.
    for (i, (name, _, units)) in tb::STAGES.into_iter().enumerate() {
        const PASSES: usize = 200;
        let blocks = (PASSES * tb::COLS / 256) as f64;
        let before = mhz_now(platform);
        let mut live = || in_time() && guard.check_now();
        // SAFETY: `dotprod` is the detected feature (above).
        let best = unsafe { tb::stage(i, dotprod, &w, &xq, PASSES, 10, &read, &mut live) };
        let Some(best) = best else {
            return Err(why());
        };
        println!(
            "BMLLM: TQ1PROBE stage {} per_cycle={:.2} cycles_per_block={:.1} ins_per_block={:.1} mhz={}/{}/{}",
            name,
            blocks * units as f64 / best.cycles.max(1) as f64,
            best.cycles as f64 / blocks,
            best.instructions as f64 / blocks,
            before,
            best.cycles * 1000 / best.ns,
            mhz_now(platform)
        );
    }

    // 2. The calling core: cache-resident rows, then streamed ones.
    for (rows, reps) in [(tb::HOT_ROWS, 30), (TQ1_ROWS, 3)] {
        for tokens in TQ1_TOKENS {
            let weights = &w[..tb::weight_bytes(rows)];
            // The reference: scalar on the cached rows. On the streamed ones
            // it is too slow, so the first kernel, itself checked against
            // scalar above, is.
            let want = &mut want[..rows * tokens];
            let mut live = || in_time() && guard.check_now();
            let ready = if rows == tb::HOT_ROWS {
                tb::scalar(weights, &xq, tokens, want, &mut live)
            } else {
                // SAFETY: `dotprod` is the detected feature.
                live() && unsafe { tb::matmul(0, dotprod, weights, &xq, tokens, want) }
            };
            if !ready {
                return Err(why());
            }
            let mut before = mhz_now(platform);
            // SAFETY: `dotprod` is the detected feature.
            let ran = unsafe {
                tb::run(
                    dotprod,
                    weights,
                    &xq,
                    tokens,
                    &mut out[..rows * tokens],
                    want,
                    reps,
                    &read,
                    &mut || in_time() && guard.check_now(),
                    &mut |c| {
                        *mismatches += u32::from(!c.same);
                        let macs = (c.rows * c.tokens * tb::COLS) as f64;
                        let after = mhz_now(platform);
                        println!(
                            "BMLLM: TQ1PROBE core rows={} tokens={} {} us={:.1} gmac_s={:.2} mac_per_cycle={:.2} ins_per_kmac={:.1} mhz={}/{}/{} same={}",
                            c.rows,
                            c.tokens,
                            c.kernel,
                            c.best.ns as f64 / 1e3,
                            macs / c.best.ns as f64,
                            macs / c.best.cycles.max(1) as f64,
                            c.best.instructions as f64 * 1000.0 / macs,
                            before,
                            c.best.cycles * 1000 / c.best.ns,
                            after,
                            c.same
                        );
                        before = after;
                    },
                )
            };
            if !ran {
                return Err(why());
            }
        }
    }

    // 2b. The Q3_K output head on the calling core, cache-resident rows.
    for tokens in [1usize, 4] {
        let before = mhz_now(platform);
        let w = &w[..tb::weight_bytes(tb::HOT_ROWS)];
        let mut live = || in_time() && guard.check_now();
        // SAFETY: `dotprod` is the detected feature.
        let ran = unsafe { tb::run_q3k(dotprod, w, &xq, tokens, &mut out, 30, &read, &mut live) };
        let Some((rows, best)) = ran else {
            return Err(why());
        };
        let macs = (rows * tokens * tb::COLS) as f64;
        println!(
            "BMLLM: TQ1PROBE q3k rows={} tokens={} us={:.1} gmac_s={:.2} mac_per_cycle={:.2} ins_per_kmac={:.1} mhz={}/{}/{}",
            rows,
            tokens,
            best.ns as f64 / 1e3,
            macs / best.ns as f64,
            macs / best.cycles.max(1) as f64,
            best.instructions as f64 * 1000.0 / macs,
            before,
            best.cycles * 1000 / best.ns,
            mhz_now(platform)
        );
    }

    // 3. All pool cores, each on 256-row slices of the streamed rows.
    const SLICE: usize = 256;
    for tokens in TQ1_TOKENS {
        // The calling core's output is the reference for the pool's.
        let want = &mut want[..TQ1_ROWS * tokens];
        let go = in_time() && guard.check_now();
        // SAFETY: `dotprod` is the detected feature.
        if !go || !unsafe { tb::matmul(0, dotprod, &w, &xq, tokens, want) } {
            return Err(why());
        }
        for (i, (name, _)) in tb::KERNELS.into_iter().enumerate() {
            let before = pool_mhz(platform);
            let mut best = u64::MAX;
            for _ in 0..3 {
                if !in_time() || !guard.check_now() {
                    return Err(why());
                }
                let failed = AtomicU64::new(0);
                let t0 = clock.now_ns();
                pool.run_chunked(&mut out[..TQ1_ROWS * tokens], SLICE * tokens, &|s, slot| {
                    let at = tb::weight_bytes(s * SLICE);
                    let part = &w[at..at + tb::weight_bytes(SLICE)];
                    // SAFETY: `dotprod` is detected and holds on every pool core.
                    if !unsafe { tb::matmul(i, dotprod, part, &xq, tokens, slot) } {
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                });
                best = best.min(clock.now_ns().saturating_sub(t0).max(1));
                if failed.load(Ordering::Relaxed) != 0 {
                    return Err("kernel-refused-input");
                }
            }
            // A slot holds its own `tokens * SLICE` values, token by token.
            let same = out[..TQ1_ROWS * tokens]
                .chunks_exact(SLICE * tokens)
                .enumerate()
                .all(|(s, slot)| {
                    slot.chunks_exact(SLICE).enumerate().all(|(t, got)| {
                        tb::same_bits(got, &want[t * TQ1_ROWS + s * SLICE..][..SLICE])
                    })
                });
            *mismatches += u32::from(!same);
            let after = pool_mhz(platform);
            println!(
                "BMLLM: TQ1PROBE pool rows={} tokens={} {} us={:.1} gmac_s={:.2} mhz_before={}-{} mhz_after={}-{} same={}",
                TQ1_ROWS,
                tokens,
                name,
                best as f64 / 1e3,
                (TQ1_ROWS * tokens * tb::COLS) as f64 / best as f64,
                before.0,
                before.1,
                after.0,
                after.1,
                same
            );
        }
    }
    // 4. Q3_K over the pool, one token, as the output head runs it.
    {
        const Q3_SLICE: usize = 64;
        // Whole slices only: `run_chunked` leaves a short last one out.
        let rows = tb::q3k_rows(w.len()) / Q3_SLICE * Q3_SLICE;
        let want = &mut want[..rows];
        let all = &w[..tb::q3k_weight_bytes(rows)];
        let go = in_time() && guard.check_now();
        // SAFETY: `dotprod` is the detected feature.
        if !go || unsafe { tb::q3k(dotprod, all, &xq, 1, want) }.is_none() {
            return Err(why());
        }
        let mut best = u64::MAX;
        for _ in 0..3 {
            if !in_time() || !guard.check_now() {
                return Err(why());
            }
            let t0 = clock.now_ns();
            pool.run_chunked(&mut out[..rows], Q3_SLICE, &|s, slot| {
                let at = tb::q3k_weight_bytes(s * Q3_SLICE);
                let part = &w[at..at + tb::q3k_weight_bytes(slot.len())];
                // SAFETY: `dotprod` is detected and holds on every pool core.
                unsafe { tb::q3k(dotprod, part, &xq, 1, slot) };
            });
            best = best.min(clock.now_ns().saturating_sub(t0).max(1));
        }
        let same = tb::same_bits(&out[..rows], want);
        *mismatches += u32::from(!same);
        println!(
            "BMLLM: TQ1PROBE pool q3k rows={} tokens=1 us={:.1} gmac_s={:.2} same={}",
            rows,
            best as f64 / 1e3,
            (rows * tb::COLS) as f64 / best as f64,
            same
        );
    }

    println!(
        "BMLLM: TQ1PROBE seconds={:.1}",
        clock.now_ns().saturating_sub(start) as f64 / 1e9
    );
    Ok(())
}

fn run_inner(
    platform: &KernelPlatform,
    guard: &mut benchmark::thermal_guard::ThermalGuard<'_>,
) -> bool {
    let Some(backing) = crate::model_store::select(platform) else {
        println!("BMLLM: PROBE FAIL: no model available");
        return false;
    };
    let bytes = backing.bytes();
    let clock = &platform.clock;
    let pool: &dyn WorkerPool = &platform.workers;
    let backend = Aarch64::new(platform.info.cpu_features);
    println!("BMLLM: PROBE start workers={}", pool.workers());

    // 1. Empty dispatch.
    let reps = 20_000u64;
    let t0 = clock.now_ns();
    for _ in 0..reps {
        pool.run(pool.workers(), &|_| {});
    }
    let dt = clock.now_ns().saturating_sub(t0);
    println!(
        "BMLLM: PROBE dispatch empty_run_us={:.2} (avg of {})",
        dt as f64 / reps as f64 / 1e3,
        reps
    );
    if !guard.check_now() {
        println!("BMLLM: PROBE FAIL: thermal stop");
        return false;
    }

    // 1b. Effective clock of every participating core (dependent add chain).
    {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let best: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let iters = 2_000_000u64; // ~16M cycles: ~6-20 ms per task
        let clk = &platform.clock;
        pool.run(pool.workers() * 6, &|_| {
            let t0 = clk.now_ns();
            core::hint::black_box(add_chain(iters));
            let dt = clk.now_ns().saturating_sub(t0).max(1);
            let khz = 8 * iters * 1_000_000 / dt;
            best[core_index()].fetch_max(khz, Ordering::Relaxed);
        });
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        for (core, b) in best.iter().enumerate() {
            let khz = b.load(Ordering::Relaxed);
            if khz != 0 {
                println!("BMLLM: PROBE clock cpu={} MHz={}", core, khz / 1000);
            }
        }
    }

    // 1c. Clock under vector load (add chain + SDOTs), and SDOT throughput
    // (per ns and per add-chain cycle), per participating core. Each task
    // runs ~0.5 s so any current/thermal limiter has time to act.
    {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let mix: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let dots: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let clk = &platform.clock;
        pool.run(pool.workers(), &|_| {
            let iters = 150_000_000u64;
            let t0 = clk.now_ns();
            // SAFETY: alioth/QEMU cores all implement FEAT_DotProd (A55/A77).
            core::hint::black_box(unsafe { add_chain_sdot(iters) });
            let dt = clk.now_ns().saturating_sub(t0).max(1);
            mix[core_index()].fetch_max(8 * iters * 1_000_000 / dt, Ordering::Relaxed);
            let iters = 30_000_000u64;
            let t0 = clk.now_ns();
            // SAFETY: as above.
            let n = core::hint::black_box(unsafe { sdot_throughput(iters) });
            let dt = clk.now_ns().saturating_sub(t0).max(1);
            dots[core_index()].fetch_max(n * 1_000 / dt, Ordering::Relaxed);
        });
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        for core in 0..8 {
            let khz = mix[core].load(Ordering::Relaxed);
            let d = dots[core].load(Ordering::Relaxed);
            if khz != 0 {
                println!(
                    "BMLLM: PROBE vector-load cpu={} MHz={} sdot_per_ns={:.2} sdot_per_cycle={:.2}",
                    core,
                    khz / 1000,
                    d as f64 / 1000.0,
                    d as f64 / khz as f64
                );
            }
        }
    }

    // 2. Memory bandwidth over the model bytes.
    let mb = bytes.len() as f64 / 1e6;
    for pass in 0..2 {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let t0 = clock.now_ns();
        let s = sum_bytes(bytes);
        let dt = clock.now_ns().saturating_sub(t0);
        println!(
            "BMLLM: PROBE membw core0 pass={} MB={:.1} GB_s={:.2} (sum {:x})",
            pass,
            mb,
            bytes.len() as f64 / dt as f64,
            s & 0xff
        );
    }
    let chunks = 256usize;
    let chunk = bytes.len().div_ceil(chunks);
    let sink = AtomicU64::new(0);
    for pass in 0..2 {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        pool.reset_worker_stats();
        let t0 = clock.now_ns();
        pool.run(chunks, &|i| {
            let lo = (i * chunk).min(bytes.len());
            let hi = ((i + 1) * chunk).min(bytes.len());
            sink.fetch_add(sum_bytes(&bytes[lo..hi]), Ordering::Relaxed);
        });
        let dt = clock.now_ns().saturating_sub(t0);
        println!(
            "BMLLM: PROBE membw pool pass={} GB_s={:.2}",
            pass,
            bytes.len() as f64 / dt as f64
        );
    }
    if !guard.check_now() {
        println!("BMLLM: PROBE FAIL: thermal stop");
        return false;
    }
    print_worker_stats(platform, "membw-share");

    // 3. Attention cost per decode step on the calling core.
    let head_dim = 64usize;
    for kv_len in [32usize, 128, 365, 1024] {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let q = vec![0.01f32; head_dim];
        let k = vec![0.02f32; kv_len * head_dim];
        let v = vec![0.03f32; kv_len * head_dim];
        let mut scores = vec![0f32; kv_len];
        let mut out = vec![0f32; head_dim];
        let iters = 270usize; // 30 layers x 9 heads
        let t0 = clock.now_ns();
        for _ in 0..iters {
            backend.attention_head(&q, &k, &v, kv_len, head_dim, 0.125, &mut scores, &mut out);
        }
        let dt = clock.now_ns().saturating_sub(t0);
        println!(
            "BMLLM: PROBE attn core0 kv_len={} per_step_ms={:.2} per_head_us={:.2}",
            kv_len,
            dt as f64 / 1e6,
            dt as f64 / iters as f64 / 1e3
        );
    }

    // 4. Real decode with per-core counters.
    let Ok(gguf) = Gguf::parse(bytes, &Limits::default()) else {
        println!("BMLLM: PROBE FAIL: gguf");
        return false;
    };
    let (Ok(tokenizer), Ok(model)) = (Tokenizer::from_gguf(&gguf), Model::load(&gguf)) else {
        println!("BMLLM: PROBE FAIL: model load");
        return false;
    };
    let config = model.config;
    let session_opts = SessionOptions {
        kv_type: crate::kv_type(config.head_dim),
        context_len: 512,
        max_bytes: 512 * 1024 * 1024,
    };
    let heap = crate::board::heap::stats();
    let Ok(plan) = Session::plan(&model, &session_opts) else {
        println!("BMLLM: PROBE FAIL: session plan");
        return false;
    };
    if let Err(refusal) = inference_core::memory::admit_session_plan(
        &plan,
        Some(session_opts.max_bytes),
        Some(heap.largest_free_block),
    ) {
        println!(
            "BMLLM: PROBE FAIL: session admission refused: {}",
            refusal.message()
        );
        return false;
    }
    let Ok(mut session) = Session::new(&model, session_opts) else {
        println!("BMLLM: PROBE FAIL: session");
        return false;
    };
    let mut prompt: Vec<u32> = Vec::new();
    let _ = tokenizer.encode("Once upon a time", tokenizer.add_bos, 64, &mut prompt);
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, config.vocab_size);
    if session.prefill(&prompt, &backend, pool, guard).is_err() {
        println!("BMLLM: PROBE FAIL: prefill");
        return false;
    }
    let steps = 64usize;
    pool.reset_worker_stats();
    let t0 = clock.now_ns();
    for _ in 0..steps {
        if !guard.check_now() || !guard.note_token() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let next = sampler.sample(session.logits());
        if session.decode(next, &backend, pool, guard).is_err() {
            println!("BMLLM: PROBE FAIL: decode");
            return false;
        }
    }
    let dt = clock.now_ns().saturating_sub(t0);
    println!(
        "BMLLM: PROBE decode steps={} ms_per_token={:.2} tok_s={:.2} layers={}",
        steps,
        dt as f64 / steps as f64 / 1e6,
        steps as f64 / (dt as f64 / 1e9),
        config.n_layers
    );
    print_worker_stats(platform, "decode");

    // 5. Cost of one forward pass over c tokens (speculative verification
    // batch) at ~position 70, against single-token decode.
    let base: Vec<u32> = (0..64u32)
        .map(|i| prompt[i as usize % prompt.len()])
        .collect();
    for c in [1usize, 2, 3, 4, 5, 6, 8] {
        let mut best = u64::MAX;
        for _ in 0..5 {
            if !guard.check_now() {
                println!("BMLLM: PROBE FAIL: thermal stop");
                return false;
            }
            session.reset();
            if session.prefill(&base, &backend, pool, guard).is_err() {
                println!("BMLLM: PROBE FAIL: batch prefill");
                return false;
            }
            let t0 = clock.now_ns();
            if session.prefill(&base[..c], &backend, pool, guard).is_err() {
                println!("BMLLM: PROBE FAIL: batch");
                return false;
            }
            best = best.min(clock.now_ns().saturating_sub(t0));
        }
        println!(
            "BMLLM: PROBE batch tokens={} pass_ms={:.2} per_token_ms={:.2}",
            c,
            best as f64 / 1e6,
            best as f64 / 1e6 / c as f64
        );
    }
    // 6. Per-operation prefill profile: the first 400 bytes of the benchmark
    // corpus (same text as `bmllm run --op-profile` on Android/host),
    // context 2048, fastest of 3 after a warm-up.
    {
        let text = include_str!("../../benchmarks/prompts/benchmark_corpus.txt");
        let text = text.get(..400).unwrap_or(text);
        let mut toks: Vec<u32> = Vec::new();
        let _ = tokenizer.encode(text, tokenizer.add_bos, 2048, &mut toks);
        let session_opts = SessionOptions {
            kv_type: crate::kv_type(config.head_dim),
            context_len: 2048,
            max_bytes: 512 * 1024 * 1024,
        };
        let heap = crate::board::heap::stats();
        let Ok(plan) = Session::plan(&model, &session_opts) else {
            println!("BMLLM: PROBE FAIL: session 2048 plan");
            return false;
        };
        if let Err(refusal) = inference_core::memory::admit_session_plan(
            &plan,
            Some(session_opts.max_bytes),
            Some(heap.largest_free_block),
        ) {
            println!(
                "BMLLM: PROBE FAIL: session 2048 admission refused: {}",
                refusal.message()
            );
            return false;
        }
        let Ok(mut s2) = Session::new(&model, session_opts) else {
            println!("BMLLM: PROBE FAIL: session 2048");
            return false;
        };
        let now = || clock.now_ns();
        let timing = compute::timing::TimingBackend::new(&backend, &now);
        let mut best: Option<(u64, compute::timing::OpTotals)> = None;
        for rep in 0..4 {
            if !guard.check_now() {
                println!("BMLLM: PROBE FAIL: thermal stop");
                return false;
            }
            s2.reset();
            timing.reset();
            let t0 = clock.now_ns();
            if s2.prefill(&toks, &timing, pool, guard).is_err() {
                println!("BMLLM: PROBE FAIL: profiled prefill");
                return false;
            }
            let wall = clock.now_ns().saturating_sub(t0);
            if rep > 0 && best.is_none_or(|(w, _)| wall < w) {
                best = Some((wall, timing.totals()));
            }
        }
        if let Some((wall, totals)) = best {
            let mut sum = 0u64;
            for (name, ns, calls) in totals {
                if calls > 0 {
                    println!(
                        "BMLLM: PROBE op-profile prefill {} ms={:.3} calls={}",
                        name,
                        ns as f64 / 1e6,
                        calls
                    );
                    sum += ns;
                }
            }
            println!(
                "BMLLM: PROBE op-profile prefill tokens={} wall ms={:.3} ops_sum ms={:.3} tok_s={:.1}",
                toks.len(),
                wall as f64 / 1e6,
                sum as f64 / 1e6,
                toks.len() as f64 * 1e9 / wall as f64
            );
        }
    }
    // 7. Single-core kernel microbenchmark (same code as `bmllm kbench`).
    if !guard.check_now() {
        println!("BMLLM: PROBE FAIL: thermal stop");
        return false;
    }
    {
        let now = || clock.now_ns();
        for c in inference_core::kbench::run(&model, &backend, &now) {
            println!(
                "BMLLM: PROBE kbench {} ms={:.3} gmac_s={:.2}",
                c.name,
                c.ms,
                c.macs as f64 / c.ms / 1e6
            );
        }
    }
    println!("BMLLM: PROBE fpcr={:#x}", backend_aarch64::probe::fpcr());
    // 7b. Core microbenchmarks (same code as `bmllm kbench`).
    for (name, f, per) in [
        (
            "spill_chain",
            backend_aarch64::probe::spill_chain as fn(u64) -> u64,
            2u64,
        ),
        ("l1_loads", backend_aarch64::probe::l1_loads, 8),
        ("l1_store_load", backend_aarch64::probe::l1_store_load, 8),
        ("fp_fmla", backend_aarch64::probe::fp_fmla, 8),
        ("fp_cvt_mul", backend_aarch64::probe::fp_cvt_mul, 8),
    ] {
        if !guard.check_now() {
            println!("BMLLM: PROBE FAIL: thermal stop");
            return false;
        }
        let iters = 50_000_000;
        f(iters / 10);
        let t0 = clock.now_ns();
        f(iters);
        let ns = clock.now_ns().saturating_sub(t0) as f64;
        println!(
            "BMLLM: PROBE core {} ns_per_iter={:.4} ops_per_ns={:.3}",
            name,
            ns / iters as f64,
            (iters * per) as f64 / ns
        );
    }

    if !guard.check_now() {
        println!("BMLLM: PROBE FAIL: thermal stop");
        return false;
    }
    // 8. Hardware counters over the hot batched matmul (same events as
    // `simpleperf stat` on Android): cycles, instructions, backend stalls,
    // L1D refill, L1D TLB refill, L2D refill, frontend stalls.
    {
        const EVENTS: [(u64, &str); 6] = [
            (0x08, "instructions"),
            (0x24, "stall_backend"),
            (0x03, "l1d_refill"),
            (0x05, "l1d_tlb_refill"),
            (0x17, "l2d_refill"),
            (0x23, "stall_frontend"),
        ];
        // 32-bit event counters: keep instructions < 2^32.
        let reps = 300;
        let mut counts = [0u64; 6];
        let cycles: u64;
        // SAFETY: EL1 PMU programming (PMCR/PMEVTYPER/PMCNTENSET); counters
        // only, no memory effects. Selector writes use PMSELR + PMXEV*.
        unsafe {
            for (i, (ev, _)) in EVENTS.iter().enumerate() {
                core::arch::asm!("msr pmselr_el0, {}", "isb", "msr pmxevtyper_el0, {}",
                    in(reg) i as u64, in(reg) *ev, options(nomem, nostack));
            }
            core::arch::asm!("msr pmccfiltr_el0, xzr", options(nomem, nostack));
            core::arch::asm!("msr pmcntenset_el0, {}", in(reg) (1u64 << 31) | 0x3f, options(nomem, nostack));
            core::arch::asm!("msr pmcr_el0, {}", "isb", in(reg) 0b100_0111u64, options(nomem, nostack));
        }
        let t0 = clock.now_ns();
        let macs = inference_core::kbench::hot_matmul(&model, &backend, reps);
        let dt = clock.now_ns().saturating_sub(t0);
        // SAFETY: as above; reads only.
        unsafe {
            core::arch::asm!("msr pmcr_el0, {}", "isb", in(reg) 0b100_0000u64, options(nomem, nostack));
            core::arch::asm!("mrs {}, pmccntr_el0", out(reg) cycles, options(nomem, nostack));
            for (i, c) in counts.iter_mut().enumerate() {
                core::arch::asm!("msr pmselr_el0, {}", "isb", "mrs {}, pmxevcntr_el0",
                    in(reg) i as u64, out(reg) *c, options(nomem, nostack));
            }
        }
        println!(
            "BMLLM: PROBE pmu hot_matmul reps={} ms={:.3} gmac_s={:.2} cycles={} ghz={:.3} ipc={:.3}",
            reps,
            dt as f64 / 1e6,
            macs as f64 / dt as f64,
            cycles,
            cycles as f64 / dt as f64,
            counts[0] as f64 / cycles.max(1) as f64
        );
        for (i, (_, name)) in EVENTS.iter().enumerate() {
            println!("BMLLM: PROBE pmu {}={}", name, counts[i]);
        }
    }
    if !guard.check_now() {
        println!("BMLLM: PROBE FAIL: thermal stop");
        return false;
    }
    println!("BMLLM: PROBE done");
    true
}
