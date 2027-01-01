//! Fork-join worker pool over PSCI-started secondary cores.
//!
//! The caller (core 0 unless [`handoff_main`] moved it) is a participant.
//! Each secondary parks in `wfe` until a new submission is published, wakes on
//! `sev`, pulls task indices from an atomic counter on the job descriptor and
//! publishes completion with release stores. The caller publishes the
//! descriptor and the submission with release ordering, helps drain the queue,
//! waits for every task with acquire ordering, and then waits for every
//! participant of that submission to acknowledge before the stack-allocated
//! job descriptor is destroyed and `run` returns.
//!
//! Who takes part, the start-up handshake and the run lock are in the
//! `worker-sync` crate, where loom models them on the host
//! (`docs/phase26/WORKER-POOL.md`).
//!
//! `run` is not re-entrant: calling it from a task panics at once. There is no
//! cancellation; a run returns after all its tasks, or the calling core halts.
//!
//! Per-worker instrumentation uses relaxed atomics only (no locks, no
//! allocation on the task path). Counters are updated once per participating
//! worker per `run`; per-task compute time accumulates raw timer ticks on the
//! worker's stack and is converted to nanoseconds once per run when enabled.
//! Statistics can be disabled at runtime with [`WorkerPool::set_stats_enabled`].

// A timed-out wait panics while secondaries may still hold the stack `Job`.
// That is sound only because the panic never unwinds that frame: the kernel
// aborts, and its handler parks the core on the same stack, below the frame.
#[cfg(all(target_os = "none", not(panic = "abort")))]
compile_error!("the worker pool needs panic = \"abort\": unwinding would free a live job");

use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use platform_api::{WorkerPool as WorkerPoolTrait, WorkerStat};
use worker_sync::{Busy, ConfigLock, PoolState, RunLock, Watcher};

use crate::psci::Psci;
use crate::timer;

pub const MAX_WORKERS: usize = worker_sync::MAX_CORES;
const SECONDARY_START_TIMEOUT: u32 = 200_000_000;
/// Seconds-scale timeouts for the caller's job/lock synchronization, measured with
/// the architected generic counter (frequency-independent).
const RUN_LOCK_TIMEOUT_SECS: u64 = 30;
/// Task-completion wait: resets whenever another task finishes, so a slow
/// but progressing workload does not trip the bound; only a stall does.
const TASK_WAIT_TIMEOUT_SECS: u64 = 30;
/// Secondary-idle wait: after every task completed, secondaries must
/// acknowledge idleness quickly; a stuck secondary still trips this bound.
const IDLE_WAIT_TIMEOUT_SECS: u64 = 5;
/// Poll the generic counter every this many spin iterations.
const WAIT_CLOCK_CHECK_EVERY: u32 = 1024;

struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}

/// Participants, caller, start-up handshake and run lock.
static POOL: PoolState<AtomicU64> = PoolState::new();
static JOB: AtomicPtr<Job<'static>> = AtomicPtr::new(core::ptr::null_mut());

/// Main-program handoff to another core ([`handoff_main`]).
struct Handoff<'a> {
    target: usize,
    f: &'a (dyn Fn() + Sync),
}
static HANDOFF: AtomicPtr<Handoff<'static>> = AtomicPtr::new(core::ptr::null_mut());

/// MIDR_EL1 captured by each core when it comes online (0 = not read yet).
static CORE_MIDR: [AtomicU64; MAX_WORKERS] = [const { AtomicU64::new(0) }; MAX_WORKERS];

/// Cache-line padded per-core relaxed counters (indexed by MPIDR Aff0).
#[repr(align(64))]
struct WorkerCounters {
    runs: AtomicU64,
    tasks: AtomicU64,
    busy_ns: AtomicU64,
    wait_ns: AtomicU64,
    dispatch_ns: AtomicU64,
    active: AtomicBool,
}

impl WorkerCounters {
    #[allow(clippy::declare_interior_mutable_const)]
    const NEW: Self = Self {
        runs: AtomicU64::new(0),
        tasks: AtomicU64::new(0),
        busy_ns: AtomicU64::new(0),
        wait_ns: AtomicU64::new(0),
        dispatch_ns: AtomicU64::new(0),
        active: AtomicBool::new(false),
    };

    fn reset(&self) {
        self.runs.store(0, Ordering::Relaxed);
        self.tasks.store(0, Ordering::Relaxed);
        self.busy_ns.store(0, Ordering::Relaxed);
        self.wait_ns.store(0, Ordering::Relaxed);
        self.dispatch_ns.store(0, Ordering::Relaxed);
        self.active.store(false, Ordering::Relaxed);
    }
}

static STATS: [WorkerCounters; MAX_WORKERS] = [const { WorkerCounters::NEW }; MAX_WORKERS];
static STATS_ENABLED: AtomicBool = AtomicBool::new(true);

/// Adds to an owner-written relaxed counter without an atomic RMW (each
/// counter has a single writer between resets; relaxed reads by samplers).
#[inline]
fn add_relaxed(counter: &AtomicU64, value: u64) {
    counter.store(
        counter.load(Ordering::Relaxed).wrapping_add(value),
        Ordering::Relaxed,
    );
}

/// Records the MIDR_EL1 part value read on `core_id` (0 = boot CPU).
pub fn record_core_midr(core_id: usize, midr: u64) {
    if core_id < MAX_WORKERS {
        CORE_MIDR[core_id].store(midr, Ordering::Release);
    }
}

/// MIDR_EL1 captured on `core_id`, if that core has come online.
pub fn core_midr(core_id: usize) -> Option<u64> {
    let value = CORE_MIDR.get(core_id)?.load(Ordering::Acquire);
    (value != 0).then_some(value)
}

#[inline]
fn wfe() {
    // SAFETY: WFE is an event wait with no memory operands; it only waits for
    // an event (SEV, timer, interrupt). Deliberately *not* `nomem`: the asm
    // block is a compiler barrier, so the submission re-check that follows a wake
    // cannot be hoisted above the wait (audit H14-8).
    unsafe { core::arch::asm!("wfe", options(nostack)) };
}

#[inline]
fn sev() {
    // SAFETY: `dsb ish` completes all prior memory accesses (in particular
    // the submission published by `run`) to the inner-shareable domain before
    // `sev` signals the other PEs; SEV itself is not a barrier, so without it
    // a secondary could wake, read the old submission and sleep again with no
    // further event (lost wake-up, audit H14-8). Not `nomem`: compiler
    // barrier for the same reason. No memory operands, no stack use.
    unsafe { core::arch::asm!("dsb ish", "sev", options(nostack)) };
}

/// Entry point called from the secondary assembly trampoline with the core's
/// MPIDR affinity-0 index. Records the MIDR, then joins the pool: the core
/// reads its starting submission before it reports ready, so the first run
/// cannot be mistaken for an old one.
#[no_mangle]
pub extern "C" fn secondary_main(core_id: usize) -> ! {
    record_core_midr(core_id, crate::cpu::read_midr());
    if core_id >= MAX_WORKERS {
        loop {
            wfe();
        }
    }
    let watcher = POOL.join(core_id);
    job_loop(core_id, watcher)
}

/// The worker loop: wait for a new submission, claim tasks if this core is in
/// it, acknowledge; also picks up a main-program handoff aimed at this core
/// (then this core becomes the caller and never returns here).
fn job_loop(core_id: usize, mut watcher: Watcher) -> ! {
    let mut idle_since_ticks = 0u64;
    let mut have_idle = false;
    loop {
        loop {
            let handoff = HANDOFF.load(Ordering::Acquire);
            if !handoff.is_null() {
                // SAFETY: published by `handoff_main` on a core that never
                // returns from that call, so the descriptor and closure on
                // its stack stay alive for as long as this borrow.
                let h = unsafe { &*handoff };
                if h.target == core_id {
                    HANDOFF.store(core::ptr::null_mut(), Ordering::Release);
                    (h.f)();
                    loop {
                        wfe();
                    }
                }
            }
            match POOL.poll(&mut watcher, core_id) {
                Some(true) => break,
                Some(false) => {}
                None => wfe(),
            }
        }
        let enabled = STATS_ENABLED.load(Ordering::Relaxed);
        let job_start_ticks = if enabled { timer::counter_value() } else { 0 };
        let counters = STATS.get(core_id);
        if enabled {
            if let Some(counters) = counters {
                counters.active.store(true, Ordering::Relaxed);
            }
        }
        let mut tasks = 0u64;
        let mut busy_raw = 0u64;
        let job = JOB.load(Ordering::Acquire);
        if !job.is_null() {
            // SAFETY: this core is a participant of the submission it just
            // polled, so `job` points to the stack Job of that
            // `WorkerPool::run`: it was stored before the submission was
            // published, and the caller neither leaves `run` (a timeout halts
            // it in place) nor submits again until this core has
            // acknowledged. The 'static pointer type only erases the stack
            // lifetime.
            unsafe {
                let job = &*job;
                loop {
                    let index = job.next.fetch_add(1, Ordering::Relaxed);
                    if index >= job.n {
                        break;
                    }
                    if enabled {
                        let t0 = timer::counter_value();
                        (job.f)(index);
                        busy_raw = busy_raw.wrapping_add(timer::counter_value().wrapping_sub(t0));
                    } else {
                        (job.f)(index);
                    }
                    tasks += 1;
                    job.done.fetch_add(1, Ordering::Release);
                }
            }
        }
        if enabled {
            if let Some(counters) = counters {
                counters.active.store(false, Ordering::Relaxed);
                let freq = timer::cached_frequency();
                let busy_ns = timer::ticks_to_ns(busy_raw, freq);
                let wait_ns = if have_idle {
                    timer::ticks_to_ns(job_start_ticks.saturating_sub(idle_since_ticks), freq)
                } else {
                    0
                };
                add_relaxed(&counters.runs, 1);
                add_relaxed(&counters.tasks, tasks);
                add_relaxed(&counters.busy_ns, busy_ns);
                add_relaxed(&counters.wait_ns, wait_ns);
            }
        }
        // Timestamp the idle period *before* publishing idle: once it is
        // published, the caller may start the next run immediately, and a timestamp
        // taken afterwards would under-count wait_ns (audit H14-19).
        if enabled {
            idle_since_ticks = timer::counter_value();
            have_idle = true;
        } else {
            have_idle = false;
        }
        POOL.acknowledge(core_id);
    }
}

/// Brings secondary CPUs online with PSCI CPU_ON. Returns the number of online
/// workers including core 0. Core indices are MPIDR Aff0 (QEMU virt).
pub fn bring_up(psci: &Psci, cpu_mpidr: &[u64], entry_addr: usize) -> usize {
    let mut targets = [(0u64, 0usize); MAX_WORKERS];
    let mut count = 0usize;
    for &mpidr in cpu_mpidr {
        if count >= MAX_WORKERS {
            break;
        }
        targets[count] = (mpidr, (mpidr & 0xff) as usize);
        count += 1;
    }
    bring_up_mapped(psci, &targets[..count], entry_addr)
}

/// MMU registers for secondary cores: `[MAIR_EL1, TCR_EL1, TTBR0_EL1,
/// SCTLR_EL1]`. Written by a platform whose core 0 runs with the MMU on
/// (alioth) and cleaned to PoC, because secondaries read it with the MMU
/// still off; the kernel's `secondary_entry` turns the MMU on from it when
/// SCTLR is non-zero, before any Rust code or shared atomics run.
#[no_mangle]
pub static mut BMLLM_SECONDARY_MMU: [u64; 4] = [0; 4];

/// Like [`bring_up`] but with explicit `(target_mpidr, core_id)` pairs so a
/// board whose DT encodes the core index in another affinity level (alioth:
/// `0x0, 0x100 .. 0x700`) can drive the same worker masks and stack slots.
/// `core_id` must be `1..MAX_WORKERS` for secondaries; core 0 is implicit.
///
/// A core that reports ready only after its start timeout is never admitted:
/// it waits in the worker loop and no run includes it. A second call keeps the
/// cores already admitted.
pub fn bring_up_mapped(psci: &Psci, targets: &[(u64, usize)], entry_addr: usize) -> usize {
    bring_up_with(targets, |mpidr, core_id| {
        psci.cpu_on(mpidr, entry_addr as u64, core_id as u64) == 0
    })
}

/// [`bring_up_mapped`] with the board's own way to start a core: `start` gets
/// `(mpidr, core_id)`, sends that core to the kernel's `secondary_entry` and
/// says whether it could.
pub fn bring_up_with(targets: &[(u64, usize)], start: impl Fn(u64, usize) -> bool) -> usize {
    let mut started = 1u64; // core 0
    for &(mpidr, core_id) in targets {
        if core_id == 0 || core_id >= MAX_WORKERS {
            continue;
        }
        let bit = 1u64 << core_id;
        if POOL.admitted() & bit != 0 {
            continue;
        }
        if !start(mpidr, core_id) {
            continue;
        }
        let mut spins = 0u32;
        let ready = loop {
            if POOL.is_ready(core_id) {
                break true;
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins >= SECONDARY_START_TIMEOUT {
                break false;
            }
        };
        if ready {
            started |= bit;
        } else {
            crate::uart::print(format_args!(
                "BMLLM: smp secondary core {} online timeout\n",
                core_id
            ));
        }
    }
    config_lock().admit(started);
    POOL.admitted().count_ones() as usize
}

/// Restricts `run` to the caller plus the admitted cores in `mask` (bit n =
/// core n; the caller's own bit is ignored). Returns the new worker count.
/// Waits (bounded) for an active run to end. Calling it from inside a task
/// therefore times out and panics.
pub fn set_participants(mask: u64) -> usize {
    config_lock().set_participants(mask).count_ones() as usize + 1
}

/// Cores in the pool (bit n = core n): core 0 and every admitted secondary.
pub fn online_mask() -> u64 {
    POOL.admitted()
}

/// Active secondary participants (bit n = core n), excluding the caller.
pub fn participants_mask() -> u64 {
    POOL.participants()
}

/// Core currently acting as the `run` caller.
pub fn caller() -> usize {
    POOL.caller()
}

/// Runs `f` on core `target` as soon as that waits in the worker loop, even if
/// a run never ended. The core is not in the pool any more afterwards.
///
/// # Safety
/// No run may be started or be waited for from now on: the pool still counts
/// on the core. For the end of a program.
pub unsafe fn send_away(target: usize, f: &'static (dyn Fn() + Sync)) {
    // SAFETY: written below only, before the target can see it. Never freed:
    // the target may come at any time.
    static mut AWAY: Option<Handoff<'static>> = None;
    let away = &raw mut AWAY;
    // SAFETY: only the last program step of one core comes here, as asked for
    // above, and the target reads it after the store below.
    let h = unsafe {
        *away = Some(Handoff { target, f });
        (*away).as_ref()
    };
    if let Some(h) = h {
        HANDOFF.store(core::ptr::from_ref(h).cast_mut(), Ordering::Release);
        sev();
    }
}

/// Moves the main program to core `target` (which must be online and idle
/// in the worker loop): `target` becomes the `run` caller and executes `f`;
/// the calling core (the old caller) joins the worker loop as a participant
/// and never returns. Interrupts routed to the calling core keep being
/// served there. Returns only if `target` is not online (`f` not run).
/// Panics if called while a run is active.
pub fn handoff_main(target: usize, f: &(dyn Fn() + Sync)) {
    let me = POOL.caller();
    let mut config = match POOL.try_config() {
        Ok(config) => config,
        Err(Busy::Running) => panic!("handoff_main during WorkerPool::run"),
        Err(Busy::Configuring) => config_lock(),
    };
    // Same participant set, with the old caller in and the new one out. The
    // watcher is taken now, before `target` can submit anything.
    let Some(watcher) = config.handoff(target) else {
        return;
    };
    drop(config);
    let h = Handoff { target, f };
    HANDOFF.store(
        &h as *const Handoff<'_> as *mut Handoff<'static>,
        Ordering::Release,
    );
    sev();
    // This frame (and `h`, `f`) must outlive the target's use: never return.
    job_loop(me, watcher)
}

fn config_lock() -> ConfigLock<'static, AtomicU64> {
    let mut lock = None;
    wait_bounded(
        || {
            lock = POOL.try_config().ok();
            lock.is_some()
        },
        || 0,
        RUN_LOCK_TIMEOUT_SECS,
        "run lock",
    );
    lock.expect("wait_bounded returns only when ready")
}

/// Takes the run lock. A run already active means a nested (or concurrent)
/// `run`: waiting would deadlock, so fail now. A configuration change is short
/// and is waited for.
#[inline]
fn run_lock() -> RunLock<'static, AtomicU64> {
    match POOL.try_run() {
        Ok(lock) => lock,
        Err(Busy::Running) => panic!("WorkerPool::run is not re-entrant"),
        Err(Busy::Configuring) => {
            let mut lock = None;
            wait_bounded(
                || {
                    lock = POOL.try_run().ok();
                    lock.is_some()
                },
                || 0,
                RUN_LOCK_TIMEOUT_SECS,
                "run lock",
            );
            lock.expect("wait_bounded returns only when ready")
        }
    }
}

fn wait_ticks(timeout_secs: u64) -> u64 {
    timer::cached_frequency()
        .saturating_mul(timeout_secs)
        .max(1)
}

/// Bounded wait using the generic counter (not a spin count, whose wall-clock
/// duration varies with core frequency and emulation speed). `progress` is a
/// monotonic progress indicator: when it changes, the inactivity timer is
/// reset. A ready flag is checked before sleeping and every spin iteration.
fn wait_bounded(
    mut ready: impl FnMut() -> bool,
    mut progress: impl FnMut() -> u64,
    timeout_secs: u64,
    what: &'static str,
) {
    let timeout = wait_ticks(timeout_secs);
    let mut spins = 0u32;
    let mut last_activity = timer::counter_value();
    let mut last_progress = progress();
    while !ready() {
        core::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if !spins.is_multiple_of(WAIT_CLOCK_CHECK_EVERY) {
            continue;
        }
        let now = timer::counter_value();
        let current = progress();
        if current != last_progress {
            last_progress = current;
            last_activity = now;
        } else if now.wrapping_sub(last_activity) >= timeout {
            panic!("WorkerPool timeout waiting for {}", what);
        }
    }
}

/// Worker pool handle exposed through `platform_api::WorkerPool`.
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkerPool;

impl WorkerPool {
    pub const fn new() -> Self {
        Self
    }

    /// Enables/disables statistics collection at runtime (default: enabled).
    /// When disabled the task path reads no timers and performs no counter
    /// stores. Call between `run`s.
    pub fn set_stats_enabled(&self, enabled: bool) {
        STATS_ENABLED.store(enabled, Ordering::Relaxed);
        if !enabled {
            for counters in STATS.iter() {
                counters.active.store(false, Ordering::Relaxed);
            }
        }
    }

    pub fn stats_enabled(&self) -> bool {
        STATS_ENABLED.load(Ordering::Relaxed)
    }
}

impl WorkerPoolTrait for WorkerPool {
    fn workers(&self) -> usize {
        POOL.participants().count_ones() as usize + 1
    }

    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_tasks == 0 {
            return;
        }
        self.run_beside(n_tasks, f, &mut || {});
    }

    /// The secondaries start on the tasks as soon as they are published; the
    /// caller runs `here`, then helps with what is left.
    fn run_beside(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync), here: &mut dyn FnMut()) {
        if n_tasks == 0 {
            here();
            return;
        }
        let enabled = STATS_ENABLED.load(Ordering::Relaxed);
        let dispatch_start_ticks = enabled.then(timer::counter_value);
        // Taken on the serial path too, so a nested run fails the same way
        // with one core as with eight.
        let mut lock = run_lock();
        let me = POOL.caller();
        if lock.participants() == 0 {
            here();
            let mut busy_raw = 0u64;
            if enabled {
                STATS[me].active.store(true, Ordering::Relaxed);
            }
            for i in 0..n_tasks {
                if enabled {
                    let t0 = timer::counter_value();
                    f(i);
                    busy_raw = busy_raw.wrapping_add(timer::counter_value().wrapping_sub(t0));
                } else {
                    f(i);
                }
            }
            if enabled {
                STATS[me].active.store(false, Ordering::Relaxed);
                add_relaxed(&STATS[me].runs, 1);
                add_relaxed(&STATS[me].tasks, n_tasks as u64);
                add_relaxed(
                    &STATS[me].busy_ns,
                    timer::ticks_to_ns(busy_raw, timer::cached_frequency()),
                );
            }
            return;
        }
        let job = Job {
            f,
            n: n_tasks,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        };
        // Erase the stack lifetime for publication; `run` keeps `job` alive
        // until every participant has acknowledged.
        let job_ptr = &job as *const Job<'_> as *mut Job<'static>;
        JOB.store(job_ptr, Ordering::Release);
        let secondaries = lock.publish();
        sev();
        let dispatch_ns = dispatch_start_ticks
            .map(|start| {
                timer::ticks_to_ns(
                    timer::counter_value().saturating_sub(start),
                    timer::cached_frequency(),
                )
            })
            .unwrap_or(0);

        here();

        // The caller participates in the task queue.
        if enabled {
            STATS[me].active.store(true, Ordering::Relaxed);
        }
        let mut tasks = 0u64;
        let mut busy_raw = 0u64;
        loop {
            let index = job.next.fetch_add(1, Ordering::Relaxed);
            if index >= n_tasks {
                break;
            }
            if enabled {
                let t0 = timer::counter_value();
                f(index);
                busy_raw = busy_raw.wrapping_add(timer::counter_value().wrapping_sub(t0));
            } else {
                f(index);
            }
            tasks += 1;
            job.done.fetch_add(1, Ordering::Release);
        }
        if enabled {
            STATS[me].active.store(false, Ordering::Relaxed);
        }
        let wait_start_ticks = enabled.then(timer::counter_value);

        // Acquire all task completions (progress-aware: every finished task
        // resets the inactivity bound), then separately wait until every
        // secondary has stopped touching the stack-allocated job descriptor.
        wait_bounded(
            || job.done.load(Ordering::Acquire) >= n_tasks,
            || job.done.load(Ordering::Acquire) as u64,
            TASK_WAIT_TIMEOUT_SECS,
            "task completion",
        );
        wait_bounded(
            || POOL.all_idle(secondaries),
            || 0,
            IDLE_WAIT_TIMEOUT_SECS,
            "secondary idle",
        );
        if enabled {
            let freq = timer::cached_frequency();
            let wait_ns = wait_start_ticks
                .map(|start| timer::ticks_to_ns(timer::counter_value().saturating_sub(start), freq))
                .unwrap_or(0);
            let busy_ns = timer::ticks_to_ns(busy_raw, freq);
            add_relaxed(&STATS[me].runs, 1);
            add_relaxed(&STATS[me].tasks, tasks);
            add_relaxed(&STATS[me].busy_ns, busy_ns);
            add_relaxed(&STATS[me].wait_ns, wait_ns);
            add_relaxed(&STATS[me].dispatch_ns, dispatch_ns);
        }
        JOB.store(core::ptr::null_mut(), Ordering::Release);
        drop(lock);
    }

    /// Parallel override of the serial default: each chunk is one task, so
    /// the pooled attention path (one scratch slot per executor) actually
    /// runs on every participating core.
    fn run_chunked(
        &self,
        data: &mut [f32],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked: chunk_len must be > 0");
        let n = data.len() / chunk_len;
        if n <= 1 || self.workers() <= 1 {
            for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
                f(i, chunk);
            }
            return;
        }
        let base = ChunkBase(data.as_mut_ptr());
        self.run(n, &|i| {
            // SAFETY: `run` calls this exactly once per `i in 0..n`, so the
            // ranges `[i*chunk_len, (i+1)*chunk_len)` are handed out once,
            // are disjoint and lie inside `data` (`n * chunk_len <=
            // data.len()`); `data` stays exclusively borrowed until `run`
            // returns, which is after every task has finished.
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(base.get().add(i * chunk_len), chunk_len)
            };
            f(i, chunk);
        });
    }

    fn run_chunked_bytes(
        &self,
        data: &mut [u8],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked_bytes: chunk_len must be > 0");
        let n = data.len() / chunk_len;
        if n <= 1 || self.workers() <= 1 {
            for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
                f(i, chunk);
            }
            return;
        }
        let base = ChunkBase(data.as_mut_ptr());
        self.run(n, &|i| {
            // SAFETY: `run` calls this exactly once per `i in 0..n`, so the
            // ranges `[i*chunk_len, (i+1)*chunk_len)` are handed out once,
            // are disjoint and lie inside `data` (`n * chunk_len <=
            // data.len()`); `data` stays exclusively borrowed until `run`
            // returns, which is after every task has finished.
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(base.get().add(i * chunk_len), chunk_len)
            };
            f(i, chunk);
        });
    }

    fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
        let online = POOL.admitted();
        let mut written = 0usize;
        for (core_id, counters) in STATS.iter().enumerate() {
            if online & (1u64 << core_id) == 0 {
                continue;
            }
            if written >= out.len() {
                break;
            }
            out[written] = WorkerStat {
                worker: written as u16,
                cpu: Some(core_id as u16),
                runs: counters.runs.load(Ordering::Relaxed),
                tasks: counters.tasks.load(Ordering::Relaxed),
                busy_ns: Some(counters.busy_ns.load(Ordering::Relaxed)),
                wait_ns: Some(counters.wait_ns.load(Ordering::Relaxed)),
                dispatch_ns: (core_id == POOL.caller())
                    .then(|| counters.dispatch_ns.load(Ordering::Relaxed)),
                active: counters.active.load(Ordering::Relaxed),
            };
            written += 1;
        }
        written
    }

    fn reset_worker_stats(&self) {
        for counters in STATS.iter() {
            counters.reset();
        }
    }
}

/// Base pointer of a `run_chunked` buffer, shared with pool tasks.
#[derive(Clone, Copy)]
struct ChunkBase<T>(*mut T);

impl<T> ChunkBase<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

// SAFETY: only used inside `WorkerPool::run_chunked`, where every task
// derives a disjoint sub-slice while the caller holds the `&mut` borrow.
unsafe impl<T> Sync for ChunkBase<T> {}
// SAFETY: as above.
unsafe impl<T> Send for ChunkBase<T> {}
