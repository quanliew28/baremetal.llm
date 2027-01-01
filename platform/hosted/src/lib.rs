//! Hosted (std) platform: macOS / Linux / Android-native implementations of
//! `platform-api`: monotonic clock, thread-backed `WorkerPool`, mmap/read model
//! store, runtime CPU feature detection. Also used by the Android JNI library.
//! OWNER: Agent D (CLI + pool), shared with Agent E (Android reuses this crate).

pub mod admission;
pub mod affinity;
pub mod disk_io;
pub mod fs_store;
pub mod gpu;
pub mod gpu_stats;
pub mod paged;
pub mod placement;
pub use fs_store::FsFileStore;

use platform_api::{
    BootEnvironment, Clock, Console, CoreInfo, CpuFeatures, CpuFrequency, CpuTopology, ModelStore,
    PlatformInfo, WorkerPool, WorkerStat,
};
use std::any::Any;
use std::cell::Cell;
use std::fmt;
use std::io::Write;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct HostClock {
    start: Instant,
}

impl HostClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for HostClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for HostClock {
    fn now_ns(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }
}

/// Diagnostic console writing to stderr.
#[derive(Clone, Copy, Debug, Default)]
pub struct StderrConsole;

impl Console for StderrConsole {
    fn write_str(&mut self, s: &str) {
        let _ = std::io::stderr().write_all(s.as_bytes());
    }
}

/// Console writing to stdout (used for streaming generated text).
#[derive(Clone, Copy, Debug, Default)]
pub struct StdoutConsole;

impl Console for StdoutConsole {
    fn write_str(&mut self, s: &str) {
        let _ = std::io::stdout().write_all(s.as_bytes());
        let _ = std::io::stdout().flush();
    }
}

/// A model whose whole GGUF file was read into memory.
#[derive(Debug)]
pub struct StoredModel {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// File-backed [`ModelStore`]: each model is read into a `Vec<u8>`.
#[derive(Debug, Default)]
pub struct FileModelStore {
    models: Vec<StoredModel>,
}

impl FileModelStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads `path` into memory, naming it after the file name.
    pub fn add_file(&mut self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        self.models.push(StoredModel { name, bytes });
        Ok(())
    }

    /// Adds an in-memory model blob.
    pub fn add_bytes(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.models.push(StoredModel {
            name: name.into(),
            bytes,
        });
    }

    pub fn from_file(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let mut store = Self::new();
        store.add_file(path)?;
        Ok(store)
    }
}

impl ModelStore for FileModelStore {
    fn count(&self) -> usize {
        self.models.len()
    }
    fn name(&self, i: usize) -> &str {
        self.models.get(i).map(|m| m.name.as_str()).unwrap_or("")
    }
    fn bytes(&self, i: usize) -> Option<&[u8]> {
        self.models.get(i).map(|m| m.bytes.as_slice())
    }
}

/// Runtime CPU feature detection (never assumed from the target triple).
///
/// `BMLLM_CPU=neon` hides everything newer than NEON, to run and test the
/// kernels of older chips (Apple A7 to A10, Cortex-A53/A72) on a newer one.
pub fn detect_cpu_features() -> CpuFeatures {
    #[cfg(target_arch = "aarch64")]
    {
        if std::env::var_os("BMLLM_CPU").is_some_and(|v| v == "neon") {
            return CpuFeatures {
                neon: true,
                ..CpuFeatures::default()
            };
        }
        CpuFeatures {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            fp16: std::arch::is_aarch64_feature_detected!("fp16"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            sve: std::arch::is_aarch64_feature_detected!("sve"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        CpuFeatures::default()
    }
}

fn device_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "hosted-macos"
    } else if cfg!(target_os = "android") {
        "hosted-android"
    } else {
        "hosted-linux"
    }
}

fn boot_environment() -> BootEnvironment {
    if cfg!(target_os = "macos") {
        BootEnvironment::MacosHosted
    } else if cfg!(target_os = "android") {
        BootEnvironment::AndroidHosted
    } else {
        BootEnvironment::LinuxHosted
    }
}

/// Static host description. `ram_total_bytes` is intentionally `None`
/// (unverified, no dependency-free portable query).
pub fn platform_info() -> PlatformInfo {
    let cpu_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    PlatformInfo {
        device: device_name(),
        boot_env: boot_environment(),
        cpu_features: detect_cpu_features(),
        cpu_count,
        ram_total_bytes: None,
    }
}

/// Hosted prefill chunk-size setting (larger than the kernel default 16,
/// which stays in place for memory/thermal-constrained devices).
pub const HOSTED_PREFILL_BATCH: usize = 64;

/// Number of parallel executors to use when no `--workers` is given.
pub fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[derive(Clone, Copy)]
struct JobRef(*const (dyn Fn(usize) + Sync + 'static));

// SAFETY: a JobRef is only stored in `Shared::job_ref` while its referent
// (`&dyn Fn(usize)+Sync`) is alive for the whole `ThreadPool::run` call; `run`
// keeps the stack `JobRef` alive, clears the pointer, then waits until no
// background worker holds a reference (`active == 0`) before returning, so no
// pointer is ever dereferenced after the borrowed closure dies. The referent is
// `Sync`, so concurrent reads from workers are sound.
unsafe impl Send for JobRef {}
// SAFETY: as above; `JobRef` itself is only read concurrently from workers
// while the caller keeps it alive and immutable.
unsafe impl Sync for JobRef {}

/// Per-worker relaxed atomic counters. Cache-line aligned so concurrent
/// updates from different workers do not false-share. Allocated once in
/// `ThreadPool::new`; the task path performs only relaxed atomics and stack
/// timing reads (no locks, no allocation).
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
    fn new() -> Self {
        Self {
            runs: AtomicU64::new(0),
            tasks: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            dispatch_ns: AtomicU64::new(0),
            active: AtomicBool::new(false),
        }
    }

    fn reset(&self) {
        self.runs.store(0, Ordering::Relaxed);
        self.tasks.store(0, Ordering::Relaxed);
        self.busy_ns.store(0, Ordering::Relaxed);
        self.wait_ns.store(0, Ordering::Relaxed);
        self.dispatch_ns.store(0, Ordering::Relaxed);
        self.active.store(false, Ordering::Relaxed);
    }

    fn stat(&self, worker: u16, dispatch: Option<u64>) -> WorkerStat {
        WorkerStat {
            worker,
            cpu: None,
            runs: self.runs.load(Ordering::Relaxed),
            tasks: self.tasks.load(Ordering::Relaxed),
            busy_ns: Some(self.busy_ns.load(Ordering::Relaxed)),
            wait_ns: Some(self.wait_ns.load(Ordering::Relaxed)),
            dispatch_ns: dispatch,
            active: self.active.load(Ordering::Relaxed),
        }
    }
}

/// How long an idle background worker spins before parking on the condvar.
/// Bridges back-to-back `run` calls inside one inference step (each matvec is
/// a separate fork-join, tens of microseconds apart) without burning CPU while
/// the engine is idle. Time-based, not an iteration count: `spin_loop` is a
/// few cycles on AArch64, and a 1024-iteration bound parked workers between
/// almost every matvec on the phone, making each dispatch pay a futex wake
/// (~100s of us on an idle Kryo little core) -- the 10x w2 regression in
/// `benchmarks/results/android/2026-12-15`.
const WORKER_SPIN: Duration = Duration::from_micros(500);
/// How long the caller spins at the join barrier before sleeping on `cv_done`.
const JOIN_SPIN: Duration = Duration::from_millis(5);
/// Spin iterations between clock reads while spinning. One iteration is some
/// tens of cycles, so a wait of a few microseconds, the common one between
/// two dispatches, never reads the clock, and the spin budgets (500 us, 5 ms)
/// are still checked many times over.
const SPIN_CHECK_EVERY: u32 = 1024;

/// A value alone on its cache lines (128 bytes covers the pair an adjacent-line
/// prefetcher pulls), so that writing it does not evict what other cores poll.
#[repr(align(128))]
struct Line<T>(T);

impl<T> std::ops::Deref for Line<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

struct Shared {
    /// Executors that take part in the next run, caller included
    /// ([`ThreadPool::set_active_workers`]); written under `wait_lock`.
    limit: AtomicUsize,
    /// Where background workers above `limit` sleep.
    cv_limit: Condvar,
    /// How long an idle worker spins before parking, [`WORKER_SPIN`] unless
    /// [`ThreadPool::set_worker_spin`] changed it.
    spin_ns: AtomicU64,
    /// Serialises cold-path parking/waking only; the hot task path uses
    /// atomics and never touches this mutex.
    wait_lock: Mutex<()>,
    cv_work: Condvar,
    cv_done: Condvar,
    /// Written by every claim.
    next: Line<AtomicUsize>,
    /// Written after every task and polled by the caller.
    completed: Line<AtomicUsize>,
    /// Background workers currently holding a reference to the published job
    /// (incremented before reading `job_ref`, decremented after leaving the
    /// task loop). The caller clears `job_ref` and waits for this to reach
    /// zero, so it never waits for a worker that is still asleep.
    active: Line<AtomicUsize>,
    /// One entry per pool worker (index 0 = calling thread).
    stats: Box<[WorkerCounters]>,
    stats_enabled: AtomicBool,
    /// Published generation epoch (Release-ordered publication of `job_ref`
    /// and `n_tasks`).
    /// Polled by idle workers, so it has a line that claims do not write.
    work_epoch: Line<AtomicU64>,
    /// Monotonic epoch source (only the serialised caller writes it).
    next_epoch: AtomicU64,
    job_ref: AtomicPtr<JobRef>,
    n_tasks: AtomicUsize,
    shutdown: AtomicBool,
    /// Number of background workers parked in `cv_work.wait`.
    parked: AtomicUsize,
    /// Set while the caller is sleeping on `cv_done`.
    caller_waiting: AtomicUsize,
    /// First panic payload caught inside a task during the current `run`
    /// (cleared by the serialised caller before propagating it after every
    /// worker has left the job).
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

/// Stores the first task panic of a run without poisoning the pool. Later
/// panics in the same run are dropped; the first one is resumed on the caller.
fn record_panic(shared: &Shared, payload: Box<dyn Any + Send>) {
    let mut slot = shared.panic_payload.lock().unwrap();
    if slot.is_none() {
        *slot = Some(payload);
    }
}

thread_local! {
    /// The pool (its `Shared` address) whose tasks this thread is running, or
    /// 0. `run` takes a non-reentrant lock that the outer run holds until this
    /// thread's task returns, so a nested run must be refused (Lb-4).
    static IN_POOL: Cell<usize> = const { Cell::new(0) };
}

/// Marks the thread as inside `pool` until dropped.
struct InPool(usize);

impl InPool {
    fn enter(shared: &Shared) -> Self {
        Self(IN_POOL.replace(core::ptr::from_ref(shared) as usize))
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        IN_POOL.set(self.0);
    }
}

fn worker_loop(shared: Arc<Shared>, worker_index: usize) {
    // A worker only ever runs this pool's tasks.
    let _in_pool = InPool::enter(&shared);
    let mut seen_generation = 0u64;
    let mut idle_since: Option<Instant> = None;
    loop {
        let job_ref_ptr = {
            let mut spins = 0u32;
            let mut spin_start: Option<Instant> = None;
            loop {
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                if worker_index >= shared.limit.load(Ordering::Acquire) {
                    sit_out(&shared, worker_index);
                    // Time out of the pool is not time waiting for work.
                    idle_since = None;
                    spins = 0;
                    spin_start = None;
                    continue;
                }
                let epoch = shared.work_epoch.load(Ordering::Acquire);
                if epoch != seen_generation {
                    seen_generation = epoch;
                    // Dekker handshake with the caller's `job_ref` clear +
                    // `active` load (both SeqCst): either this load sees the
                    // cleared pointer, or the caller sees `active > 0` and
                    // waits for us before the job's referent dies.
                    shared.active.fetch_add(1, Ordering::SeqCst);
                    let job = shared.job_ref.load(Ordering::SeqCst);
                    if !job.is_null() {
                        break job;
                    }
                    leave_job(&shared);
                    spins = 0;
                    spin_start = None;
                    continue;
                }
                let spin = Duration::from_nanos(shared.spin_ns.load(Ordering::Relaxed));
                if !spin_exhausted(&mut spins, &mut spin_start, spin) {
                    continue;
                }
                let guard = shared.wait_lock.lock().unwrap();
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                shared.parked.fetch_add(1, Ordering::SeqCst);
                if shared.work_epoch.load(Ordering::SeqCst) != seen_generation {
                    shared.parked.fetch_sub(1, Ordering::SeqCst);
                    spins = 0;
                    continue;
                }
                let _guard = shared.cv_work.wait(guard).unwrap();
                shared.parked.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
                spin_start = None;
            }
        };
        let n_tasks = shared.n_tasks.load(Ordering::Acquire);
        let enabled = shared.stats_enabled.load(Ordering::Relaxed);
        let counters = &shared.stats[worker_index];
        let wait_ns = if enabled {
            let now = Instant::now();
            match idle_since {
                Some(prev) => now.saturating_duration_since(prev).as_nanos() as u64,
                None => 0,
            }
        } else {
            0
        };
        if enabled {
            counters.active.store(true, Ordering::Relaxed);
        }
        // SAFETY: `job_ref_ptr` targets the `JobRef` local in `ThreadPool::run`
        // (checked non-null, loaded after incrementing `active`). `run` keeps it
        // alive until this worker decrements `active` in `leave_job`, and
        // the referent `&dyn Fn(usize)+Sync` lives for that whole call. The
        // referent is `Sync`, so concurrent calls are sound.
        let f: &(dyn Fn(usize) + Sync) = unsafe { &*(*job_ref_ptr).0 };
        let mut tasks = 0u64;
        let mut busy_ns = 0u64;
        loop {
            let idx = shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            let task = catch_unwind(AssertUnwindSafe(|| {
                if enabled {
                    let t0 = Instant::now();
                    f(idx);
                    t0.elapsed().as_nanos() as u64
                } else {
                    f(idx);
                    0
                }
            }));
            match task {
                Ok(ns) => busy_ns = busy_ns.saturating_add(ns),
                Err(payload) => record_panic(&shared, payload),
            }
            tasks += 1;
            let done = shared.completed.fetch_add(1, Ordering::SeqCst) + 1;
            if done == n_tasks && shared.caller_waiting.load(Ordering::SeqCst) != 0 {
                let _guard = shared.wait_lock.lock().unwrap();
                shared.cv_done.notify_all();
            }
        }
        if enabled {
            counters.active.store(false, Ordering::Relaxed);
            counters.runs.fetch_add(1, Ordering::Relaxed);
            counters.tasks.fetch_add(tasks, Ordering::Relaxed);
            counters.busy_ns.fetch_add(busy_ns, Ordering::Relaxed);
            counters.wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
            idle_since = Some(Instant::now());
        } else {
            idle_since = None;
        }
        leave_job(&shared);
    }
}

/// Sleeps while `worker_index` is above the pool's limit, so that a phase with
/// fewer workers leaves the others' cores idle.
fn sit_out(shared: &Shared, worker_index: usize) {
    let mut guard = shared.wait_lock.lock().unwrap();
    while worker_index >= shared.limit.load(Ordering::Acquire)
        && !shared.shutdown.load(Ordering::Acquire)
    {
        guard = shared.cv_limit.wait(guard).unwrap();
    }
}

/// Drops a worker's reference to the published job and wakes the caller if
/// it is sleeping at the join barrier.
fn leave_job(shared: &Shared) {
    shared.active.fetch_sub(1, Ordering::SeqCst);
    if shared.caller_waiting.load(Ordering::SeqCst) != 0 {
        let _guard = shared.wait_lock.lock().unwrap();
        shared.cv_done.notify_all();
    }
}

/// One spin step. Returns `true` once `budget` has elapsed since the first
/// clock read, or at once if it is zero (reading the clock only every [`SPIN_CHECK_EVERY`] iterations).
fn spin_exhausted(spins: &mut u32, start: &mut Option<Instant>, budget: Duration) -> bool {
    if budget.is_zero() {
        return true;
    }
    core::hint::spin_loop();
    *spins = spins.wrapping_add(1);
    if !spins.is_multiple_of(SPIN_CHECK_EVERY) {
        return false;
    }
    let now = Instant::now();
    match start {
        None => {
            *start = Some(now);
            false
        }
        Some(t) => now.saturating_duration_since(*t) >= budget,
    }
}

/// Persistent thread-backed [`WorkerPool`]. `workers()` includes the calling
/// thread, so `new(1)` spawns no background threads and runs everything inline.
pub struct ThreadPool {
    workers: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    run_lock: Mutex<()>,
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("workers", &self.workers)
            .finish()
    }
}

impl ThreadPool {
    pub fn new(workers: usize) -> Self {
        Self::start(workers.max(1), &[])
    }

    /// One executor per entry of `cpus`, each bound to its CPU: the calling
    /// thread to `cpus[0]`, so put the fastest first. A CPU that cannot be
    /// used is reported on stderr and that thread stays where it was.
    pub fn pinned(cpus: &[u32]) -> Self {
        if let Some(&first) = cpus.first() {
            affinity::pin_thread(first);
        }
        Self::start(cpus.len().max(1), cpus)
    }

    /// How many threads the next runs use, the caller included, from 1 to the
    /// size of the pool; the others sleep until raised again. Waits for a run
    /// in progress. [`WorkerPool::workers`] reports this number.
    pub fn set_active_workers(&self, active: usize) {
        let active = active.clamp(1, self.workers);
        assert!(
            IN_POOL.get() != Arc::as_ptr(&self.shared) as usize,
            "set_active_workers inside a run of the same pool"
        );
        if self.shared.limit.load(Ordering::Relaxed) == active {
            return;
        }
        let _serialize = self.run_lock.lock().unwrap();
        let _guard = self.shared.wait_lock.lock().unwrap();
        self.shared.limit.store(active, Ordering::Release);
        self.shared.cv_limit.notify_all();
    }

    fn start(workers: usize, cpus: &[u32]) -> Self {
        let shared = Arc::new(Shared {
            spin_ns: AtomicU64::new(WORKER_SPIN.as_nanos() as u64),
            wait_lock: Mutex::new(()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            limit: AtomicUsize::new(workers),
            cv_limit: Condvar::new(),
            next: Line(AtomicUsize::new(0)),
            completed: Line(AtomicUsize::new(0)),
            active: Line(AtomicUsize::new(0)),
            stats: (0..workers).map(|_| WorkerCounters::new()).collect(),
            stats_enabled: AtomicBool::new(true),
            work_epoch: Line(AtomicU64::new(0)),
            next_epoch: AtomicU64::new(0),
            job_ref: AtomicPtr::new(core::ptr::null_mut()),
            n_tasks: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            caller_waiting: AtomicUsize::new(0),
            panic_payload: Mutex::new(None),
        });
        // Eagerly initialise platform condvar internals (macOS std Condvars
        // allocate their pthread object lazily on first wait) so the hot task
        // path never allocates even on the first contended join/park.
        {
            let guard = shared.wait_lock.lock().unwrap();
            let _ = shared
                .cv_work
                .wait_timeout(guard, std::time::Duration::ZERO)
                .unwrap();
            let guard = shared.wait_lock.lock().unwrap();
            let _ = shared
                .cv_done
                .wait_timeout(guard, std::time::Duration::ZERO)
                .unwrap();
        }
        let mut handles = Vec::with_capacity(workers - 1);
        for i in 0..workers - 1 {
            let sh = Arc::clone(&shared);
            let cpu = cpus.get(i + 1).copied();
            let handle = std::thread::Builder::new()
                .name(format!("bmllm-worker-{i}"))
                .spawn(move || {
                    if let Some(cpu) = cpu {
                        affinity::pin_thread(cpu);
                    }
                    worker_loop(sh, i + 1)
                })
                .expect("failed to spawn worker thread");
            handles.push(handle);
        }
        Self {
            workers,
            shared,
            handles,
            run_lock: Mutex::new(()),
        }
    }

    /// How long idle workers spin before they sleep. Longer keeps their cores
    /// clocked up across a wait for an accelerator, at the cost of power.
    pub fn set_worker_spin(&self, spin: std::time::Duration) {
        let ns = u64::try_from(spin.as_nanos()).unwrap_or(u64::MAX);
        self.shared.spin_ns.store(ns, Ordering::Relaxed);
    }

    /// Enables/disables statistics collection at runtime (default: enabled).
    /// When disabled the task path performs no counter stores and no per-task
    /// timing reads. Call between `run`s (e.g. from the benchmark harness).
    pub fn set_stats_enabled(&self, enabled: bool) {
        self.shared.stats_enabled.store(enabled, Ordering::Relaxed);
        if !enabled {
            for counters in self.shared.stats.iter() {
                counters.active.store(false, Ordering::Relaxed);
            }
        }
    }

    pub fn stats_enabled(&self) -> bool {
        self.shared.stats_enabled.load(Ordering::Relaxed)
    }
}

impl ThreadPool {
    /// Spins (time-bounded) and then sleeps on `cv_done` until `done` holds.
    fn wait_join(&self, done: impl Fn(&Shared) -> bool) {
        let shared = &*self.shared;
        let mut spins = 0u32;
        let mut spin_start: Option<Instant> = None;
        while !done(shared) {
            if !spin_exhausted(&mut spins, &mut spin_start, JOIN_SPIN) {
                continue;
            }
            let guard = shared.wait_lock.lock().unwrap();
            if done(shared) {
                break;
            }
            shared.caller_waiting.store(1, Ordering::SeqCst);
            if done(shared) {
                shared.caller_waiting.store(0, Ordering::SeqCst);
                break;
            }
            let _guard = shared.cv_done.wait(guard).unwrap();
            shared.caller_waiting.store(0, Ordering::SeqCst);
            spins = 0;
            spin_start = None;
        }
    }
}

impl WorkerPool for ThreadPool {
    fn workers(&self) -> usize {
        self.shared.limit.load(Ordering::Relaxed)
    }

    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_tasks == 0 {
            return;
        }
        let enabled = self.shared.stats_enabled.load(Ordering::Relaxed);
        assert!(
            IN_POOL.get() != Arc::as_ptr(&self.shared) as usize,
            "WorkerPool::run is not re-entrant"
        );
        let dispatch_start = enabled.then(Instant::now);
        let _serialize = self.run_lock.lock().unwrap();
        // Tasks the caller runs itself are inside the pool too.
        let _in_pool = InPool::enter(&self.shared);
        if self.workers() == 1 {
            let caller = &self.shared.stats[0];
            let mut busy_ns = 0u64;
            let mut panic_payload: Option<Box<dyn Any + Send>> = None;
            if enabled {
                caller.active.store(true, Ordering::Relaxed);
            }
            for i in 0..n_tasks {
                let task = catch_unwind(AssertUnwindSafe(|| {
                    if enabled {
                        let t0 = Instant::now();
                        f(i);
                        t0.elapsed().as_nanos() as u64
                    } else {
                        f(i);
                        0
                    }
                }));
                match task {
                    Ok(ns) => busy_ns = busy_ns.saturating_add(ns),
                    Err(payload) => {
                        if panic_payload.is_none() {
                            panic_payload = Some(payload);
                        }
                    }
                }
            }
            if enabled {
                caller.active.store(false, Ordering::Relaxed);
                caller.runs.fetch_add(1, Ordering::Relaxed);
                caller.tasks.fetch_add(n_tasks as u64, Ordering::Relaxed);
                caller.busy_ns.fetch_add(busy_ns, Ordering::Relaxed);
            }
            drop(_serialize);
            if let Some(payload) = panic_payload {
                resume_unwind(payload);
            }
            return;
        }
        let ptr: *const (dyn Fn(usize) + Sync) = f;
        // SAFETY: the `'static` lifetime is erased for storage only. `run`
        // holds `&self`/`f` alive (including the stack `job` below) and waits
        // until no worker holds a reference (`active == 0`) before returning, so the
        // trait object is never accessed past `f`'s real lifetime.
        let ptr: *const (dyn Fn(usize) + Sync + 'static) = unsafe { core::mem::transmute(ptr) };
        let job = JobRef(ptr);
        let epoch = self
            .shared
            .next_epoch
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        self.shared.next.store(0, Ordering::Relaxed);
        self.shared.completed.store(0, Ordering::Relaxed);
        self.shared.n_tasks.store(n_tasks, Ordering::Relaxed);
        self.shared
            .job_ref
            .store(&job as *const JobRef as *mut JobRef, Ordering::Release);
        self.shared.work_epoch.store(epoch, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.wait_lock.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        let dispatch_ns = dispatch_start
            .map(|t| t.elapsed().as_nanos() as u64)
            .unwrap_or(0);
        let caller = &self.shared.stats[0];
        if enabled {
            caller.active.store(true, Ordering::Relaxed);
        }
        let mut tasks = 0u64;
        let mut busy_ns = 0u64;
        loop {
            let idx = self.shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            let task = catch_unwind(AssertUnwindSafe(|| {
                if enabled {
                    let t0 = Instant::now();
                    f(idx);
                    t0.elapsed().as_nanos() as u64
                } else {
                    f(idx);
                    0
                }
            }));
            match task {
                Ok(ns) => busy_ns = busy_ns.saturating_add(ns),
                Err(payload) => record_panic(&self.shared, payload),
            }
            tasks += 1;
            let done = self.shared.completed.fetch_add(1, Ordering::SeqCst) + 1;
            if done == n_tasks && self.shared.caller_waiting.load(Ordering::SeqCst) != 0 {
                let _guard = self.shared.wait_lock.lock().unwrap();
                self.shared.cv_done.notify_all();
            }
        }
        if enabled {
            caller.active.store(false, Ordering::Relaxed);
        }
        let wait_start = enabled.then(Instant::now);
        // Phase 1: every task finished (outputs are complete).
        self.wait_join(|sh| sh.completed.load(Ordering::SeqCst) >= n_tasks);
        // Phase 2: retract the job, then wait only for workers that took a
        // reference to it. Workers still asleep never touch it: they read the
        // cleared pointer when they wake. The `job_ref` store and `active`
        // load are SeqCst to pair with the worker's `active` increment and
        // `job_ref` load (Dekker); `completed`, `active` and `caller_waiting`
        // likewise stay SeqCst so the sleep/notify handshake in `wait_join`
        // cannot miss a wake-up (AArch64 LDAPR-after-STLR, see 5182086).
        self.shared
            .job_ref
            .store(core::ptr::null_mut(), Ordering::SeqCst);
        self.wait_join(|sh| sh.active.load(Ordering::SeqCst) == 0);
        if enabled {
            let wait_ns = wait_start
                .map(|t| t.elapsed().as_nanos() as u64)
                .unwrap_or(0);
            caller.runs.fetch_add(1, Ordering::Relaxed);
            caller.tasks.fetch_add(tasks, Ordering::Relaxed);
            caller.busy_ns.fetch_add(busy_ns, Ordering::Relaxed);
            caller.wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
            caller.dispatch_ns.fetch_add(dispatch_ns, Ordering::Relaxed);
        }
        // Every worker has left the job and the stack frame is still alive,
        // so it is now safe to resume the first task panic on the caller.
        let panic_payload = self.shared.panic_payload.lock().unwrap().take();
        drop(_serialize);
        if let Some(payload) = panic_payload {
            resume_unwind(payload);
        }
    }

    fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
        let n = out.len().min(self.workers);
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            let dispatch = if i == 0 {
                Some(self.shared.stats[0].dispatch_ns.load(Ordering::Relaxed))
            } else {
                None
            };
            *slot = self.shared.stats[i].stat(i as u16, dispatch);
        }
        n
    }

    fn reset_worker_stats(&self) {
        for counters in self.shared.stats.iter() {
            counters.reset();
        }
    }

    fn inline_work_threshold(&self) -> u64 {
        HOSTED_INLINE_WORK_THRESHOLD
    }

    fn run_chunked(
        &self,
        data: &mut [f32],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked: chunk_len must be > 0");
        let n = data.len() / chunk_len;
        if n <= 1 || self.workers() == 1 {
            for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
                f(i, chunk);
            }
            return;
        }
        let base = ChunkBase(data.as_mut_ptr());
        self.run(n, &|i| {
            debug_assert!(i < n);
            // SAFETY: `run` calls this exactly once per `i in 0..n`, so each
            // range `[i*chunk_len, (i+1)*chunk_len)` is handed out once; the
            // ranges are disjoint and lie inside `data` because
            // `n * chunk_len <= data.len()`. `data` is exclusively borrowed
            // for this whole call and `run` returns only after every task
            // has returned, so no chunk outlives the borrow or aliases it.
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
        if n <= 1 || self.workers() == 1 {
            for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
                f(i, chunk);
            }
            return;
        }
        let base = ChunkBase(data.as_mut_ptr());
        self.run(n, &|i| {
            debug_assert!(i < n);
            // SAFETY: `run` calls this exactly once per `i in 0..n`, so each
            // range `[i*chunk_len, (i+1)*chunk_len)` is handed out once; the
            // ranges are disjoint and lie inside `data` because
            // `n * chunk_len <= data.len()`. `data` is exclusively borrowed
            // for this whole call and `run` returns only after every task
            // has returned, so no chunk outlives the borrow or aliases it.
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(base.get().add(i * chunk_len), chunk_len)
            };
            f(i, chunk);
        });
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

// SAFETY: `ChunkBase` is only used inside `ThreadPool::run_chunked`, where
// each task derives a disjoint sub-slice from it (see the SAFETY comment
// there) while the caller keeps the `&mut [f32]` borrow alive.
unsafe impl<T> Sync for ChunkBase<T> {}
// SAFETY: as above.
unsafe impl<T> Send for ChunkBase<T> {}

/// Hosted fork-join dispatch (thread wake/join) costs microseconds; below
/// this many multiply-adds a matvec is faster inline on the caller.
pub const HOSTED_INLINE_WORK_THRESHOLD: u64 = 500_000;

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let _guard = self.shared.wait_lock.lock().unwrap();
            self.shared.shutdown.store(true, Ordering::SeqCst);
            self.shared
                .job_ref
                .store(core::ptr::null_mut(), Ordering::Release);
            let epoch = self
                .shared
                .next_epoch
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            self.shared.work_epoch.store(epoch, Ordering::SeqCst);
            self.shared.cv_work.notify_all();
            self.shared.cv_limit.notify_all();
            self.shared.cv_done.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

// ------------------------------------------------------------- cpu topology

/// Hosted CPU topology. On Linux, core ids, MIDR part names, cpufreq policy
/// cluster ids and `cpuinfo_max_freq` are read from sysfs where present, and
/// missing files leave the corresponding `CoreInfo` fields `None`. On macOS
/// only the logical CPU count/index is reliable from std (no part, cluster or
/// frequency fields are guessed); both are bounded by the caller's slice.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostCpuTopology;

#[cfg(target_os = "linux")]
fn linux_core_info(cpu: u16) -> CoreInfo {
    use telemetry::topology::{parse_khz, parse_midr_part};
    let base = format!("/sys/devices/system/cpu/cpu{cpu}");
    let part = std::fs::read_to_string(format!("{base}/regs/identification/midr_el1"))
        .ok()
        .and_then(|text| parse_midr_part(&text));
    let max_khz = std::fs::read_to_string(format!("{base}/cpufreq/cpuinfo_max_freq"))
        .ok()
        .and_then(|text| parse_khz(&text));
    let cluster = std::fs::read_link(format!("{base}/cpufreq"))
        .ok()
        .and_then(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("policy"))
                .and_then(|id| id.parse::<u16>().ok())
        });
    CoreInfo {
        cpu,
        mpidr: None,
        cluster,
        part,
        max_khz,
    }
}

impl CpuTopology for HostCpuTopology {
    fn cores(&self, out: &mut [CoreInfo]) -> usize {
        if out.is_empty() {
            return 0;
        }
        #[cfg(target_os = "linux")]
        {
            let mut cpus = [0u16; 64];
            let mut count = 0usize;
            for path in [
                "/sys/devices/system/cpu/present",
                "/sys/devices/system/cpu/possible",
            ] {
                if let Ok(text) = std::fs::read_to_string(path) {
                    count = telemetry::topology::parse_cpu_list(&text, &mut cpus);
                    if count > 0 {
                        break;
                    }
                }
            }
            if count == 0 {
                let n = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(cpus.len());
                for (i, slot) in cpus.iter_mut().enumerate().take(n) {
                    *slot = i as u16;
                }
                count = n;
            }
            let written = out.len().min(count);
            for (i, slot) in out.iter_mut().enumerate().take(written) {
                *slot = linux_core_info(cpus[i]);
            }
            written
        }
        #[cfg(not(target_os = "linux"))]
        {
            let n = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let written = out.len().min(n);
            for (i, slot) in out.iter_mut().enumerate().take(written) {
                *slot = CoreInfo {
                    cpu: i as u16,
                    ..CoreInfo::default()
                };
            }
            written
        }
    }
}

/// Hosted current-frequency observer. Linux reads `cpufreq/scaling_cur_freq`
/// (falling back to `cpuinfo_cur_freq`) when present; macOS has no
/// dependency-free reliable query, so every read is `None` (`N/A`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HostCpuFrequency;

impl CpuFrequency for HostCpuFrequency {
    fn current_khz(&self, cpu: usize) -> Option<u32> {
        #[cfg(target_os = "linux")]
        {
            use telemetry::topology::parse_khz;
            let base = format!("/sys/devices/system/cpu/cpu{cpu}");
            for file in ["cpufreq/scaling_cur_freq", "cpufreq/cpuinfo_cur_freq"] {
                if let Ok(text) = std::fs::read_to_string(format!("{base}/{file}")) {
                    if let Some(khz) = parse_khz(&text) {
                        return Some(khz);
                    }
                }
            }
            None
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cpu;
            None
        }
    }
}

/// Whether the Q4_K / Q6_K matrices are interleaved wherever the Q4_0 / Q8_0
/// repack applies: yes, unless `BMLLM_KREPACK=0`.
pub fn krepack_enabled() -> bool {
    std::env::var_os("BMLLM_KREPACK").is_none_or(|v| v != "0")
}
