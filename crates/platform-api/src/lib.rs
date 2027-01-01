//! Platform contract shared by every baremetal.llm execution environment.
//!
//! This crate is `no_std`, has no dependencies and contains no `unsafe`.
//! Platforms (hosted, Android, QEMU `virt`, Alioth) implement these traits;
//! the inference core, benchmark runner and TUI only consume them.
#![no_std]
#![forbid(unsafe_code)]

pub mod board;

/// Where the engine is actually executing. Never mislabel one as another:
/// this value is copied verbatim into every benchmark record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootEnvironment {
    /// Hosted process on macOS (development only).
    MacosHosted,
    /// Hosted process on a Linux kernel (not Android).
    LinuxHosted,
    /// Process inside an Android app (ART + Linux kernel).
    AndroidHosted,
    /// Freestanding kernel under QEMU `virt` emulation.
    QemuVirt,
    /// Running as a UEFI application with boot services still active.
    UefiApplication,
    /// Freestanding kernel entered from UEFI, after `ExitBootServices`.
    UefiExitedBootServices,
    /// Freestanding kernel loaded directly by the vendor bootloader
    /// (e.g. Qualcomm ABL `fastboot boot`) on physical hardware.
    PhysicalBareMetal,
}

impl BootEnvironment {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacosHosted => "macos-hosted",
            Self::LinuxHosted => "linux-hosted",
            Self::AndroidHosted => "android-hosted",
            Self::QemuVirt => "qemu-virt",
            Self::UefiApplication => "uefi-application",
            Self::UefiExitedBootServices => "uefi-exited-boot-services",
            Self::PhysicalBareMetal => "physical-bare-metal",
        }
    }
}

/// CPU features detected at runtime (never assumed from the target triple).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub neon: bool,
    /// FEAT_FP16 half-precision arithmetic (`fphp`/`asimdhp`).
    pub fp16: bool,
    /// FEAT_DotProd (`SDOT`/`UDOT`).
    pub dotprod: bool,
    /// FEAT_I8MM (`SMMLA`). Absent on Snapdragon 870.
    pub i8mm: bool,
    pub sve: bool,
}

/// Static description of the running platform.
#[derive(Clone, Copy, Debug)]
pub struct PlatformInfo {
    /// e.g. "qemu-virt", "xiaomi-alioth", "android:alioth".
    pub device: &'static str,
    pub boot_env: BootEnvironment,
    pub cpu_features: CpuFeatures,
    /// Number of CPUs usable as inference workers (including the caller).
    pub cpu_count: usize,
    /// Total RAM the platform owns, in bytes (`None` if unknown).
    pub ram_total_bytes: Option<u64>,
}

/// Monotonic clock. Must never go backwards.
pub trait Clock {
    fn now_ns(&self) -> u64;
}

/// Diagnostic text output (UART, logcat, stderr).
pub trait Console {
    fn write_str(&mut self, s: &str);
}

/// Default plausibility bounds for a bare-metal CPU temperature reading.
pub const CPU_TEMP_MIN_MILLICELSIUS: i32 = -20_000;
pub const CPU_TEMP_MAX_MILLICELSIUS: i32 = 125_000;

/// Optional temperature source. Return `None` when no validated sensor exists:
/// callers display "N/A" and thermal-gated work refuses to run.
pub trait ThermalSensor {
    fn read_millicelsius(&self) -> Option<i32>;
}

/// Where a board's own limits differ from the shared ones, in 1/1000 C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalLimits {
    pub warn: i32,
    /// The board lowers its clock by itself to stay below this.
    pub throttle: i32,
    /// A reply stops here.
    pub max: i32,
    /// Work goes on below this.
    pub resume_below: i32,
}

/// Optional CPU frequency source.
pub trait CpuFrequency {
    fn current_khz(&self, cpu: usize) -> Option<u32>;

    /// Frequency of the CPU core currently executing the caller, when the
    /// source can identify that core. The default returns `None` (unknown):
    /// callers record the frequency as unavailable instead of substituting
    /// another core's reading.
    fn current_khz_this_core(&self) -> Option<u32> {
        None
    }
}

/// Fork-join parallelism for data-parallel kernels.
///
/// `run(n, f)` calls `f(i)` exactly once for every `i in 0..n`, possibly
/// concurrently on different CPUs, and returns only after every call has
/// returned. Implementations must establish happens-before between the
/// caller's writes before `run` and all `f(i)`, and between all `f(i)` and the
/// caller after `run` returns.
pub trait WorkerPool: Sync {
    /// Total number of concurrent executors, including the calling thread.
    fn workers(&self) -> usize;
    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync));

    /// [`WorkerPool::run`], with `here` called exactly once on the calling
    /// thread while other workers may already be taking tasks: for work that
    /// cannot move to another core, such as a storage read. Returns after both.
    /// Neither may use the pool. The default runs `here` first.
    fn run_beside(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync), here: &mut dyn FnMut()) {
        here();
        self.run(n_tasks, f);
    }

    /// Copies measured per-worker activity counters into `out` (one entry
    /// per worker, index 0 = the calling thread) and returns how many were
    /// written. The default reports nothing (callers display N/A). These are
    /// *engine worker* counters, never whole-system CPU utilisation.
    fn worker_stats(&self, _out: &mut [WorkerStat]) -> usize {
        0
    }

    /// Zeroes the counters reported by [`WorkerPool::worker_stats`].
    fn reset_worker_stats(&self) {}

    /// Minimum data-parallel work (`tokens * rows * cols` multiply-adds for a
    /// matvec) below which a caller should run the work inline on the calling
    /// thread instead of paying fork-join dispatch. The default `0` always
    /// uses the pool when there is more than one task; pools whose dispatch
    /// is relatively expensive (e.g. hosted condvars) return a positive
    /// threshold. This is an additive, defaulted extension used by
    /// `inference-core::matmul_pooled`; it changes scheduling only, not
    /// numerical results.
    fn inline_work_threshold(&self) -> u64 {
        0
    }

    /// Splits `data` into `n = data.len() / chunk_len` disjoint chunks of
    /// `chunk_len` elements (any remainder is left untouched) and calls
    /// `f(i, chunk_i)` exactly once for every `i in 0..n`, possibly
    /// concurrently, with the same happens-before guarantees as
    /// [`WorkerPool::run`]. Gives each task private mutable scratch without
    /// `unsafe` in callers. Callers should use at most [`WorkerPool::workers`]
    /// chunks. The default runs the chunks serially on the caller; a pool
    /// that runs tasks in parallel overrides it.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_len == 0`.
    fn run_chunked(
        &self,
        data: &mut [f32],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked: chunk_len must be > 0");
        for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
    }

    /// [`WorkerPool::run_chunked`] for bytes, such as quantized rows.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_len == 0`.
    fn run_chunked_bytes(
        &self,
        data: &mut [u8],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked_bytes: chunk_len must be > 0");
        for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
    }
}

/// Measured activity of one pool worker since the last reset.
///
/// All durations come from the platform monotonic clock; a pool that cannot
/// measure a field leaves it `None`. Collecting these must not materially
/// change the measured workload (no locks or allocation on the task path).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerStat {
    /// Pool-local worker index (0 = the thread that calls `run`).
    pub worker: u16,
    /// Logical CPU the worker is pinned to, if the platform knows it.
    pub cpu: Option<u16>,
    /// Number of `run` calls this worker took part in.
    pub runs: u64,
    /// Number of task indices `f(i)` this worker executed.
    pub tasks: u64,
    /// Time spent inside `f(i)` (compute).
    pub busy_ns: Option<u64>,
    /// Time spent waiting for work or at the join barrier (synchronisation).
    pub wait_ns: Option<u64>,
    /// Time spent publishing work / waking workers (caller-side overhead).
    pub dispatch_ns: Option<u64>,
    /// Whether the worker is executing a task at the moment of sampling.
    pub active: bool,
}

/// One CPU core, described only from reliable platform information
/// (FDT/MPIDR/MIDR on bare metal, sysfs on Android). Unknown fields are
/// `None`; never fill them from assumed SoC tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreInfo {
    /// Logical CPU index as used by [`CpuFrequency::current_khz`].
    pub cpu: u16,
    pub mpidr: Option<u64>,
    /// Frequency/cluster domain id when discovered (e.g. cpufreq policy).
    pub cluster: Option<u16>,
    /// Core part name decoded from MIDR (e.g. "Cortex-A77").
    pub part: Option<&'static str>,
    pub max_khz: Option<u32>,
}

/// Optional CPU topology source.
pub trait CpuTopology {
    /// Writes discovered cores into `out`, returning how many were written.
    fn cores(&self, out: &mut [CoreInfo]) -> usize;
}

/// Single-threaded pool: runs every task inline.
#[derive(Debug, Default, Clone, Copy)]
pub struct InlinePool;

impl WorkerPool for InlinePool {
    fn workers(&self) -> usize {
        1
    }
    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n_tasks {
            f(i);
        }
    }
}

// ----------------------------------------------------------------- display

/// Pixel layout of a linear framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// 32-bit little-endian, bytes in memory B,G,R,X (`a8r8g8b8`/`x8r8g8b8`).
    Xrgb8888,
    /// 32-bit little-endian, bytes in memory R,G,B,X (`x8b8g8r8`).
    Xbgr8888,
    /// 16-bit `r5g6b5`.
    Rgb565,
    /// 32-bit little-endian, ten bits a colour (`x2r10g10b10`).
    Xrgb2101010,
}

impl PixelFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Xrgb8888 | Self::Xbgr8888 | Self::Xrgb2101010 => 4,
            Self::Rgb565 => 2,
        }
    }
}

/// Logical orientation of the panel relative to its scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Rotation {
    #[default]
    R0,
    R90,
    R180,
    R270,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramebufferInfo {
    pub width: u32,
    pub height: u32,
    /// Bytes between the starts of consecutive rows (>= width * bpp).
    pub stride_bytes: u32,
    pub format: PixelFormat,
}

/// Axis-aligned rectangle in pixels; `x + w <= width`, `y + h <= height`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// A CPU-writable linear framebuffer.
///
/// Rendering code draws into `pixels_mut()` (a back buffer or the scanout
/// buffer itself) and then calls `present(dirty)` so the platform can copy the
/// dirty region and/or perform cache maintenance so the display engine sees it.
pub trait Framebuffer {
    fn info(&self) -> FramebufferInfo;
    /// `info().stride_bytes * info().height` bytes.
    fn pixels_mut(&mut self) -> &mut [u8];
    fn present(&mut self, dirty: Rect);
}

// ------------------------------------------------------------------- input

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchPhase {
    Down,
    Move,
    Up,
}

/// Hardware or emulated keys. Printable characters arrive as `Char`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    Tab,
    Escape,
    /// Physical side buttons.
    VolumeUp,
    VolumeDown,
    Power,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputEvent {
    /// Touch contact in *framebuffer pixel coordinates* (already transformed
    /// from controller coordinates and rotation by the driver/platform).
    Touch {
        slot: u8,
        phase: TouchPhase,
        x: u32,
        y: u32,
        t_ns: u64,
    },
    Key {
        key: Key,
        pressed: bool,
        t_ns: u64,
    },
}

/// Non-blocking event source. `poll` pushes every pending event into `sink`
/// and returns promptly (bounded work).
pub trait InputSource {
    fn poll(&mut self, sink: &mut dyn FnMut(InputEvent));
}

// ----------------------------------------------------------------- storage

/// Read-only model blob provided by the platform: memory-mapped file
/// (hosted/Android), image embedded in the kernel, or a RAM-loaded region.
pub trait ModelStore {
    /// Number of models available.
    fn count(&self) -> usize;
    /// Display name of model `i`.
    fn name(&self, i: usize) -> &str;
    /// Whole GGUF file of model `i`. The slice lives as long as the store.
    fn bytes(&self, i: usize) -> Option<&[u8]>;
    /// Lets `f` rewrite the bytes of model `i` in place, for a loader that puts
    /// the weights in another order. Only a store that owns writable memory and
    /// has not handed out the bytes yet does this; others return `false`
    /// without calling `f`.
    fn rewrite(&self, _i: usize, _f: &mut dyn FnMut(&mut [u8])) -> bool {
        false
    }
    /// Borrow the display name and bytes together if this model exists.
    fn entry(&self, i: usize) -> Option<(&str, &[u8])> {
        self.bytes(i).map(|bytes| (self.name(i), bytes))
    }
}

/// Sink for exported results (file, logcat/serial dump, USB).
pub trait ResultSink {
    /// Persist `data` under `name`. Returns `false` if unsupported/failed.
    fn export(&mut self, name: &str, data: &[u8]) -> bool;

    /// Optional human-readable outcome of the last `export` call, for UIs
    /// that must not overclaim (e.g. `sent via serial (123 bytes,
    /// crc32=0x...)`). Additive default: `None` (callers use their own
    /// generic exported/failed wording).
    fn last_export_status(&self) -> Option<&str> {
        None
    }
}
