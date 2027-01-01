//! `--gpu`: the model file mapped instead of read, and its large matmuls run
//! on the A650 through KGSL (`crates/gpu-offload`,
//! `docs/phase26/GPU-OFFLOAD.md`). Off unless asked for.

#[cfg(all(unix, target_pointer_width = "64"))]
use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;

use crate::affinity::Affinity;
use compute::Phase;

/// `--prefill-backend` and `--decode-backend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseBackend {
    Cpu,
    Gpu,
    /// GPU and CPU rows of each matrix at once.
    Share,
    /// What measurements favour (`docs/phase26/GPU-SESSION-11.md`): for a
    /// `TQ1_0` model both phases shared, on the fast cores with the clock
    /// held (prefill only with the 2-bit layout); else the CPU.
    Auto,
}

/// `--gpu-ternary`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TernaryChoice {
    Tq1,
    T2,
    /// The 2-bit layout when its weights are admitted, else `TQ1_0`'s own.
    #[default]
    Auto,
}

impl TernaryChoice {
    /// The layout for this model, given the memory `available`.
    pub fn pick<D>(
        self,
        backend: &gpu_offload::GpuBackend<'_, D>,
        model: &inference_core::Model<'_>,
        available: Option<u64>,
    ) -> gpu_offload::Ternary
    where
        D: kgsl::gpu::Device + Send,
        D::Buf: Send,
    {
        use gpu_offload::Ternary;
        match self {
            TernaryChoice::Tq1 => Ternary::Tq1,
            TernaryChoice::T2 => Ternary::T2,
            TernaryChoice::Auto => {
                match admit_model(backend, model, Ternary::T2, available, None) {
                    Ok(()) => Ternary::T2,
                    Err(e) => {
                        eprintln!("gpu: the 2-bit layout does not fit, using tq1: {e}");
                        Ternary::Tq1
                    }
                }
            }
        }
    }
}

/// The GPU options of `run` and `bench`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOptions {
    /// Also offload `Q4_0` and `Q8_0`, which the GPU runs slower than the CPU.
    pub all: bool,
    /// Compare every offloaded matmul with the CPU and exit at a difference.
    pub check: bool,
    pub max_clock: bool,
    /// `--gpu` or one of the flags that imply it.
    pub all_phases: bool,
    /// `--gpu-share`: percent of each matrix's rows on the GPU.
    pub share: Option<u8>,
    /// `--gpu-head-share`: percent of a `Q3_K` output head's rows on the
    /// GPU, apart from the other shares. 0 (the default): the CPU computes it.
    pub head_share: u8,
    pub prefill: Option<PhaseBackend>,
    pub decode: Option<PhaseBackend>,
    /// The same as `share`, for one phase.
    pub prefill_share: Option<u8>,
    pub decode_share: Option<u8>,
    /// Keep records for `--gpu-stats`.
    pub record: bool,
    /// Give the CPU interleaved copies of the `Q4_0` and `Q8_0` rows it
    /// computes ([`interleave_model`]). Set by the command when its own
    /// backend has the DotProd kernels and the file was not repacked.
    pub interleave: bool,
    /// `--affinity`; without it `auto` on Android, and elsewhere the fast
    /// cores only for `auto`'s sharing.
    pub affinity: Option<Affinity>,
    /// `--gpu-ternary`.
    pub layout: TernaryChoice,
    /// `--gpu-loads`: weight loads for T2 and Q4_0 kernels.
    pub loads: gpu_offload::Loads,
    /// `--worker-spin`: microseconds idle pool workers spin before sleeping.
    pub worker_spin_us: Option<u32>,
    /// `--gpu-balance`: move each matrix's share towards no waiting.
    pub balance: bool,
    /// Whether the model has `TQ1_0` matrices, for `auto`
    /// ([`GpuOptions::for_model`]).
    pub ternary: bool,
    /// `--gpu-spin`: milliseconds to poll for completion before sleeping.
    pub spin_ms: Option<u16>,
}

impl GpuOptions {
    /// Handle one command line flag; `Ok(false)`: not a GPU flag.
    pub fn flag(
        &mut self,
        name: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        let percent = |text: String| {
            text.parse::<u8>()
                .ok()
                .filter(|&p| p <= 100)
                .ok_or_else(|| format!("invalid {name}: 0 to 100"))
        };
        let backend = |text: String| match text.as_str() {
            "cpu" => Ok(PhaseBackend::Cpu),
            "gpu" => Ok(PhaseBackend::Gpu),
            "share" => Ok(PhaseBackend::Share),
            "auto" => Ok(PhaseBackend::Auto),
            "hvx" => Err(format!(
                "{name} hvx: unavailable, there is no HVX backend in this build"
            )),
            other => Err(format!("invalid {name}: {other} (cpu|gpu|share|auto|hvx)")),
        };
        match name {
            "--affinity" => {
                self.affinity = Some(match value()?.as_str() {
                    "fast" => Affinity::Fast,
                    "none" => Affinity::None,
                    "auto" => Affinity::Auto,
                    other => return Err(format!("invalid {name}: {other} (auto|fast|none)")),
                });
            }
            "--worker-spin" => {
                let text = value()?;
                let us = text
                    .parse()
                    .map_err(|_| format!("invalid {name}: {text}"))?;
                self.worker_spin_us = Some(us);
            }
            "--gpu-ternary" => {
                self.layout = match value()?.as_str() {
                    "tq1" => TernaryChoice::Tq1,
                    "t2" => TernaryChoice::T2,
                    "auto" => TernaryChoice::Auto,
                    other => return Err(format!("invalid {name}: {other} (tq1|t2|auto)")),
                };
            }
            "--gpu-loads" => {
                use gpu_offload::Loads;
                self.loads = match value()?.as_str() {
                    "texel" => Loads::Texel,
                    "q4-texel" => Loads::Q4Texel,
                    "global" => Loads::Global,
                    "texel-batches" => Loads::TexelBatches,
                    other => {
                        return Err(format!(
                            "invalid {name}: {other} (texel|global|texel-batches|q4-texel)"
                        ))
                    }
                };
            }
            "--gpu" => self.all_phases = true,
            "--gpu-balance" => (self.all_phases, self.balance) = (true, true),
            "--gpu-all" => (self.all_phases, self.all) = (true, true),
            "--gpu-check" => (self.all_phases, self.check) = (true, true),
            "--gpu-max-clock" => (self.all_phases, self.max_clock) = (true, true),
            "--gpu-spin" => {
                let text = value()?;
                let ms = text
                    .parse()
                    .map_err(|_| format!("invalid {name}: {text}"))?;
                (self.all_phases, self.spin_ms) = (true, Some(ms));
            }
            "--gpu-share" => (self.all_phases, self.share) = (true, Some(percent(value()?)?)),
            "--gpu-head-share" => (self.all_phases, self.head_share) = (true, percent(value()?)?),
            "--prefill-gpu-share" => self.prefill_share = Some(percent(value()?)?),
            "--decode-gpu-share" => self.decode_share = Some(percent(value()?)?),
            "--prefill-backend" => self.prefill = Some(backend(value()?)?),
            "--decode-backend" => self.decode = Some(backend(value()?)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Percent of each offloaded matrix's rows for the GPU in `phase`.
    ///
    /// A phase with no `--*-backend` gets the whole GPU (or `--gpu-share`)
    /// when a `--gpu...` flag is given, and the CPU otherwise.
    pub fn percent(&self, phase: Phase) -> u8 {
        self.percent_with(phase, gpu_offload::Ternary::T2)
    }

    /// [`Self::percent`] once the layout of the `TQ1_0` rows is known: `auto`
    /// shares prefill only with the 2-bit layout.
    pub fn percent_with(&self, phase: Phase, layout: gpu_offload::Ternary) -> u8 {
        let (backend, own) = self.asked(phase);
        match backend {
            None if self.all_phases => own.or(self.share).unwrap_or(100),
            None | Some(PhaseBackend::Cpu) => 0,
            Some(PhaseBackend::Auto) if !self.ternary => 0,
            // `--gpu-share`, or a phase's own, gives both phases one share.
            Some(PhaseBackend::Auto) => own.or(self.share).unwrap_or(match (phase, layout) {
                (Phase::Prefill, gpu_offload::Ternary::T2) => AUTO_PREFILL,
                // Session 8: nothing gained with `tq1`'s own layout.
                (Phase::Prefill, gpu_offload::Ternary::Tq1) => 0,
                (Phase::Decode, gpu_offload::Ternary::T2) => AUTO_DECODE,
                (Phase::Decode, gpu_offload::Ternary::Tq1) => AUTO_DECODE_TQ1,
            }),
            Some(PhaseBackend::Gpu) => 100,
            Some(PhaseBackend::Share) => own.or(self.share).unwrap_or(50),
        }
    }

    fn asked(&self, phase: Phase) -> (Option<PhaseBackend>, Option<u8>) {
        match phase {
            Phase::Prefill => (self.prefill, self.prefill_share),
            Phase::Decode => (self.decode, self.decode_share),
        }
    }

    /// Whether the GPU may be wanted, before the model is known.
    pub fn enabled(&self) -> bool {
        [Phase::Prefill, Phase::Decode]
            .into_iter()
            .any(|p| self.percent(p) > 0 || self.asked(p).0 == Some(PhaseBackend::Auto))
    }

    /// The options for a model: what `auto` means is settled. The measured
    /// shared decode held the GPU clock, so `auto` asks for that too.
    pub fn for_model(mut self, model: &inference_core::Model<'_>) -> GpuOptions {
        let mut ternary = false;
        // The walk only fails if the closure does.
        let _ = model.for_each_offload_matrix(&mut |m| {
            ternary |= m.ty() == compute::GgmlType::TQ1_0;
            Ok(())
        });
        self.ternary = ternary;
        self.max_clock |= self.auto_shares();
        self
    }

    /// Set this thread's cores, before the worker pool starts, and return the
    /// pool's size. `gpu`: whether the GPU is in use.
    pub fn place(&self, gpu: bool, workers: Option<usize>) -> usize {
        let choice = self.affinity.unwrap_or(if cfg!(target_os = "android") {
            Affinity::Auto
        } else if gpu && self.auto_shares() {
            Affinity::Fast
        } else {
            Affinity::None
        });
        let cores = match choice {
            Affinity::None => None,
            Affinity::Fast => crate::affinity::pin_fast()
                .map_err(|e| eprintln!("affinity: not set: {e}"))
                .ok(),
            Affinity::Auto => crate::affinity::pin_auto(workers),
        };
        if let Some(cores) = cores {
            let workers = workers.unwrap_or(cores.len()).max(1);
            eprintln!("affinity: cores {cores:?}, {workers} workers");
            return workers;
        }
        workers.unwrap_or_else(crate::default_workers).max(1)
    }

    /// Whether `auto` chose the GPU.
    pub fn auto_shares(&self) -> bool {
        let auto = Some(PhaseBackend::Auto);
        self.ternary && (self.prefill == auto || self.decode == auto)
    }

    /// What `auto` chose, to tell the user.
    pub fn auto_note(&self) -> Option<&'static str> {
        let auto = Some(PhaseBackend::Auto);
        (self.prefill == auto || self.decode == auto).then_some(if self.auto_shares() {
            "gpu: auto: TQ1_0 model, the asked phases are shared with the GPU"
        } else {
            "gpu: auto chose the CPU"
        })
    }
}

/// `auto`'s shares of a `TQ1_0` matmul, percent (GPU sessions 8, 11 and 12).
const AUTO_PREFILL: u8 = 60;
const AUTO_DECODE: u8 = 80;
const AUTO_DECODE_TQ1: u8 = 50;
/// GPU memory is refused when it would leave less than this available.
pub const GPU_RESERVE_BYTES: u64 = 1 << 30;

/// `MemAvailable` in bytes, where the system says.
fn mem_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    line.trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Refuse, before anything is allocated, weights that do not fit in
/// `available` bytes with [`GPU_RESERVE_BYTES`] to spare. `None`: unknown,
/// nothing is refused.
pub fn admit_model<D>(
    backend: &gpu_offload::GpuBackend<'_, D>,
    model: &inference_core::Model<'_>,
    ternary: gpu_offload::Ternary,
    available: Option<u64>,
    copy_share: Option<u8>,
) -> Result<(), String>
where
    D: kgsl::gpu::Device + Send,
    D::Buf: Send,
{
    let Some(available) = available else {
        return Ok(());
    };
    // A matrix is met in both walks and counted once.
    let mut planned = std::collections::HashMap::new();
    let mut count = |w: &compute::WeightMatrix<'_>| {
        let gpu = backend.planned_bytes(w, ternary);
        // The CPU's interleaved copy ([`interleave_model`]): the rows the GPU
        // does not compute in both phases.
        let copy = copy_share
            .filter(|_| matches!(w.ty(), compute::GgmlType::Q4_0 | compute::GgmlType::Q8_0))
            .map_or(0, |share| {
                let rows = if gpu == 0 {
                    0
                } else {
                    gpu_offload::share_of(w.rows(), share)
                };
                ((w.rows() - rows) * w.row_bytes()) as u64
            });
        planned.insert((w.data().as_ptr() as usize, w.data().len()), gpu + copy);
    };
    model
        .for_each_offload_matrix(&mut |m| {
            count(m);
            Ok(())
        })
        .map_err(|e| format!("{e:?}"))?;
    model.for_each_shared_input(&mut |mats| mats.iter().for_each(|m| count(m)));
    let need: u64 = planned.values().sum();
    if need.saturating_add(GPU_RESERVE_BYTES) > available {
        return Err(format!(
            "the weights need {need} bytes of memory (GPU and CPU copy) and {GPU_RESERVE_BYTES} are kept free, \
             but only {available} bytes are available"
        ));
    }
    Ok(())
}

/// `--gpu-check` passes only if the GPU stayed on and words were compared.
pub fn check_outcome(options: &GpuOptions, gpu: Option<&Gpu<'_>>) -> Result<(), String> {
    if !options.check {
        return Ok(());
    }
    let Some(gpu) = gpu else {
        return Err("gpu-check: the GPU was not used".into());
    };
    if gpu.off() {
        return Err("gpu-check: the GPU was turned off".into());
    }
    if gpu.stats().checked_words == 0 {
        return Err("gpu-check: nothing was checked".into());
    }
    Ok(())
}

pub fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Prefill => "prefill",
        Phase::Decode => "decode",
    }
}

/// A GGML type id's name.
pub fn type_name(id: u32) -> &'static str {
    compute::GgmlType::from_id(id).map_or("?", |t| t.name())
}

/// A model file's bytes: read into memory, or (with `--gpu`) mapped, so that
/// the pages of matrices copied to the GPU can be dropped and are read from
/// the file again only if the CPU needs them.
#[derive(Debug)]
pub enum FileBytes {
    Read(Vec<u8>),
    #[cfg(all(unix, target_pointer_width = "64"))]
    Mapped(mapped::Mapping),
}

impl FileBytes {
    /// The file must not change while it is mapped.
    pub fn open(path: &Path, map: bool) -> io::Result<FileBytes> {
        #[cfg(all(unix, target_pointer_width = "64"))]
        if map {
            return mapped::Mapping::new(&File::open(path)?).map(FileBytes::Mapped);
        }
        let _ = map;
        std::fs::read(path).map(FileBytes::Read)
    }
}

impl Deref for FileBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            FileBytes::Read(v) => v,
            #[cfg(all(unix, target_pointer_width = "64"))]
            FileBytes::Mapped(m) => m,
        }
    }
}

impl DerefMut for FileBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            FileBytes::Read(v) => v,
            #[cfg(all(unix, target_pointer_width = "64"))]
            FileBytes::Mapped(m) => m,
        }
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
pub mod mapped {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::io;
    use std::ops::{Deref, DerefMut};
    use std::os::fd::AsRawFd;
    use std::ptr::null_mut;

    const PROT_READ_WRITE: c_int = 0x1 | 0x2;
    const MAP_PRIVATE: c_int = 0x2;
    const MADV_DONTNEED: c_int = 4;
    /// A multiple of every page size in use (4 KiB and 16 KiB).
    const ALIGN: usize = 16 * 1024;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    /// A private, copy-on-write mapping of a whole file.
    #[derive(Debug)]
    pub struct Mapping {
        ptr: *mut u8,
        len: usize,
    }

    impl Mapping {
        pub(super) fn new(file: &File) -> io::Result<Mapping> {
            let len = usize::try_from(file.metadata()?.len())
                .map_err(|_| io::Error::other("file too large"))?;
            if len == 0 {
                return Err(io::Error::other("file is empty"));
            }
            // SAFETY: a new mapping at an address the kernel picks; the result
            // is checked. The mapping outlives the file descriptor.
            let p = unsafe {
                mmap(
                    null_mut(),
                    len,
                    PROT_READ_WRITE,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if p as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Mapping { ptr: p.cast(), len })
        }
    }

    impl Deref for Mapping {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            // SAFETY: `len` readable bytes until `drop`. The file is required
            // not to change while mapped (see `FileBytes::open`).
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl DerefMut for Mapping {
        fn deref_mut(&mut self) -> &mut [u8] {
            // SAFETY: as `deref`; the mapping is private and writable, and
            // `&mut self` makes the slice unique.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `new`; no borrow of it is left.
            unsafe { munmap(self.ptr.cast(), self.len) };
        }
    }

    /// Drop the whole pages inside `part` if it is a slice of `map`, itself
    /// never written: they are read from the file again at the next access.
    pub(super) fn drop_pages(map: &Mapping, part: &[u8]) {
        let range = map.as_ptr_range();
        let ends = part.as_ptr_range();
        if ends.start < range.start || ends.end > range.end {
            return;
        }
        let start = (part.as_ptr() as usize).next_multiple_of(ALIGN);
        let end = (part.as_ptr() as usize + part.len()) / ALIGN * ALIGN;
        if start < end {
            // SAFETY: inside `part`, which is inside a file mapping, not the
            // heap (checked). The pages are unmodified file pages: a
            // tensor on the GPU is never one that was repacked in place, so
            // their contents are the same afterwards. A failure is harmless.
            unsafe { madvise(start as *mut c_void, end - start, MADV_DONTNEED) };
        }
    }
}

/// Copy the model's matmul matrices to the GPU and say which of them share an
/// input. `uploaded` gets the data of each matrix now on the GPU, once or more.
pub fn upload_model<D>(
    backend: &gpu_offload::GpuBackend<'_, D>,
    model: &inference_core::Model<'_>,
    mut uploaded: impl FnMut(&[u8]),
) -> Result<(), inference_core::InferenceError>
where
    D: kgsl::gpu::Device + Send,
    D::Buf: Send,
{
    let mut upload = |w: &compute::WeightMatrix<'_>| {
        if backend.upload(w) {
            // The rows the CPU computes stay: it reads them on every call.
            uploaded(&w.data()[..backend.gpu_bytes(w)]);
        }
    };
    model.for_each_offload_matrix(&mut |m| {
        upload(m);
        Ok(())
    })?;
    // Also the split pairs of Qwen3.5, which the walk above leaves out.
    model.for_each_shared_input(&mut |mats| {
        for m in mats {
            upload(m);
        }
        backend.share_input(mats);
    });
    Ok(())
}

/// Give the CPU interleaved copies of the `Q4_0` and `Q8_0` rows it computes
/// ([`gpu_offload::GpuBackend::interleave`]). `copied` gets each matrix's data
/// once its copy is made. The bytes of all copies.
pub fn interleave_model<D>(
    backend: &mut gpu_offload::GpuBackend<'_, D>,
    model: &inference_core::Model<'_>,
    mut copied: impl FnMut(&[u8]),
) -> Result<u64, String>
where
    D: kgsl::gpu::Device + Send,
    D::Buf: Send,
{
    let mut bytes = 0;
    let mut failed = None;
    let mut add = |w: &compute::WeightMatrix<'_>| match backend.interleave(w) {
        Ok(0) => {}
        Ok(n) => {
            bytes += n as u64;
            copied(w.data());
        }
        Err(e) => failed = Some(e),
    };
    model
        .for_each_offload_matrix(&mut |m| {
            add(m);
            Ok(())
        })
        .map_err(|e| format!("{e:?}"))?;
    model.for_each_shared_input(&mut |mats| mats.iter().for_each(|m| add(m)));
    failed.map_or(Ok(bytes), Err)
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod on {
    use super::GpuOptions;
    use compute::{Backend, Phase};
    use gpu_offload::{Config, CpuRecord, GpuBackend, GpuRecord, Stats};
    use inference_core::Model;
    use kgsl::device::Device;
    use std::time::Duration;

    /// The GPU, holding the model's large matrices.
    #[derive(Debug)]
    pub struct Gpu<'a> {
        backend: GpuBackend<'a, Device>,
        dropped: u64,
    }

    /// `--gpu-check` found a wrong row: say so and stop. A named function,
    /// as from Rust 1.100 a closure that ends in `exit` has the type `!`.
    fn stop_on_mismatch(found: &str) {
        eprintln!("gpu-check: DIFFERENT: {found}");
        std::process::exit(3);
    }

    impl<'a> Gpu<'a> {
        /// `None`, with a message, if the GPU cannot be used: the run is then
        /// a CPU run. `file`: what `model` borrows; if it is mapped, pages of
        /// uploaded matrices are dropped.
        pub fn start(
            cpu: &'a dyn Backend,
            model: &Model<'_>,
            options: GpuOptions,
            file: Option<&super::FileBytes>,
        ) -> Option<Gpu<'a>> {
            let config = Config {
                all_types: options.all,
                // Settled below, when the model's size is known.
                ternary: Default::default(),
                loads: options.loads,
                check: options
                    .check
                    .then(|| Box::new(stop_on_mismatch) as gpu_offload::OnMismatch),
                max_clock: options.max_clock,
                prefill_percent: options.percent(Phase::Prefill),
                decode_percent: options.percent(Phase::Decode),
                head_percent: options.head_share,
                record: options.record,
                balance: options.balance,
                // Longer than most submissions; then the thread sleeps.
                spin: Duration::from_millis(u64::from(options.spin_ms.unwrap_or(10))),
                timestamps: true,
                // The GPU warms by degrees a second, not within this.
                heat_every: Duration::from_millis(100),
            };
            let backend =
                Device::open(options.max_clock).and_then(|dev| GpuBackend::new(cpu, dev, config));
            let mut backend = match backend {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("gpu: not used, running on the CPU: {e}");
                    return None;
                }
            };
            backend.set_heat_beside(
                std::env::var_os("BMLLM_GPU_HEAT_BESIDE").is_some_and(|v| v != "0"),
            );
            let available = super::mem_available();
            let ternary = options.layout.pick(&backend, model, available);
            backend.set_ternary(ternary);
            backend.set_shares(
                options.percent_with(Phase::Prefill, ternary),
                options.percent_with(Phase::Decode, ternary),
            );
            let (prefill, decode) = backend.shares_of_phases();
            let copy_share = options.interleave.then_some(if options.balance {
                0
            } else {
                prefill.min(decode)
            });
            if let Err(e) = super::admit_model(&backend, model, ternary, available, copy_share) {
                eprintln!("gpu: not used, running on the CPU: {e}");
                return None;
            }
            // A matrix is met in both walks: counted once.
            let mut dropped = std::collections::HashMap::new();
            let walked = super::upload_model(&backend, model, |data| {
                if let Some(super::FileBytes::Mapped(map)) = file {
                    super::mapped::drop_pages(map, data);
                    dropped.insert(data.as_ptr() as usize, data.len() as u64);
                }
            });
            let dropped = dropped.values().sum();
            if let Err(e) = walked {
                eprintln!("gpu: not used, running on the CPU: {e:?}");
                return None;
            }
            if options.interleave {
                let started = std::time::Instant::now();
                let made = super::interleave_model(&mut backend, model, |data| {
                    if let Some(super::FileBytes::Mapped(map)) = file {
                        super::mapped::drop_pages(map, data);
                    }
                });
                let copied = match made {
                    Ok(n) => n,
                    Err(e) => {
                        eprintln!("gpu: not used, running on the CPU: {e}");
                        return None;
                    }
                };
                eprintln!(
                    "repack: {copied} bytes of the CPU's rows copied to the interleaved layout, \
                     {} ms",
                    started.elapsed().as_millis()
                );
            }
            let stats = backend.stats();
            if stats.matrices == 0 && !backend.is_off() {
                eprintln!(
                    "gpu: not used, no matrix to offload (TQ1_0 only unless --gpu-all is given; \
                     --gpu-share may leave no row)"
                );
                return None;
            }
            let (prefill, decode) = backend.shares_of_phases();
            eprintln!(
                "gpu: {} matrices, {} bytes of GPU weights ({}), GPU rows {prefill} % at prefill \
                 and {decode} % at decode; {dropped} bytes of the file left to the GPU, {} of its \
                 rows kept for the CPU in one phase; activations and outputs {}",
                stats.matrices,
                stats.weight_bytes,
                match backend.ternary() {
                    gpu_offload::Ternary::Tq1 => "tq1",
                    gpu_offload::Ternary::T2 => "t2",
                },
                backend.kept_bytes(),
                backend.scratch_memory()
            );
            Some(Gpu { backend, dropped })
        }

        pub fn backend(&self) -> &dyn Backend {
            &self.backend
        }

        pub fn stats(&self) -> Stats {
            self.backend.stats()
        }

        pub fn off(&self) -> bool {
            self.backend.is_off()
        }

        /// Bytes of the mapped file whose pages the GPU's copy replaces.
        pub fn dropped_bytes(&self) -> u64 {
            self.dropped
        }

        pub fn ternary(&self) -> gpu_offload::Ternary {
            self.backend.ternary()
        }

        pub fn shares(&self) -> (u8, u8) {
            self.backend.shares_of_phases()
        }

        pub fn records(&self) -> (Vec<GpuRecord>, Vec<CpuRecord>) {
            (self.backend.gpu_records(), self.backend.cpu_records_taken())
        }

        /// What ran where, on stderr. The clock request stays: `--soak` goes
        /// on after the report. Dropping the backend gives it up.
        pub fn report(&self) {
            let s = self.backend.stats();
            eprintln!(
                "gpu: calls={} cpu_calls={} submissions={} gpu_ms={:.1} checked_words={} off={}",
                s.gpu_calls,
                s.cpu_calls,
                s.submissions,
                s.gpu_time.as_secs_f64() * 1e3,
                s.checked_words,
                self.backend.is_off()
            );
            let t = s.times;
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            // `other`: command building and bookkeeping in the calls.
            // `between_calls`: everything else the engine did meanwhile.
            let parts = t.repack + t.write + s.gpu_time + t.read + t.sibling + t.heat;
            eprintln!(
                "gpu-time: repack_ms={:.1} write_ms={:.1} submit_ms={:.1} read_ms={:.1} \
                 sibling_ms={:.1} heat_ms={:.1} other_ms={:.1} between_calls_ms={:.1} \
                 gpu_busy_ms={:.1}",
                ms(t.repack),
                ms(t.write),
                ms(s.gpu_time),
                ms(t.read),
                ms(t.sibling),
                ms(t.heat),
                ms(t.offload.saturating_sub(parts)),
                ms(t.span.saturating_sub(t.offload)),
                ms(t.busy),
            );
            // Every call a phase wanted on the GPU that ran on the CPU.
            let mut fallbacks = std::collections::BTreeMap::new();
            for r in self.backend.cpu_records_taken() {
                if !r.reason.is_empty() {
                    let phase = super::phase_name(r.phase);
                    let e = fallbacks.entry((phase, r.reason, r.ty)).or_insert((0, 0));
                    *e = (e.0 + r.calls, e.1 + 1);
                }
            }
            for ((phase, reason, ty), (calls, kinds)) in fallbacks {
                eprintln!(
                    "gpu-fallback: phase={phase} type={} reason=\"{reason}\" \
                     cpu_calls={calls} shapes={kinds}",
                    super::type_name(ty)
                );
            }
        }
    }
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
mod on {
    use super::GpuOptions;
    use compute::Backend;
    use gpu_offload::{CpuRecord, GpuRecord, Stats};
    use inference_core::Model;

    /// Never exists here.
    #[derive(Debug)]
    pub struct Gpu<'a>(std::convert::Infallible, std::marker::PhantomData<&'a ()>);

    impl<'a> Gpu<'a> {
        pub fn start(
            _cpu: &'a dyn Backend,
            _model: &Model<'_>,
            _options: GpuOptions,
            _file: Option<&super::FileBytes>,
        ) -> Option<Gpu<'a>> {
            eprintln!("gpu: not used, running on the CPU: not supported on this platform");
            None
        }

        pub fn backend(&self) -> &dyn Backend {
            match self.0 {}
        }

        pub fn stats(&self) -> Stats {
            match self.0 {}
        }

        pub fn off(&self) -> bool {
            match self.0 {}
        }

        pub fn dropped_bytes(&self) -> u64 {
            match self.0 {}
        }

        pub fn ternary(&self) -> gpu_offload::Ternary {
            match self.0 {}
        }

        pub fn shares(&self) -> (u8, u8) {
            match self.0 {}
        }

        pub fn records(&self) -> (Vec<GpuRecord>, Vec<CpuRecord>) {
            match self.0 {}
        }

        pub fn report(&self) {
            match self.0 {}
        }
    }
}

pub use on::Gpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_bytes_are_the_file_and_stay_so_after_dropping_pages() {
        let path = std::env::temp_dir().join(format!("bmllm-map-{}", std::process::id()));
        let want: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &want).unwrap();
        let bytes = FileBytes::open(&path, true).unwrap();
        assert_eq!(&*bytes, &want[..]);
        #[cfg(all(unix, target_pointer_width = "64"))]
        if let FileBytes::Mapped(map) = &bytes {
            mapped::drop_pages(map, &map[5..150_000]);
            // Not part of the mapping: left alone.
            let heap = want.clone();
            mapped::drop_pages(map, &heap);
            assert_eq!(heap, want);
        }
        assert_eq!(&*bytes, &want[..]);
        drop(bytes);
        assert_eq!(&*FileBytes::open(&path, false).unwrap(), &want[..]);
        std::fs::remove_file(path).unwrap();
    }
    fn parsed(args: &[&str]) -> Result<GpuOptions, String> {
        let mut o = GpuOptions::default();
        let mut args = args.iter();
        while let Some(&flag) = args.next() {
            let mut value = || Ok(args.next().ok_or("no value")?.to_string());
            assert!(o.flag(flag, &mut value)?, "{flag}");
        }
        Ok(o)
    }

    #[test]
    fn the_flags_give_each_phase_its_share() {
        let percents = |args: &[&str]| {
            let o = parsed(args).unwrap();
            (o.percent(Phase::Prefill), o.percent(Phase::Decode))
        };
        assert_eq!(percents(&[]), (0, 0));
        assert_eq!(percents(&["--gpu"]), (100, 100));
        assert_eq!(percents(&["--gpu-share", "40"]), (40, 40));
        assert_eq!(percents(&["--decode-backend", "gpu"]), (0, 100));
        assert_eq!(percents(&["--prefill-backend", "share"]), (50, 0));
        assert_eq!(percents(&["--gpu", "--prefill-backend", "cpu"]), (0, 100));
        let both = [
            "--prefill-backend",
            "share",
            "--prefill-gpu-share",
            "25",
            "--decode-backend",
            "share",
            "--decode-gpu-share",
            "55",
        ];
        assert_eq!(percents(&both), (25, 55));
        // `auto` waits for the model.
        let mut auto = parsed(&["--decode-backend", "auto", "--prefill-backend", "auto"]).unwrap();
        assert!(auto.enabled());
        assert_eq!(auto.percent(Phase::Decode), 0);
        auto.ternary = true;
        let both = |o: &GpuOptions, layout| {
            (
                o.percent_with(Phase::Prefill, layout),
                o.percent_with(Phase::Decode, layout),
            )
        };
        use gpu_offload::Ternary;
        assert_eq!(both(&auto, Ternary::T2), (60, 80));
        assert_eq!(both(&auto, Ternary::Tq1), (0, 50));
        // One equal share.
        let mut equal = parsed(&[
            "--prefill-backend",
            "auto",
            "--decode-backend",
            "auto",
            "--gpu-share",
            "55",
        ])
        .unwrap();
        equal.ternary = true;
        assert_eq!(both(&equal, Ternary::T2), (55, 55));
        assert!(!parsed(&["--decode-backend", "cpu"]).unwrap().enabled());
        let hvx = parsed(&["--prefill-backend", "hvx"]).unwrap_err();
        assert!(hvx.contains("unavailable"), "{hvx}");
        assert!(parsed(&["--gpu-share", "101"]).is_err());
    }

    #[test]
    fn a_check_without_the_gpu_fails() {
        let checking = parsed(&["--gpu-check"]).unwrap();
        assert!(check_outcome(&checking, None).is_err());
        assert!(check_outcome(&GpuOptions::default(), None).is_ok());
    }
}
