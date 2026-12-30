//! [`GpuBackend`]: a `compute::Backend` that runs the matmuls of uploaded
//! `TQ1_0`, `Q4_0`, `Q8_0` and `Q3_K` matrices on the A650 and forwards everything
//! else to the CPU backend it wraps. `docs/phase26/GPU-OFFLOAD.md`.
//!
//! Any device error, timeout or heat limit turns the GPU off: the call that
//! hit it is computed again on the CPU from the matrix the caller passed, and
//! nothing is retried. After a split load the CPU has no copy of the GPU's rows:
//! the backend then says [`Backend::lost`] until [`GpuBackend::recover`], which
//! only a GPU that is known to be idle can pass. `docs/phase27/FAULTS.md`.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

mod choice;
mod interleave;
mod kernels;
mod load;
pub mod membench;
mod plan;
mod profile;
mod stats;
mod sys;
mod trace;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{format, vec, vec::Vec};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use core::time::Duration;

use compute::{
    Activation, ActivationKind, Backend, GgmlType, Phase, WeightMatrix, Q8_0_BLOCK_BYTES,
    Q8_K_BLOCK_BYTES,
};
use gpu_runner::gpu::{load, Device, Job, Loaded, Runner, MAX_WORDS};

pub use choice::{gpu_wins, place, Place, MIN_WEIGHTS};
pub use kernels::{Format, Texel, FORMATS};
pub use load::{
    load_split, load_split_planned, Build, Gate, Kept, Lent, Life, Loading, Parts, Source,
};
pub use plan::{MemoryPlan, DEFAULT_CHUNK};
pub use profile::{Profile, Rounds};
use split_load::layout::{self, LAYOUTS};
pub use split_load::layout::{share_of, Ternary, CPU_ROW_GROUP, Q4R4_MIN_WEIGHTS};
use split_load::load::Loaded as SplitLoaded;
use stats::{Cpu, Gpu};
pub use stats::{CpuRecord, GpuRecord};
#[cfg(not(feature = "std"))]
pub use sys::set_host;
use sys::{warn, Guard, Instant, Mutex};
use trace::{Part, Trace};
pub use trace::{PhaseTrace, TraceLevel};

/// The most weight-tokens (rows x columns x tokens) one submission computes,
/// except that one workgroup of rows is never split. About 4 ms of `TQ1_0` at
/// the measured rate, so that an empty submission's 0.31 ms is a small part.
pub const SUBMIT_WORK: u64 = 1 << 29;
/// The most weight-tokens one dispatch computes.
pub const DISPATCH_WORK: u64 = 1 << 27;
/// The most dispatches in one submission.
pub const SUBMIT_JOBS: usize = 8;

/// [`Config::balance`]: percent moved per call, percent of extra rows kept on
/// the GPU, and the difference ignored.
const BALANCE_STEP: u8 = 2;
const BALANCE_ROOM: u8 = 20;
const BALANCE_SLACK: Duration = Duration::from_micros(200);
/// The most dispatches of the one submission of a shared call.
pub const SHARED_JOBS: usize = 32;

/// Reads the rows of a split load that only the GPU had: for each matrix the
/// address of the CPU's part (`held_data`) and the rows before it.
pub type Restore<'a> = Box<dyn FnOnce() -> Result<Vec<(usize, &'a [u8])>, String> + Send + 'a>;
/// A CPU computation of some rows of a matrix into a buffer.
type CpuRun<'f> = dyn Fn(&WeightMatrix<'_>, Range<usize>, &mut [f32]) + 'f;
/// Told of each [`Fault`], once, while the backend's lock is held: it must not
/// call the backend.
pub type Stop = Box<dyn Fn(&Fault) + Send + Sync>;

/// Why rows that only the GPU had cannot be computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub why: String,
    /// A submission may still be running, or did not do what was asked. The
    /// GPU's memory is never touched again and only a reset stops the GPU.
    pub hung: bool,
    /// The rows are no longer in the GPU's memory: the model must be loaded
    /// again.
    pub gone: bool,
}

/// Called with a description of the first word `--gpu-check` finds different.
pub type OnMismatch = Box<dyn Fn(&str) + Send + Sync>;

pub struct Config {
    /// Also take `Q4_0` and `Q8_0` matrices, for which the GPU is slower than
    /// the CPU (GPU session 5). Without it only `TQ1_0` is offloaded.
    pub all_types: bool,
    /// The layout of `TQ1_0` matrices ([`GpuBackend::set_ternary`]).
    pub ternary: Ternary,
    pub loads: Loads,
    /// Also compute every offloaded call on the CPU and compare all words.
    pub check: Option<OnMismatch>,
    /// Ask KGSL for the highest power level while the GPU is in use. The
    /// device must have been opened for it.
    pub max_clock: bool,
    /// Percent of each offloaded matrix's rows the GPU computes, in
    /// [`Phase::Prefill`] and in [`Phase::Decode`]; the CPU workers compute the
    /// others at the same time. 100: all on the GPU. 0: the CPU does all.
    pub prefill_percent: u8,
    pub decode_percent: u8,
    /// Percent of the rows of a `Q3_K` matrix (the output head) for the GPU,
    /// in both phases; 0, the default, keeps it on the CPU.
    pub head_percent: u8,
    /// Start shared matrices at those percents and move each, after every
    /// call, towards the GPU and the CPU finishing together. Needs
    /// `timestamps`. Words are the same whatever the split.
    pub balance: bool,
    /// Keep a [`GpuRecord`] per kind of call and a [`CpuRecord`] per kind of
    /// CPU call on a matrix.
    pub record: bool,
    /// Poll for completion this long before sleeping (`Runner::spin`).
    pub spin: Duration,
    /// Record the GPU's busy time.
    pub timestamps: bool,
    /// How often the sensors are read (`Runner::heat_every`).
    pub heat_every: Duration,
}

impl Default for Config {
    /// Everything on the GPU in both phases, nothing extra recorded.
    fn default() -> Config {
        Config {
            all_types: false,
            ternary: Ternary::Tq1,
            loads: Loads::default(),
            check: None,
            max_clock: false,
            prefill_percent: 100,
            decode_percent: 100,
            head_percent: 0,
            balance: false,
            record: false,
            spin: Duration::ZERO,
            timestamps: false,
            heat_every: Duration::ZERO,
        }
    }
}

impl core::fmt::Debug for Config {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Config {{ all_types: {}, check: {}, max_clock: {} }}",
            self.all_types,
            self.check.is_some(),
            self.max_clock
        )
    }
}

/// Weight load strategy. For `t2`, Shared with the CPU,
/// prefill is 40 % faster through a texel buffer (session 11) and decode 12 %
/// (session 12: 80 % of the rows, against global loads at their best share, 60).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Loads {
    /// Both kernels through a texel buffer.
    #[default]
    Texel,
    /// Both with global loads.
    Global,
    /// The batch kernel through a texel buffer, one token with global loads.
    TexelBatches,
    /// As Texel, plus texel loads for single-token Q4_0 dispatches.
    Q4Texel,
}

/// `crates/kgsl` refuses a batch with more jobs that use texel buffers.
const TEXEL_JOBS: usize = 256;
const _: () = assert!(SUBMIT_JOBS <= TEXEL_JOBS && SHARED_JOBS <= TEXEL_JOBS);

/// What ran where.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub matrices: u64,
    /// GPU bytes of the uploaded matrices.
    pub weight_bytes: u64,
    /// Matmul calls computed by the GPU (a group counts each matrix).
    pub gpu_calls: u64,
    /// Calls on uploaded matrices computed by the CPU.
    pub cpu_calls: u64,
    /// Submissions; each has one fence and the CPU waits for it once.
    pub submissions: u64,
    pub dispatches: u64,
    /// Rows asked of the GPU, summed over shared calls.
    pub shared_rows: u64,
    /// Activation bytes written for the GPU, and output bytes read back.
    pub bytes_up: u64,
    pub bytes_down: u64,
    /// Words `--gpu-check` compared.
    pub checked_words: u64,
    /// Submission to completion, over all submissions.
    pub gpu_time: Duration,
    pub times: Times,
}

/// Where the time of the offloaded calls went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Times {
    /// In shared calls, blocked for the GPU after the CPU's rows were done.
    pub wait: Duration,
    /// In shared calls, the GPU not busy while the CPU was still at work or
    /// this thread had not yet come to wait. Needs timestamps.
    pub idle: Duration,
    /// Building and submitting command buffers.
    pub command: Duration,
    /// Repacking activations for the kernels.
    pub repack: Duration,
    /// Writing them to the GPU's buffers.
    pub write: Duration,
    /// Copying outputs from the GPU's buffers.
    pub read: Duration,
    /// Serving a call from a result computed with a sibling.
    pub sibling: Duration,
    /// Reading the thermal sensors.
    pub heat: Duration,
    /// The GPU's own busy time, when recorded; part of `gpu_time`.
    pub busy: Duration,
    /// All offloaded calls, the parts above and `gpu_time` included.
    pub offload: Duration,
    /// From the first offloaded call to the end of the last.
    pub span: Duration,
}

/// Data pointer, byte length, type, rows and columns of a matrix.
type Key = (usize, usize, u32, usize, usize);

fn key(w: &WeightMatrix<'_>) -> Key {
    (
        w.held_data().as_ptr() as usize,
        w.held_data().len(),
        w.ty().id(),
        w.rows(),
        w.cols(),
    )
}

struct Matrix<B> {
    /// Index into [`FORMATS`].
    format: usize,
    scale: (B, usize),
    data: (B, usize),
    /// Rows on the GPU, from the first.
    rows: usize,
    /// The bytes of the matrix's data those rows are.
    bytes: usize,
    /// Index into `State::groups`: the matrices that share its input.
    group: Option<usize>,
    /// [`Config::balance`]: the percent of rows for the GPU now, by phase.
    percent: [Option<u8>; 2],
}

/// A group member computed ahead of its call. It is used only for the same
/// activations, byte for byte, so it can never be stale.
#[derive(Default)]
struct Ready {
    valid: bool,
    activations: Vec<u8>,
    out: Vec<f32>,
}

/// A buffer that is replaced by a larger one when needed. Old ones stay
/// allocated, so an unfinished submission never writes freed memory.
struct Scratch<B>(Option<B>);

impl<B: Copy> Scratch<B> {
    fn reserve<D: Device<Buf = B>>(&mut self, dev: &mut D, words: usize) -> Result<B, String> {
        if words > MAX_WORDS {
            return Err(format!("a buffer of {words} words is too large"));
        }
        match self.0 {
            Some(b) if dev.words(b) >= words => Ok(b),
            _ => {
                let b = dev.alloc_scratch(plan::grown(words))?;
                self.0 = Some(b);
                Ok(b)
            }
        }
    }
}

/// A submission of `tokens` tokens, in chunks of 16
/// ([`Device::pace_weight`]).
fn pace_weight(tokens: usize) -> u32 {
    tokens.div_ceil(DEFAULT_CHUNK).max(1) as u32
}

struct Activations<B> {
    q8_meta: Scratch<B>,
    q8_data: Scratch<B>,
    q8_k: Scratch<B>,
}

/// Host buffers reused by every call.
#[derive(Default)]
struct Staging {
    meta: Vec<u32>,
    data: Vec<u32>,
    k: Vec<u32>,
}

/// The kernels of one format, as [`Loads`] chose them.
struct Kernels {
    /// `gemv` and `gemm`.
    loaded: [Loaded; 2],
    /// Tokens one `gemm` invocation computes.
    per: usize,
}

struct State<D: Device> {
    run: Runner<D>,
    /// By index into [`FORMATS`].
    kernels: Vec<Kernels>,
    matrices: BTreeMap<Key, Matrix<D::Buf>>,
    x: Activations<D::Buf>,
    y: Vec<Scratch<D::Buf>>,
    all_types: bool,
    ternary: Ternary,
    groups: Vec<Vec<Key>>,
    ready: BTreeMap<Key, Ready>,
    clock_held: bool,
    stats: Stats,
    staging: Staging,
    first_call: Option<Instant>,
    /// The call of [`Backend::start_matmul`] still running.
    running: Option<(Key, usize, usize, Instant)>,
    records: Option<Gpu>,
    trace: Trace,
}

/// A shared call that completed.
struct Finished {
    key: Key,
    rows: usize,
    wait: Duration,
    idle: Duration,
}

/// One dispatch.
struct Planned<B> {
    format: usize,
    scalars: Vec<u32>,
    groups: [u32; 3],
    buffers: Vec<(B, usize)>,
    work: u64,
}

impl<D: Device> State<D> {
    /// Move a matrix's share by a step towards whoever waited.
    fn rebalance(&mut self, done: &Finished, phase: Phase, total: usize) {
        let Some(m) = self.matrices.get_mut(&done.key) else {
            return;
        };
        let now = (done.rows * 100).div_ceil(total) as u8;
        let next = if done.wait > done.idle + BALANCE_SLACK {
            now.saturating_sub(BALANCE_STEP).max(BALANCE_STEP)
        } else if done.idle > done.wait + BALANCE_SLACK {
            (now + BALANCE_STEP).min(100)
        } else {
            return;
        };
        m.percent[phase as usize] = Some(next);
    }

    /// The counters now, with the runner's.
    fn counters(&self) -> Stats {
        let mut stats = self.stats;
        stats.times.heat = self.run.heat_time;
        stats.times.busy = self.run.busy;
        stats
    }

    /// Add what changed since `before` to the record of this kind of call.
    fn record(&mut self, key: Key, phase: Phase, tokens: usize, call: bool, before: Stats) {
        let after = self.counters();
        if let Some(records) = &mut self.records {
            records.add(key, phase, tokens, call, &before, &after);
        }
    }

    /// Give the weights' memory back, for the CPU to use. The device refuses
    /// while a submission may be running, as after a timeout.
    fn free_weights(&mut self) {
        let dev = &mut self.run.dev;
        let mut kept = 0;
        self.matrices.retain(|_, m| {
            let freed = dev.free(m.scale.0) && dev.free(m.data.0);
            kept += usize::from(!freed);
            !freed
        });
        if kept > 0 {
            warn(format_args!(
                "gpu: {kept} matrices stay allocated: a submission may still be running"
            ));
        }
    }

    fn release_clock(&mut self) {
        if core::mem::take(&mut self.clock_held) {
            if let Err(e) = self.run.dev.max_clock(false) {
                warn(format_args!("gpu: releasing the clock request failed: {e}"));
            }
        }
    }

    /// `percent` of the rows of `w` go to the GPU's memory.
    fn upload(&mut self, w: &WeightMatrix<'_>, percent: u8) -> Result<(), String> {
        let Some((format, rows, blocks)) = fits(w, self.all_types, self.ternary, percent) else {
            return Ok(());
        };
        if self.matrices.contains_key(&key(w)) {
            return Ok(());
        }
        let f = &LAYOUTS[format];
        let bytes = w.data().len() / w.rows() * rows;
        let per_row = w.cols() / f.block;
        let mut scale = vec![0; blocks];
        let mut data = vec![0; blocks * f.data_words];
        let n = if f.r > 1 { rows * per_row } else { 0 };
        let mut plain = (vec![0; n], vec![0; n * f.data_words]);
        layout::convert(
            f,
            &w.data()[..bytes],
            per_row,
            (&mut plain.0, &mut plain.1),
            &mut scale,
            &mut data,
        )
        .map_err(|e| format!("repacking: {e:?}"))?;
        let dev = &mut self.run.dev;
        let mut put = |words: &[u32]| -> Result<(D::Buf, usize), String> {
            let b = dev.alloc(words.len())?;
            dev.write(b, 0, words);
            Ok((b, words.len()))
        };
        let m = Matrix {
            format,
            scale: put(&scale)?,
            data: put(&data)?,
            rows,
            bytes,
            group: None,
            percent: [None; 2],
        };
        self.stats.matrices += 1;
        self.stats.weight_bytes += 4 * (scale.len() + data.len()) as u64;
        self.matrices.insert(key(w), m);
        Ok(())
    }

    /// The kernels that compute the matrices of `shapes`.
    fn kernels_of<'k>(kernels: &'k [Kernels], shapes: &[plan::Shape]) -> Vec<&'k Loaded> {
        (0..kernels.len())
            .filter(|&i| shapes.iter().any(|s| s.format == i))
            .flat_map(|i| kernels[i].loaded.iter())
            .collect()
    }

    /// Take now what `shapes` need for chunks of `chunk` tokens, besides
    /// their weights.
    fn reserve(&mut self, shapes: &[plan::Shape], chunk: usize) -> Result<(), String> {
        let kernels = Self::kernels_of(&self.kernels, shapes);
        self.run.preallocate(&kernels)?;
        let need = plan::scratch(shapes, chunk);
        let dev = &mut self.run.dev;
        for (buf, words) in [
            (&mut self.x.q8_meta, need.q8_meta),
            (&mut self.x.q8_data, need.q8_data),
            (&mut self.x.q8_k, need.q8_k),
        ] {
            if words > 0 {
                buf.reserve(dev, words)?;
            }
        }
        for (i, &words) in need.y.iter().enumerate().filter(|y| *y.1 > 0) {
            while self.y.len() <= i {
                self.y.push(Scratch(None));
            }
            self.y[i].reserve(dev, words)?;
        }
        Ok(())
    }

    /// Upload the activations of `tokens` tokens for the given kinds.
    fn activations(&mut self, xq: Option<&[u8]>, xq_k: Option<&[u8]>) -> Result<(), String> {
        let dev = &mut self.run.dev;
        let staging = &mut self.staging;
        let times = &mut self.stats.times;
        if let Some(q) = xq {
            let start = Instant::now();
            let n = q.len() / Q8_0_BLOCK_BYTES;
            staging.meta.clear();
            staging.meta.resize(n * adreno_repack::Q8_0_META_WORDS, 0);
            staging.data.clear();
            staging.data.resize(n * adreno_repack::Q8_0_X_WORDS, 0);
            adreno_repack::q8_0_activation(q, &mut staging.meta, &mut staging.data)
                .map_err(|e| format!("repacking activations: {e:?}"))?;
            times.repack += start.elapsed();
            let start = Instant::now();
            let b = self.x.q8_meta.reserve(dev, staging.meta.len())?;
            dev.write(b, 0, &staging.meta);
            let b = self.x.q8_data.reserve(dev, staging.data.len())?;
            dev.write(b, 0, &staging.data);
            self.stats.bytes_up += 4 * (staging.meta.len() + staging.data.len()) as u64;
            times.write += start.elapsed();
        }
        if let Some(q) = xq_k {
            let start = Instant::now();
            staging.k.clear();
            staging.k.extend(
                q.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            );
            times.repack += start.elapsed();
            let start = Instant::now();
            let b = self.x.q8_k.reserve(dev, staging.k.len())?;
            dev.write(b, 0, &staging.k);
            self.stats.bytes_up += 4 * staging.k.len() as u64;
            times.write += start.elapsed();
        }
        Ok(())
    }

    /// The dispatches for `rows` of each matrix, at most `jobs` per matrix, with
    /// the buffers for the results of matrix `i` in `self.y[i]`. The
    /// activations are already uploaded.
    fn plan(
        &mut self,
        mats: &[(Key, Range<usize>)],
        tokens: usize,
        dispatch_work: u64,
        jobs: usize,
    ) -> Result<Vec<Planned<D::Buf>>, String> {
        while self.y.len() < mats.len() {
            self.y.push(Scratch(None));
        }
        let mut plan = Vec::new();
        for (i, (k, rows)) in mats.iter().enumerate() {
            let m = &self.matrices[k];
            let f = &FORMATS[m.format];
            let (total_rows, cols) = (m.rows, k.4);
            let blocks = cols / f.block;
            let y_words = tokens
                .checked_mul(total_rows)
                .ok_or("output size overflows")?;
            let y = self.y[i].reserve(&mut self.run.dev, y_words)?;
            let mut buffers = vec![m.scale, m.data];
            let missing = "activations are missing";
            if f.ty.activation_kind() == Some(ActivationKind::Q8_0) {
                let n = tokens * blocks;
                let meta = self.x.q8_meta.0.ok_or(missing)?;
                let data = self.x.q8_data.0.ok_or(missing)?;
                buffers.push((meta, n * adreno_repack::Q8_0_META_WORDS));
                buffers.push((data, n * adreno_repack::Q8_0_X_WORDS));
            } else {
                let x = self.x.q8_k.0.ok_or(missing)?;
                buffers.push((x, tokens * blocks * adreno_repack::Q8_K_WORDS));
            }
            buffers.push((y, y_words));
            // The kernels compute whole groups of tokens.
            let kernel = &self.kernels[m.format];
            let per = if tokens == 1 { 1 } else { kernel.per };
            let group_tokens = tokens.div_ceil(per) * per;
            let row_work = (cols as u64).saturating_mul(group_tokens as u64);
            // The rows of one workgroup: a dispatch takes whole ones.
            let local = kernel.loaded[usize::from(tokens > 1)].package.local_size[0];
            let unit = usize::from(local) * f.r;
            let step = (dispatch_work / row_work.max(1)) as usize / unit * unit;
            // At most `jobs` dispatches.
            let least = rows.len().div_ceil(jobs).div_ceil(unit) * unit;
            let step = step.max(unit).max(least);
            let mut first = rows.start;
            while first < rows.end {
                let count = step.min(rows.end - first);
                let mut scalars = vec![blocks as u32, first as u32, count as u32];
                let mut groups = [count.div_ceil(unit) as u32, 1, 1];
                if tokens > 1 {
                    scalars.extend([tokens as u32, total_rows as u32]);
                    groups[1] = tokens.div_ceil(per) as u32;
                }
                plan.push(Planned {
                    format: m.format,
                    scalars,
                    groups,
                    buffers: buffers.clone(),
                    work: row_work.saturating_mul(count as u64),
                });
                first += count;
            }
        }
        Ok(plan)
    }

    /// `rows` of each matrix in `mats` times `tokens` activations, the
    /// results of matrix `i` into `outs[i]`. `outs` are written only when
    /// every submission has completed.
    fn run_matmuls(
        &mut self,
        mats: &[(Key, Range<usize>)],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        outs: &mut [&mut [f32]],
    ) -> Result<(), String> {
        let needs = |kind| {
            mats.iter().any(|(k, _)| {
                let f = self.matrices[k].format;
                FORMATS[f].ty.activation_kind() == Some(kind)
            })
        };
        let (q8, q8_k) = (needs(ActivationKind::Q8_0), needs(ActivationKind::Q8_K));
        self.activations(xq.filter(|_| q8), xq_k.filter(|_| q8_k))?;

        let plan = self.plan(mats, tokens, DISPATCH_WORK, usize::MAX)?;

        let kernel = usize::from(tokens > 1);
        self.trace.mark(Part::Prepare);
        let mut at = 0;
        while at < plan.len() {
            let mut end = at + 1;
            let mut work = plan[at].work;
            while end < plan.len()
                && end - at < SUBMIT_JOBS
                && work.saturating_add(plan[end].work) <= SUBMIT_WORK
            {
                work += plan[end].work;
                end += 1;
            }
            let jobs: Vec<Job<'_, D::Buf>> = plan[at..end]
                .iter()
                .map(|p| Job {
                    loaded: &self.kernels[p.format].loaded[kernel],
                    scalars: &p.scalars,
                    groups: p.groups,
                    buffers: &p.buffers,
                })
                .collect();
            let (start, heat, busy) = (Instant::now(), self.run.heat_time, self.run.busy);
            // `batch` in its two halves, for the trace.
            self.run.dev.pace_weight(pace_weight(tokens));
            self.run.begin_batch(&jobs)?;
            self.trace.mark(Part::Record);
            let time = self.run.finish_batch()?;
            self.trace.mark(Part::Wait);
            self.trace.submitted(self.run.busy - busy);
            self.stats.times.command += start
                .elapsed()
                .saturating_sub(time)
                .saturating_sub(self.run.heat_time - heat);
            self.stats.gpu_time += time;
            self.stats.submissions += 1;
            self.stats.dispatches += jobs.len() as u64;
            at = end;
        }

        let start = Instant::now();
        for (i, ((k, rows), out)) in mats.iter().zip(outs.iter_mut()).enumerate() {
            let y = self.y[i].0.ok_or("no output buffer")?;
            let total_rows = self.matrices[k].rows;
            for (t, out) in out.chunks_exact_mut(rows.len()).enumerate() {
                self.run.dev.read_f32(y, t * total_rows + rows.start, out);
                self.stats.bytes_down += 4 * out.len() as u64;
            }
        }
        self.stats.times.read += start.elapsed();
        self.trace.mark(Part::Readback);
        Ok(())
    }
}

impl<D: Device> State<D> {
    /// All rows of an uploaded matrix that shares its input: its group is
    /// computed in one go and the others kept for their calls.
    fn run_grouped(
        &mut self,
        key: Key,
        group: usize,
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let activations = xq.or(xq_k).unwrap_or_default();
        let start = Instant::now();
        if let Some(ready) = self.ready.get_mut(&key) {
            // Used once, and only for the same activations.
            if core::mem::take(&mut ready.valid)
                && ready.activations == activations
                && ready.out.len() == out.len()
            {
                out.copy_from_slice(&ready.out);
                self.stats.times.sibling += start.elapsed();
                return Ok(());
            }
        }
        let mut calls = vec![(key, 0..key.3)];
        let mut held = Vec::new();
        for &k in self.groups[group].iter().filter(|&&k| k != key) {
            let mut ready = self.ready.remove(&k).unwrap_or_default();
            ready.valid = false;
            ready.out.resize(tokens * k.3, 0.0);
            calls.push((k, 0..k.3));
            held.push((k, ready));
        }
        let mut outs: Vec<&mut [f32]> = vec![out];
        outs.extend(held.iter_mut().map(|(_, r)| r.out.as_mut_slice()));
        self.run_matmuls(&calls, xq, xq_k, tokens, &mut outs)?;
        let start = Instant::now();
        for (k, mut ready) in held {
            ready.activations.clear();
            ready.activations.extend_from_slice(activations);
            ready.valid = true;
            self.ready.insert(k, ready);
        }
        self.stats.times.sibling += start.elapsed();
        Ok(())
    }
}

impl<D: Device> State<D> {
    /// Submit the first `rows` rows of a matrix, without waiting.
    fn start(
        &mut self,
        key: Key,
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.activations(xq, xq_k)?;
        // One submission: longer dispatches where it would take too many.
        let per = if tokens == 1 {
            1
        } else {
            self.kernels[self.matrices[&key].format].per
        };
        let total = (rows as u64)
            .saturating_mul(key.4 as u64)
            .saturating_mul((tokens.div_ceil(per) * per) as u64);
        let work = DISPATCH_WORK.max(total / SHARED_JOBS as u64);
        let plan = self.plan(&[(key, 0..rows)], tokens, work, SHARED_JOBS)?;
        let kernel = usize::from(tokens > 1);
        let jobs: Vec<Job<'_, D::Buf>> = plan
            .iter()
            .map(|p| Job {
                loaded: &self.kernels[p.format].loaded[kernel],
                scalars: &p.scalars,
                groups: p.groups,
                buffers: &p.buffers,
            })
            .collect();
        self.trace.mark(Part::Prepare);
        let start = Instant::now();
        self.run.dev.pace_weight(pace_weight(tokens));
        self.run.begin_batch(&jobs)?;
        self.trace.mark(Part::Record);
        self.stats.times.command += start.elapsed();
        self.stats.submissions += 1;
        self.stats.dispatches += jobs.len() as u64;
        self.stats.shared_rows += rows as u64;
        self.running = Some((key, tokens, rows, start));
        Ok(())
    }

    /// Wait for [`Self::start`] and copy its rows into `out` (all rows).
    fn finish(&mut self, total_rows: usize, out: &mut [f32]) -> Result<Finished, String> {
        let (key, tokens, rows, started) = self.running.take().ok_or("nothing was started")?;
        let (waiting, heat, busy) = (Instant::now(), self.run.heat_time, self.run.busy);
        self.trace.mark(Part::Beside);
        // Submission to completion seen: it overlaps the CPU's rows.
        self.stats.gpu_time += self.run.finish_batch()?;
        self.trace.mark(Part::Wait);
        let wait = waiting.elapsed().saturating_sub(self.run.heat_time - heat);
        let busy = self.run.busy - busy;
        self.trace.submitted(busy);
        let idle = if self.run.timestamps {
            (waiting.duration_since(started) + wait).saturating_sub(busy)
        } else {
            Duration::ZERO
        };
        self.stats.times.wait += wait;
        self.stats.times.idle += idle;
        let stride = self.matrices[&key].rows;
        let y = self.y[0].0.ok_or("no output buffer")?;
        let reading = Instant::now();
        for (t, out) in out.chunks_exact_mut(total_rows).take(tokens).enumerate() {
            self.run.dev.read_f32(y, t * stride, &mut out[..rows]);
            self.stats.bytes_down += 4 * rows as u64;
        }
        self.stats.times.read += reading.elapsed();
        self.trace.mark(Part::Readback);
        Ok(Finished {
            key,
            rows,
            wait,
            idle,
        })
    }
}

/// What of `w` goes to the GPU at `percent`: the index into [`FORMATS`], the
/// rows and the blocks of its buffers (rows filled to the layout's groups).
fn fits(
    w: &WeightMatrix<'_>,
    all_types: bool,
    ternary: Ternary,
    percent: u8,
) -> Option<(usize, usize, usize)> {
    layout::fit(
        w.ty(),
        w.rows(),
        w.cols(),
        all_types,
        ternary,
        percent,
        MAX_WORDS,
    )
    .map(|f| (f.layout, f.rows, f.blocks))
}

/// Why a matrix is not on the GPU, if it is not.
fn excluded(w: &WeightMatrix<'_>, all_types: bool, percent: u8) -> &'static str {
    match FORMATS.iter().find(|f| f.ty == w.ty()) {
        None => "no GPU kernel for this type",
        Some(f) if !all_types && !matches!(f.ty, GgmlType::TQ1_0 | GgmlType::Q3_K) => {
            "type needs --gpu-all"
        }
        Some(f) if w.rows() == 0 || w.cols() == 0 || !w.cols().is_multiple_of(f.block) => {
            "shape the kernels do not take"
        }
        Some(_) if share_of(w.rows(), percent) == 0 => "the share leaves no rows",
        Some(_) => "too large for a GPU buffer",
    }
}

/// Anything unexpected goes to the CPU backend, which checks shapes too.
fn shapes_fit(
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: &Range<usize>,
    out: usize,
) -> bool {
    let blocks = |bytes: usize, block: usize| tokens.checked_mul(w.cols() / block * bytes);
    let activations_fit = match w.ty().activation_kind() {
        Some(ActivationKind::Q8_0) => xq.map(<[u8]>::len) == blocks(Q8_0_BLOCK_BYTES, 32),
        Some(ActivationKind::Q8_K) => xq_k.map(<[u8]>::len) == blocks(Q8_K_BLOCK_BYTES, 256),
        None => false,
    };
    activations_fit
        && !rows.is_empty()
        && rows.end <= w.rows()
        && tokens.checked_mul(w.cols()) == Some(x.len())
        && tokens.checked_mul(rows.len()) == Some(out)
}

/// A matrix's format and its two buffers with their lengths in words.
type Buffers<B> = (usize, (B, usize), (B, usize));

/// The buffers a split load made, by the tensor's offset in the file.
pub struct Made<B>(BTreeMap<u64, Buffers<B>>);

impl<B> Made<B> {
    /// Offset in the file, format, scale buffer and words, data buffer and words.
    pub fn iter(&self) -> impl Iterator<Item = (u64, usize, (&B, usize), (&B, usize))> {
        self.0
            .iter()
            .map(|(&at, (f, s, d))| (at, *f, (&s.0, s.1), (&d.0, d.1)))
    }
}

impl<B> core::fmt::Debug for Made<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Made({} matrices)", self.0.len())
    }
}

impl<D: Device> core::fmt::Debug for SplitSink<'_, '_, D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SplitSink({} matrices)", self.made.len())
    }
}

/// [`GpuBackend::split_sink`].
pub struct SplitSink<'g, 'a, D: Device> {
    backend: &'g GpuBackend<'a, D>,
    made: BTreeMap<u64, Buffers<D::Buf>>,
    last: Option<u64>,
}

impl<D: Device> SplitSink<'_, '_, D> {
    pub fn finish(self) -> Made<D::Buf> {
        Made(self.made)
    }

    fn put(&mut self, part: usize, at: usize, words: &[u32]) {
        let Some(&(_, scale, data)) = self.last.and_then(|k| self.made.get(&k)) else {
            return;
        };
        let buffer = if part == 0 { scale.0 } else { data.0 };
        let mut state = self.backend.state.lock();
        state.run.dev.write(buffer, at, words);
    }
}

impl<D: Device> split_load::load::Sink for SplitSink<'_, '_, D> {
    fn alloc(
        &mut self,
        start: u64,
        layout: usize,
        scale_words: usize,
        data_words: usize,
    ) -> Result<(), String> {
        let mut state = self.backend.state.lock();
        let scale = state.run.dev.alloc(scale_words)?;
        let data = state.run.dev.alloc(data_words)?;
        self.made
            .insert(start, (layout, (scale, scale_words), (data, data_words)));
        self.last = Some(start);
        Ok(())
    }

    fn scale(&mut self, at: usize, words: &[u32]) {
        self.put(0, at, words);
    }

    fn data(&mut self, at: usize, words: &[u32]) {
        self.put(1, at, words);
    }
}

/// See the module documentation.
pub struct GpuBackend<'a, D: Device> {
    cpu: &'a dyn Backend,
    state: Mutex<State<D>>,
    check: Option<OnMismatch>,
    off: AtomicBool,
    /// [`Backend::lost`], and why.
    lost: AtomicBool,
    fault: Mutex<Option<Fault>>,
    /// A split load: the GPU's rows are in no other memory.
    split: AtomicBool,
    prefill_percent: AtomicU8,
    decode_percent: AtomicU8,
    head_percent: AtomicU8,
    balance: bool,
    /// [`Self::set_choice`].
    choice: AtomicBool,
    /// The phase of the last [`Backend::begin_phase`].
    phase: AtomicU8,
    /// CPU calls on matrices; apart from `state`, so that workers never wait
    /// for a thread that waits for the GPU.
    cpu_records: Mutex<Cpu>,
    /// How to read the rows only the GPU has, and what to do if that fails.
    restore: Mutex<Option<Restore<'a>>>,
    stop: Mutex<Option<Stop>>,
    /// Those rows once read, by the address of the CPU's part.
    restored: Mutex<Option<BTreeMap<usize, &'a [u8]>>>,
    /// The CPU's interleaved copies ([`Self::interleave`]); only read once
    /// calls have started, so workers take no lock for it.
    interleaved: BTreeMap<Key, interleave::Interleaved>,
}

impl<D: Device> core::fmt::Debug for GpuBackend<'_, D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GpuBackend over {}", self.cpu.name())
    }
}

impl<'a, D: Device> GpuBackend<'a, D>
where
    D: Send,
    D::Buf: Send,
{
    /// Refuses a warm GPU, and a clock request that fails.
    pub fn new(cpu: &'a dyn Backend, dev: D, config: Config) -> Result<Self, String> {
        let kernels = FORMATS
            .iter()
            .map(|f| {
                let (gemv, gemm, per) = match (&f.texel, config.loads) {
                    (None, Loads::Q4Texel) => (f.q4_texel.unwrap_or(f.gemv), f.gemm, f.per),
                    (Some(t), Loads::Texel | Loads::Q4Texel) => (t.gemv, t.gemm, t.per),
                    (Some(t), Loads::TexelBatches) => (f.gemv, t.gemm, t.per),
                    _ => (f.gemv, f.gemm, f.per),
                };
                Ok(Kernels {
                    loaded: [load(gemv.0, gemv.1)?, load(gemm.0, gemm.1)?],
                    per,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut state = State {
            run: Runner::new(dev)?,
            kernels,
            matrices: BTreeMap::new(),
            x: Activations {
                q8_meta: Scratch(None),
                q8_data: Scratch(None),
                q8_k: Scratch(None),
            },
            y: Vec::new(),
            all_types: config.all_types,
            ternary: config.ternary,
            groups: Vec::new(),
            ready: BTreeMap::new(),
            clock_held: false,
            stats: Stats::default(),
            staging: Staging::default(),
            first_call: None,
            running: None,
            records: config.record.then(Gpu::default),
            trace: Trace::default(),
        };
        state.run.spin = config.spin;
        state.run.timestamps = config.timestamps;
        state.run.heat_every = config.heat_every;
        if config.max_clock {
            state.clock_held = true;
            if let Err(e) = state.run.dev.max_clock(true) {
                state.release_clock();
                return Err(format!("the clock request was refused: {e}"));
            }
        }
        Ok(GpuBackend {
            cpu,
            state: Mutex::new(state),
            check: config.check,
            off: AtomicBool::new(false),
            lost: AtomicBool::new(false),
            fault: Mutex::new(None),
            split: AtomicBool::new(false),
            prefill_percent: AtomicU8::new(config.prefill_percent.min(100)),
            decode_percent: AtomicU8::new(config.decode_percent.min(100)),
            head_percent: AtomicU8::new(config.head_percent.min(100)),
            balance: config.balance,
            choice: AtomicBool::new(false),
            phase: AtomicU8::new(Phase::Prefill as u8),
            cpu_records: Mutex::new(Cpu::new(config.record)),
            restore: Mutex::new(None),
            stop: Mutex::new(None),
            restored: Mutex::new(None),
            interleaved: BTreeMap::new(),
        })
    }

    fn state(&self) -> Guard<'_, State<D>> {
        self.state.lock()
    }

    /// Copy `w` to the GPU, if it is of a type and size the kernels take. The
    /// matrix is recognised later by its data's address, so the data must stay
    /// where it is, unchanged, for as long as this backend is used. A failure
    /// turns the GPU off.
    ///
    /// True if `w` is on the GPU now.
    pub fn upload(&self, w: &WeightMatrix<'_>) -> bool {
        // A partly held matrix comes with its GPU rows ([`Self::adopt`]).
        if self.is_off() || w.first_held() > 0 {
            return false;
        }
        let mut state = self.state();
        let percent = self.upload_percent(w.ty());
        if let Err(e) = state.upload(w, percent) {
            self.turn_off(&mut state, &format!("uploading weights: {e}"));
            return false;
        }
        let k = key(w);
        let rows = state.matrices.get(&k).map(|m| m.rows);
        self.cpu_records()
            .saw(k, rows, excluded(w, state.all_types, percent));
        rows.is_some()
    }

    /// The GPU side of a split load ([`split_load::load::load`]).
    pub fn split_sink(&self) -> SplitSink<'_, 'a, D> {
        SplitSink {
            backend: self,
            made: BTreeMap::new(),
            last: None,
        }
    }

    /// Take the matrices a split load filled: `matrices` are the loaded
    /// model's, those of `loaded` among them. `restore`, if there is one, reads
    /// back the rows only the GPU has when it fails. Without it, or when it
    /// fails, the backend says [`Backend::lost`] and tells `stop`. Refused with `--gpu-check` and balancing, which read those rows.
    pub fn adopt(
        &self,
        matrices: &[&WeightMatrix<'_>],
        sink: Made<D::Buf>,
        loaded: &SplitLoaded<'_>,
        restore: Option<Restore<'a>>,
        stop: Stop,
    ) -> Result<(), String> {
        if self.check.is_some() || self.balance {
            return Err("a split load has no CPU copy for --gpu-check or --gpu-balance".into());
        }
        // Each CPU buffer has its own address.
        let at: BTreeMap<usize, u64> = loaded
            .held
            .iter()
            .map(|h| (h.data.as_ptr() as usize, h.start))
            .collect();
        let gpu: BTreeMap<u64, usize> = loaded.gpu.iter().map(|g| (g.start, g.bytes)).collect();
        let mut state = self.state();
        let mut taken = 0;
        for w in matrices {
            let k = key(w);
            let Some(start) = at.get(&k.0) else {
                continue;
            };
            let (Some(&bytes), Some(&(format, scale, data))) = (gpu.get(start), sink.0.get(start))
            else {
                continue;
            };
            if state.matrices.contains_key(&k) {
                continue;
            }
            let rows = bytes / w.row_bytes().max(1);
            state.stats.matrices += 1;
            state.stats.weight_bytes += 4 * (scale.1 + data.1) as u64;
            state.matrices.insert(
                k,
                Matrix {
                    format,
                    scale,
                    data,
                    rows,
                    bytes,
                    group: None,
                    percent: [None; 2],
                },
            );
            self.cpu_records().saw(k, Some(rows), "");
            taken += 1;
        }
        if taken != loaded.gpu.len() {
            return Err(format!(
                "{taken} of the {} loaded GPU matrices are the model's",
                loaded.gpu.len()
            ));
        }
        drop(state);
        self.split.store(restore.is_none(), Ordering::Relaxed);
        *self.restore.lock() = restore;
        *self.stop.lock() = Some(stop);
        Ok(())
    }

    /// Choose the layout of the `TQ1_0` matrices uploaded from now on.
    pub fn set_ternary(&self, ternary: Ternary) {
        self.state().ternary = ternary;
    }

    pub fn ternary(&self) -> Ternary {
        self.state().ternary
    }

    /// The GPU memory [`Self::upload`] would take for `w` with `ternary`, in
    /// whole pages.
    pub fn planned_bytes(&self, w: &WeightMatrix<'_>, ternary: Ternary) -> u64 {
        let all_types = self.state().all_types;
        let fit = fits(w, all_types, ternary, self.upload_percent(w.ty()));
        fit.map_or(0, |(format, _, blocks)| {
            let pages = |words: usize| (words as u64 * 4).next_multiple_of(4096);
            pages(blocks) + pages(blocks * FORMATS[format].data_words)
        })
    }

    /// Change the shares of each phase, before anything is uploaded.
    pub fn set_shares(&self, prefill: u8, decode: u8) {
        self.prefill_percent
            .store(prefill.min(100), Ordering::Relaxed);
        self.decode_percent
            .store(decode.min(100), Ordering::Relaxed);
    }

    /// Leave to the CPU the matmuls [`gpu_wins`] says it finishes sooner, of
    /// matrices whose rows the CPU all holds (not after a split load). Off by
    /// default. The words are the same either way.
    pub fn set_choice(&self, on: bool) {
        self.choice.store(on, Ordering::Relaxed);
    }

    fn cpu_instead(&self, w: &WeightMatrix<'_>) -> bool {
        self.choice.load(Ordering::Relaxed)
            && w.first_held() == 0
            && !gpu_wins(w.ty(), w.rows(), w.cols())
    }

    /// Read the sensors while the GPU is still at a submission
    /// (`Runner::heat_beside`). Off by default.
    pub fn set_heat_beside(&self, on: bool) {
        self.state().run.heat_beside = on;
    }

    /// Change the `Q3_K` share, before anything is uploaded.
    pub fn set_head_share(&self, percent: u8) {
        self.head_percent.store(percent.min(100), Ordering::Relaxed);
    }

    pub fn head_share(&self) -> u8 {
        self.head_percent.load(Ordering::Relaxed)
    }

    /// The percent of rows for the GPU in prefill and in decode.
    pub fn shares_of_phases(&self) -> (u8, u8) {
        (
            self.prefill_percent.load(Ordering::Relaxed),
            self.decode_percent.load(Ordering::Relaxed),
        )
    }

    /// Bytes of matrix data whose rows are on the GPU but are computed by the
    /// CPU in one phase, so their pages must stay: the cost of two different
    /// shares.
    pub fn kept_bytes(&self) -> u64 {
        let (least, head) = (self.least_percent(), self.head_share());
        let state = self.state();
        state
            .matrices
            .iter()
            .map(|(k, m)| {
                let least = if k.2 == GgmlType::Q3_K.id() {
                    head
                } else {
                    least
                };
                let rows = share_of(k.3, least).min(m.rows);
                (m.bytes - m.bytes / m.rows * rows) as u64
            })
            .sum()
    }

    /// The share both phases give the GPU; 0 when balancing moves it.
    fn least_percent(&self) -> u8 {
        let (prefill, decode) = self.shares_of_phases();
        let percent = prefill.min(decode);
        // When balancing, the CPU may come to any row.
        if self.balance && percent < 100 {
            0
        } else {
            percent
        }
    }

    /// The bytes at the start of `w`'s data that the GPU computes in both
    /// phases, so that the CPU never reads them while the GPU is on.
    pub fn gpu_bytes(&self, w: &WeightMatrix<'_>) -> usize {
        let percent = match w.ty() {
            GgmlType::Q3_K => self.head_share(),
            _ => self.least_percent(),
        };
        self.state().matrices.get(&key(w)).map_or(0, |m| {
            let rows = share_of(w.rows(), percent).min(m.rows);
            m.bytes / m.rows * rows
        })
    }

    /// Give the CPU an interleaved copy of the rows of a `Q4_0` or `Q8_0`
    /// matrix that it computes: those past what the GPU computes in both
    /// phases, or all of it if the GPU has none. Call after the uploads, with
    /// the shares settled. The bytes copied now; `w`'s own bytes are not
    /// changed. Only worth it on a CPU with DotProd.
    pub fn interleave(&mut self, w: &WeightMatrix<'_>) -> Result<usize, String> {
        let k = key(w);
        if w.first_held() > 0 || self.interleaved.contains_key(&k) {
            return Ok(0);
        }
        let first = self.gpu_bytes(w) / w.row_bytes().max(1);
        let Some(copy) = interleave::Interleaved::new(w, first)? else {
            return Ok(0);
        };
        let bytes = copy.bytes();
        self.interleaved.insert(k, copy);
        Ok(bytes)
    }

    /// The percent of rows the GPU holds: room to grow when balancing.
    fn upload_percent(&self, ty: GgmlType) -> u8 {
        if ty == GgmlType::Q3_K {
            return self.head_share();
        }
        let (prefill, decode) = self.shares_of_phases();
        let most = prefill.max(decode);
        match most {
            0 => 0,
            _ if self.balance => most.saturating_add(BALANCE_ROOM).min(100),
            _ => most,
        }
    }

    fn phase(&self) -> Phase {
        if self.phase.load(Ordering::Relaxed) == Phase::Decode as u8 {
            Phase::Decode
        } else {
            Phase::Prefill
        }
    }

    /// Percent of rows of a matrix of type `ty` for the GPU now.
    fn percent(&self, ty: GgmlType) -> u8 {
        if ty == GgmlType::Q3_K {
            return self.head_share();
        }
        match self.phase() {
            Phase::Prefill => self.shares_of_phases().0,
            Phase::Decode => self.shares_of_phases().1,
        }
    }

    fn cpu_records(&self) -> Guard<'_, Cpu> {
        self.cpu_records.lock()
    }

    /// Submissions and their parts by kind of call, if recorded.
    pub fn gpu_records(&self) -> Vec<GpuRecord> {
        self.state()
            .records
            .as_ref()
            .map_or_else(Vec::new, Gpu::rows)
    }

    /// CPU calls on matrices by kind. Without [`Config::record`] only those in
    /// a phase that wanted the GPU (the fallbacks) are kept, and not timed.
    pub fn cpu_records_taken(&self) -> Vec<CpuRecord> {
        self.cpu_records().rows()
    }

    /// Say that these matrices multiply the same input. Those on the GPU are
    /// then computed together when the first of them is called.
    pub fn share_input(&self, mats: &[&WeightMatrix<'_>]) {
        let mut state = self.state();
        let mut members: Vec<Key> = Vec::new();
        for w in mats {
            let k = key(w);
            let fits = members
                .first()
                .is_none_or(|first| (first.2, first.4) == (k.2, k.4));
            if fits
                && !members.contains(&k)
                && state.matrices.get(&k).is_some_and(|m| m.group.is_none())
            {
                members.push(k);
            }
        }
        if members.len() < 2 {
            return;
        }
        let group = state.groups.len();
        for k in &members {
            if let Some(m) = state.matrices.get_mut(k) {
                m.group = Some(group);
            }
        }
        state.groups.push(members);
    }

    pub fn is_off(&self) -> bool {
        self.off.load(Ordering::Relaxed)
    }

    /// The arena a split load of these shapes needs, for chunks of `chunk`
    /// tokens. `None`: the device has no fixed arena.
    pub(crate) fn plan_memory(
        &self,
        shapes: &[plan::Shape],
        weights: u64,
        chunk: usize,
    ) -> Option<MemoryPlan> {
        let state = self.state();
        let free = state.run.dev.free_bytes()?;
        let kernels = State::<D>::kernels_of(&state.kernels, shapes);
        Some(MemoryPlan {
            chunk,
            weights,
            code: state.run.preallocation_bytes(&kernels),
            scratch: plan::scratch(shapes, chunk).bytes(),
            free,
        })
    }

    pub(crate) fn reserve(&self, shapes: &[plan::Shape], chunk: usize) -> Result<(), String> {
        self.state().reserve(shapes, chunk)
    }

    /// Record where the time between submissions goes. Off by default.
    pub fn set_trace(&self, level: TraceLevel) {
        let mut state = self.state();
        state.trace.level = level;
        state.trace.restart();
    }

    /// The trace of prompt reading and of writing, in that order.
    pub fn trace(&self) -> [PhaseTrace; 2] {
        self.state().trace.phases
    }

    pub fn stats(&self) -> Stats {
        self.state().counters()
    }

    /// What the buffers for activations and outputs are.
    pub fn scratch_memory(&self) -> &'static str {
        self.state().run.dev.scratch_memory()
    }

    /// Give up the clock request. Also done when the backend is dropped.
    pub fn release(&self) {
        self.state().release_clock();
    }

    /// The device, for tests.
    pub fn with_device<R>(&self, f: impl FnOnce(&mut D) -> R) -> R {
        f(&mut self.state().run.dev)
    }

    fn turn_off(&self, state: &mut State<D>, why: &str) {
        let first = !self.off.swap(true, Ordering::Relaxed);
        state.ready.clear();
        // The only copy of the rows stays where it is, unused.
        if self.split.load(Ordering::Relaxed) {
            self.fault(state, why, false);
            return;
        }
        if first {
            warn(format_args!("gpu: turned off, finishing on the CPU: {why}"));
        }
        state.release_clock();
        state.free_weights();
        // After the GPU's copy is freed: its memory may be where the rows go.
        let restore = self.restore.lock().take();
        if let Some(restore) = restore {
            match restore() {
                Ok(rows) => {
                    *self.restored.lock() = Some(rows.into_iter().collect());
                }
                Err(e) => self.fault(
                    state,
                    &format!("{why}; the rows only the GPU had cannot be read again: {e}"),
                    true,
                ),
            }
        }
    }

    /// Say that rows are lost, and why. The first reason stays, except that a
    /// hung GPU is never forgotten.
    fn fault(&self, state: &State<D>, why: &str, gone: bool) {
        let hung = state.run.hung();
        let mut fault = self.fault.lock();
        self.lost.store(true, Ordering::Release);
        if fault.as_ref().is_some_and(|f| f.hung || !hung) {
            return;
        }
        let new = Fault {
            why: String::from(why),
            hung,
            gone,
        };
        warn(format_args!("gpu: no result can be used: {why}"));
        if let Some(stop) = &*self.stop.lock() {
            stop(&new);
        }
        *fault = Some(new);
    }

    /// Why [`Backend::lost`] is true.
    pub fn fault_now(&self) -> Option<Fault> {
        self.fault.lock().clone()
    }

    /// Use the GPU again after a fault that left it idle with its rows, such as
    /// a heat stop once it has cooled. No session may go on from a step that
    /// returned an error, and none does: see [`Backend::lost`].
    pub fn recover(&self) -> Result<(), String> {
        let mut state = self.state();
        let Some(fault) = self.fault_now() else {
            return Ok(());
        };
        if fault.hung {
            return Err(format!("the GPU hung: {}", fault.why));
        }
        if fault.gone {
            return Err(format!("the model must be loaded again: {}", fault.why));
        }
        if state.running.is_some() {
            return Err("a submission has not been waited for".into());
        }
        state.run.recover()?;
        state.ready.clear();
        *self.fault.lock() = None;
        self.lost.store(false, Ordering::Release);
        self.off.store(false, Ordering::Relaxed);
        warn(format_args!("gpu: recovered from: {}", fault.why));
        Ok(())
    }

    /// The rows of `w` before its CPU part, read back after the GPU is off;
    /// `None`, and [`Backend::lost`], when they cannot be had.
    fn lost_rows(&self, w: &WeightMatrix<'_>) -> Option<&'a [u8]> {
        let restored = self.restored.lock().is_some();
        if !restored {
            let mut state = self.state();
            self.turn_off(&mut state, "the CPU needs rows only the GPU has");
        }
        let at = w.held_data().as_ptr() as usize;
        let rows = self
            .restored
            .lock()
            .as_ref()
            .and_then(|r| r.get(&at).copied());
        // Restored, but not these: a matrix that was never adopted.
        if rows.is_none() && !self.lost.load(Ordering::Acquire) {
            let state = self.state();
            self.fault(&state, "rows of a split matrix are in no memory", true);
        }
        rows
    }

    /// Compute `rows` of `w` on the CPU with `run`, which sees only matrices
    /// that are wholly in host memory.
    fn cpu_rows(
        &self,
        w: &WeightMatrix<'_>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
        run: &CpuRun<'_>,
    ) {
        // Nothing of this step will be used: fill, and be quick about it.
        if self.lost.load(Ordering::Acquire) {
            return out.fill(f32::NAN);
        }
        let copy = if self.interleaved.is_empty() {
            None
        } else {
            self.interleaved.get(&key(w))
        };
        let first = copy.map_or(w.first_held(), |c| c.first);
        if first == 0 {
            return match copy.and_then(interleave::Interleaved::matrix) {
                Some(x4) => run(&x4, rows, out),
                None => run(w, rows, out),
            };
        }
        let tail = match copy {
            Some(copy) => copy.matrix(),
            None => w.part(first..w.rows()),
        };
        let Some(tail) = tail else {
            panic!("a partly held matrix of a type that cannot be split");
        };
        if rows.start >= first {
            return run(&tail, rows.start - first..rows.end - first, out);
        }
        // Rows before `first`: the file's, or those read back after a split
        // load.
        let head = match copy {
            Some(_) => w.part(0..first),
            None => {
                let Some(bytes) = self.lost_rows(w) else {
                    return out.fill(f32::NAN);
                };
                WeightMatrix::new(w.ty(), first, w.cols(), bytes)
            }
        };
        let Some(head) = head else {
            panic!("the rows read again have the wrong length");
        };
        if rows.end <= first {
            return run(&head, rows, out);
        }
        // Both parts: each writes its own block, then they are interleaved.
        let (a, b) = (first - rows.start, rows.end - first);
        let mut low = vec![0.0; tokens * a];
        let mut high = vec![0.0; tokens * b];
        run(&head, rows.start..first, &mut low);
        run(&tail, 0..b, &mut high);
        for ((out, low), high) in out
            .chunks_exact_mut(a + b)
            .zip(low.chunks_exact(a))
            .zip(high.chunks_exact(b))
        {
            out[..a].copy_from_slice(low);
            out[a..].copy_from_slice(high);
        }
    }

    /// Run the call on the GPU. False: nothing in `out` may be used.
    #[allow(clippy::too_many_arguments)]
    fn offload(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) -> bool {
        if self.is_off() || tokens == 0 || self.cpu_instead(w) {
            return false;
        }
        // Shared matrices go through `start_matmul`, and worker threads must
        // not wait for the GPU.
        let percent = self.percent(w.ty());
        if percent < 100 || !shapes_fit(w, x, xq, xq_k, tokens, &rows, out.len()) {
            return false;
        }
        let key = key(w);
        let mut state = self.state();
        // Turned off while this call waited for the lock.
        if self.is_off() {
            return false;
        }
        // All of its rows must be there, and the call must start on a group of
        // the layout.
        let Some(group) = state
            .matrices
            .get(&key)
            .filter(|m| m.rows == w.rows() && rows.start.is_multiple_of(FORMATS[m.format].r))
            .map(|m| m.group)
        else {
            return false;
        };
        let q8 = w.ty().activation_kind() == Some(ActivationKind::Q8_0);
        let (xq, xq_k) = (xq.filter(|_| q8), xq_k.filter(|_| !q8));
        let start = Instant::now();
        let first = *state.first_call.get_or_insert(start);
        let before = state.counters();
        state.trace.enter(self.phase());
        let done = match group {
            Some(group) if rows == (0..w.rows()) => {
                state.run_grouped(key, group, xq, xq_k, tokens, out)
            }
            _ => state.run_matmuls(&[(key, rows)], xq, xq_k, tokens, &mut [out]),
        };
        state.stats.times.offload += start.elapsed();
        state.stats.times.span = first.elapsed();
        state.record(key, self.phase(), tokens, true, before);
        match done {
            Ok(()) => {
                state.stats.gpu_calls += 1;
                true
            }
            Err(e) => {
                self.turn_off(&mut state, &e);
                false
            }
        }
    }

    /// Note a CPU computation of rows of a matrix, and run it.
    fn on_cpu(&self, w: &WeightMatrix<'_>, rows: &Range<usize>, run: impl FnOnce()) {
        let percent = self.percent(w.ty());
        // Only when all was meant for the GPU: workers that share a matrix
        // must not queue for the lock.
        if percent == 100 {
            self.count_cpu(w);
        }
        let off = self.is_off();
        let taken = self
            .cpu_records()
            .take(key(w), w, self.phase(), percent, off, rows);
        let Some(taken) = taken else {
            return run();
        };
        let start = Instant::now();
        run();
        let time = start.elapsed();
        self.cpu_records().add(taken, time);
    }

    /// Count a CPU computation of an uploaded matrix.
    fn count_cpu(&self, w: &WeightMatrix<'_>) {
        // Also after turning off has freed the matrices.
        if self.cpu_records().uploaded(&key(w)) {
            self.state().stats.cpu_calls += 1;
        }
    }

    /// [`Self::verify`] of the GPU's rows of a shared call.
    #[allow(clippy::too_many_arguments)]
    fn verify_shared(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: usize,
        out: &mut [f32],
    ) {
        if self.check.is_none() {
            return;
        }
        let total = w.rows();
        let mut got: Vec<f32> = out
            .chunks_exact(total)
            .flat_map(|t| &t[..rows])
            .copied()
            .collect();
        self.verify(w, x, xq, xq_k, tokens, 0..rows, &mut got);
        for (out, got) in out.chunks_exact_mut(total).zip(got.chunks_exact(rows)) {
            out[..rows].copy_from_slice(got);
        }
    }

    /// `--gpu-check`: compare the GPU's `out` with the CPU's.
    #[allow(clippy::too_many_arguments)]
    fn verify(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        let Some(report) = &self.check else {
            return;
        };
        let mut want = vec![0.0; out.len()];
        let width = rows.len();
        let first = rows.start;
        self.cpu.matmul(w, x, xq, xq_k, tokens, rows, &mut want);
        self.state().stats.checked_words += out.len() as u64;
        if let Some(i) = (0..out.len()).find(|&i| out[i].to_bits() != want[i].to_bits()) {
            report(&format!(
                "{} {}x{}, {tokens} tokens: token {} row {}: GPU {:#010x}, CPU {:#010x}",
                w.ty().name(),
                w.rows(),
                w.cols(),
                i / width,
                first + i % width,
                out[i].to_bits(),
                want[i].to_bits()
            ));
            // The CPU's words are the reference.
            out.copy_from_slice(&want);
        }
    }
}

impl<D: Device> Drop for GpuBackend<'_, D> {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        state.release_clock();
    }
}

impl<D> Backend for GpuBackend<'_, D>
where
    D: Device + Send,
    D::Buf: Send,
{
    /// The CPU backend's name once the GPU is off.
    fn name(&self) -> &'static str {
        if self.is_off() {
            self.cpu.name()
        } else {
            "a650-kgsl+cpu"
        }
    }

    fn lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.cpu.wants_wide_rows(w)
    }

    fn begin_phase(&self, phase: Phase) {
        // A new prefill starts from good state only, so a GPU that has cooled
        // can take it.
        if phase == Phase::Prefill && self.lost() {
            if let Err(e) = self.recover() {
                warn(format_args!("gpu: {e}"));
            }
        }
        self.phase.store(phase as u8, Ordering::Relaxed);
        if phase == Phase::Prefill {
            self.state().trace.restart();
        }
    }

    fn takes_whole(&self, w: &WeightMatrix<'_>) -> bool {
        self.percent(w.ty()) == 100
            && !self.is_off()
            && !self.cpu_instead(w)
            && self
                .state()
                .matrices
                .get(&key(w))
                .is_some_and(|m| m.rows == w.rows())
    }

    fn shares(&self, w: &WeightMatrix<'_>) -> bool {
        let percent = self.percent(w.ty());
        percent > 0
            && percent < 100
            && !self.is_off()
            && !self.cpu_instead(w)
            && share_of(w.rows(), percent) > 0
            && self.state().matrices.contains_key(&key(w))
    }

    fn start_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
    ) -> usize {
        if !self.shares(w) || tokens == 0 {
            return 0;
        }
        let Some(out) = tokens.checked_mul(w.rows()) else {
            return 0;
        };
        if !shapes_fit(w, x, xq, xq_k, tokens, &(0..w.rows()), out) {
            return 0;
        }
        let k = key(w);
        let mut state = self.state();
        if self.is_off() || state.running.is_some() {
            return 0;
        }
        let Some(there) = state.matrices.get(&k).map(|m| m.rows) else {
            return 0;
        };
        let percent = state.matrices[&k].percent[self.phase() as usize];
        let rows = share_of(w.rows(), percent.unwrap_or(self.percent(w.ty()))).min(there);
        if rows == 0 {
            return 0;
        }
        let q8 = w.ty().activation_kind() == Some(ActivationKind::Q8_0);
        let start = Instant::now();
        state.first_call.get_or_insert(start);
        let before = state.counters();
        state.trace.enter(self.phase());
        let done = state.start(k, xq.filter(|_| q8), xq_k.filter(|_| !q8), tokens, rows);
        state.stats.times.offload += start.elapsed();
        state.record(k, self.phase(), tokens, true, before);
        match done {
            Ok(()) => rows,
            Err(e) => {
                self.turn_off(&mut state, &e);
                0
            }
        }
    }

    fn finish_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> bool {
        let rows = {
            let mut state = self.state();
            let start = Instant::now();
            let before = state.counters();
            let done = state.finish(w.rows(), out);
            state.stats.times.offload += start.elapsed();
            state.record(key(w), self.phase(), tokens, false, before);
            if let Some(first) = state.first_call {
                state.stats.times.span = first.elapsed();
            }
            match done {
                Ok(done) => {
                    state.stats.gpu_calls += 1;
                    if self.balance {
                        state.rebalance(&done, self.phase(), w.rows());
                    }
                    done.rows
                }
                Err(e) => {
                    self.turn_off(&mut state, &e);
                    return false;
                }
            }
        };
        self.verify_shared(w, x, xq, xq_k, tokens, rows, out);
        true
    }

    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        if self.offload(w, x, xq, xq_k, tokens, rows.clone(), out) {
            self.verify(w, x, xq, xq_k, tokens, rows, out);
        } else {
            self.on_cpu(w, &rows.clone(), || {
                self.cpu_rows(w, tokens, rows, out, &|w, rows, out| {
                    self.cpu.matmul(w, x, xq, xq_k, tokens, rows, out)
                })
            });
        }
    }

    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        if self.offload(w, x.f32, x.q8, x.q8_k, 1, rows.clone(), out) {
            self.verify(w, x.f32, x.q8, x.q8_k, 1, rows, out);
        } else {
            self.on_cpu(w, &rows.clone(), || {
                self.cpu_rows(w, 1, rows, out, &|w, rows, out| {
                    self.cpu.matvec(w, x, rows, out)
                })
            });
        }
    }

    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.cpu.quantize_row_q8_0(x, out);
    }

    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.cpu.quantize_row_q8_k(x, out);
    }

    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.cpu.rmsnorm(out, x, weight, eps);
    }

    fn softmax(&self, x: &mut [f32]) {
        self.cpu.softmax(x);
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.cpu.dot(a, b)
    }

    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.cpu.axpy(a, x, y);
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.cpu.silu_mul(gate, up);
    }

    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.cpu.conv_silu(data, state, weights, channels);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u16],
        v: &[u16],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.cpu.attention_head_f16_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        );
    }

    fn attention_head_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.cpu
            .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out);
    }

    fn attention_head_q8(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.cpu
            .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out);
    }

    fn attention_head(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.cpu
            .attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
    }

    fn attention_head_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        v: &[f32],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.cpu.attention_head_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        );
    }

    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.cpu.kv_scores4(codec, q, rows, scale, out);
    }
    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.cpu.kv_accumulate4(codec, p, rows, out);
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.cpu.kv_weights(logits, floor)
    }
    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.cpu.kv_scores(codec, q, rows, scale, out);
    }
    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.cpu.kv_accumulate(codec, p, rows, out);
    }

    fn delta_net_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        gate: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        self.cpu
            .delta_net_step(state, q, k, v, beta, gate, delta, out);
    }
}
