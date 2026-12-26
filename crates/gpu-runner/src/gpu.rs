//! One submission at a time over an abstract device: the KGSL one on the
//! phone, a simulated one in host tests.

use core::time::Duration;

use adreno::dispatch::{
    emit, texel_table_words, BindingKind, Buffer, Dispatch, Grid, Request, ShaderMetadata,
    UavTable, FENCE_COMPLETE, MAX_BINDINGS, MAX_PUSH_DWORDS, MAX_TEXELS,
};
use adreno::pm4::{event, op, Stream};
use adreno::DeviceAddr;
use adreno_package::{flags, Package, Param, ParamKind, REGID_NONE};

use crate::heat::{self, HeatError};
use crate::store::{add, fill, text, List, Text};

/// The unit a device with an arena hands memory out in.
pub const ARENA_PAGE: u64 = 4096;

/// The arena a buffer of `words` words takes.
pub fn page_bytes(words: usize) -> u64 {
    (words as u64 * 4).max(1).next_multiple_of(ARENA_PAGE)
}

/// The most workgroups one dispatch may have.
pub const MAX_GROUPS: u64 = 1 << 24;
/// The most words one buffer may have: 512 MiB, enough for the whole `Q3_K`
/// output head of a 248320-token vocabulary in one.
pub const MAX_WORDS: usize = 1 << 27;
/// The most `gpuss` thermal zones.
pub const MAX_ZONES: usize = 16;
/// The most kernels whose code one runner holds.
pub const MAX_KERNELS: usize = 128;
/// The most immediate words of one package.
pub const MAX_IMMEDIATES: usize = 512;
/// The thermal zone readings of [`Device::zones`].
pub type Zones = List<Option<i64>, MAX_ZONES>;

/// Word of the fence buffer the last packet of a watched submission writes a
/// number of its own to. [`Runner::batch`] waits for it: each dispatch resets
/// and completes word 0, so that one says nothing about the dispatches after.
pub const MARKER_WORD: usize = 1;
/// Words of the fence buffer for the 64-bit GPU counter at the start and end.
const START_WORD: usize = 2;
const END_WORD: usize = 4;
/// The always-on counter's rate (Mesa `tu_device.cc` lines 1184-1185, MIT,
/// commit fec8830e9c94b1d67f3d8469467d5529fb2978cd).
const TICK_HZ: u64 = 19_200_000;
/// `CP_EVENT_WRITE_0_TIMESTAMP`: write the counter, not the packet's value
/// (Mesa `adreno_pm4.xml`, MIT).
const EVENT_TIMESTAMP: u32 = 1 << 30;
/// Words of one job's descriptor table, a multiple of the 64-byte alignment.
const TABLE_WORDS: usize = texel_table_words(MAX_TEXELS).next_multiple_of(16);
/// The most jobs of one batch that may use texel buffers.
const MAX_TABLES: usize = 256;
/// Once a reading is this hot, every submission reads the sensors again.
const EVERY_TIME_MC: i64 = 55_000;

/// Where [`Device::alloc_with`] puts a buffer, for experiments.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Memory {
    /// Write-back and I/O coherent; else write-combined.
    pub cached: bool,
    /// `KGSL_MEMALIGN`: log2 of the alignment asked for, 0 for none. A hint.
    pub align_log2: u8,
}

/// Fence words of the counters around each job of a batch.
const JOB_WORD: usize = 8;
/// The most jobs whose counters fit in the fence buffer.
const MAX_TIMED_JOBS: usize = 256;

/// Poll for `value` at word `at` of `buf` for up to `spin` before sleeping.
#[derive(Debug, Clone, Copy)]
pub struct Watch<B> {
    pub buf: B,
    pub at: usize,
    pub value: u32,
    pub spin: Duration,
}

pub trait Device {
    /// A buffer handle. Buffers live until freed.
    type Buf: Copy;
    fn chip_id(&self) -> u32;
    fn alloc(&mut self, words: usize) -> Result<Self::Buf, Text>;
    /// A buffer the CPU reads or writes on every call: cached where the
    /// device can do that coherently.
    fn alloc_scratch(&mut self, words: usize) -> Result<Self::Buf, Text> {
        self.alloc(words)
    }
    /// A buffer of the given kind, or the nearest the device has.
    fn alloc_with(&mut self, words: usize, _memory: Memory) -> Result<Self::Buf, Text> {
        self.alloc(words)
    }
    /// Give `buf`'s memory back; it must not be used again. False, and the
    /// memory is kept, while a submission may still be running.
    fn free(&mut self, _buf: Self::Buf) -> bool {
        false
    }
    /// Bytes [`Self::alloc`] can still give, in whole [`ARENA_PAGE`]s, for a
    /// device with a fixed arena.
    fn free_bytes(&self) -> Option<u64> {
        None
    }
    /// The allocation flags the driver reports for `buf`.
    fn flags(&self, _buf: Self::Buf) -> u64 {
        0
    }
    /// What [`Self::alloc_scratch`] gives, for reports.
    fn scratch_memory(&mut self) -> &'static str {
        "plain"
    }
    /// Whether a submission may still be running: its completion was never
    /// seen. Nothing the GPU can reach may then be touched or reused.
    fn hung(&self) -> bool {
        false
    }
    /// Free every buffer at once, for a user that gives the device back.
    /// False, and nothing freed: the device cannot, or may still be running.
    fn free_all(&mut self) -> bool {
        false
    }
    /// How much the next submission counts towards the device's next look at
    /// the temperature: 1 for a chunk of up to 16 prompt tokens, more for a
    /// longer one, so that a device that looks every so many submissions looks
    /// as often per token and in time. Applies to the next [`Self::begin`]
    /// only; without a call it is 1.
    fn pace_weight(&mut self, _weight: u32) {}
    /// Applies to the next [`Self::submit`] only.
    fn watch(&mut self, _watch: Watch<Self::Buf>) {}
    fn addr(&self, buf: Self::Buf) -> DeviceAddr;
    fn words(&self, buf: Self::Buf) -> usize;
    /// Only while nothing is submitted.
    fn write(&mut self, buf: Self::Buf, at: usize, data: &[u32]);
    /// Only after the submission that wrote the words has completed.
    fn read(&self, buf: Self::Buf, at: usize, data: &mut [u32]);
    /// [`Self::read`] of float bit patterns.
    fn read_f32(&mut self, buf: Self::Buf, at: usize, data: &mut [f32]) {
        let mut words = [0; 64];
        for (i, part) in data.chunks_mut(words.len()).enumerate() {
            let words = &mut words[..part.len()];
            self.read(buf, at + i * 64, words);
            for (o, &w) in part.iter_mut().zip(words.iter()) {
                *o = f32::from_bits(w);
            }
        }
    }
    /// The GPU's own busy time of the submission that just completed, for a
    /// device that keeps count. Only with `Runner::timestamps`.
    fn ran(&mut self, _busy: Duration) {}
    /// Submit `dwords` of `ib` and return without waiting. Nothing may be
    /// written or read until [`Self::end`].
    fn begin(&mut self, ib: Self::Buf, dwords: usize) -> Result<(), Text>;
    /// Wait for the submission of [`Self::begin`] and return the time from
    /// submission to completion.
    fn end(&mut self) -> Result<Duration, Text>;
    /// The `gpuss` zones in millidegrees.
    fn zones(&mut self) -> Zones;
    /// The GPU clock in Hz, when readable.
    fn clock_hz(&self) -> Option<u64>;
    /// Ask for (or give up) the highest GPU power level for this context.
    fn max_clock(&mut self, on: bool) -> Result<(), Text>;
    /// Time since any fixed point, never going back: for heat readings and
    /// their cost.
    #[cfg(feature = "std")]
    fn now(&mut self) -> Duration {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed()
    }
    /// Time since any fixed point, never going back: for heat readings and
    /// their cost.
    #[cfg(not(feature = "std"))]
    fn now(&mut self) -> Duration;
}

/// Words of the command buffer. Without `alloc` the runner holds two copies of it
/// in place.
#[cfg(feature = "alloc")]
pub const IB_WORDS: usize = 16 * 1024;
#[cfg(not(feature = "alloc"))]
pub const IB_WORDS: usize = 4 * 1024;

/// A parsed package ready to dispatch. Binding follows its parameter table:
/// buffers go to the pointer and texel buffer entries and scalars to the
/// scalar entries, each in table order. A texel buffer's length must be a
/// multiple of 4 words.
#[derive(Debug)]
pub struct Loaded {
    pub name: &'static str,
    pub package: Package<'static>,
    immediates: List<u32, MAX_IMMEDIATES>,
    pointers: List<Param, MAX_BINDINGS>,
    bindings: List<BindingKind, MAX_BINDINGS>,
    /// Words of the push block the scalars go to.
    scalar_words: List<usize, MAX_PUSH_DWORDS>,
}

pub fn load(name: &'static str, bytes: &'static [u8]) -> Result<Loaded, Text> {
    let package = Package::parse(bytes).map_err(|e| text!("{name}: package: {e:?}"))?;
    if package.pvt_bytes_per_fiber != 0 {
        return Err(text!("{name}: private memory is not supported"));
    }
    let full = |_| text!("{name}: the package has too many parameters or immediates");
    let mut immediates = Default::default();
    let mut pointers = Default::default();
    let mut bindings = Default::default();
    let mut scalar_words = Default::default();
    for v in package.immediates() {
        add(&mut immediates, v).map_err(full)?;
    }
    for p in package.params() {
        let binding = match p.kind {
            ParamKind::Pointer if p.texel => BindingKind::Texel,
            ParamKind::Pointer => {
                // Buffers are page aligned.
                if p.align > 4096 {
                    return Err(text!("{name}: buffer alignment {} is too large", p.align));
                }
                BindingKind::ConstAddr {
                    dword: package.push_const_dword + p.offset / 4,
                }
            }
            ParamKind::Scalar => {
                add(&mut scalar_words, usize::from(p.offset / 4)).map_err(full)?;
                continue;
            }
        };
        add(&mut bindings, binding).map_err(full)?;
        add(&mut pointers, p).map_err(full)?;
    }
    Ok(Loaded {
        name,
        immediates,
        package,
        pointers,
        bindings,
        scalar_words,
    })
}

impl Loaded {
    /// The buffer parameters, in the order buffers are passed.
    pub fn pointers(&self) -> &[Param] {
        &self.pointers
    }

    pub fn scalar_count(&self) -> usize {
        self.scalar_words.len()
    }

    pub fn metadata(&self) -> ShaderMetadata<'_> {
        let p = &self.package;
        let flag = |f| p.flags & f != 0;
        let register = |r: u8| (r != REGID_NONE).then_some(r);
        ShaderMetadata {
            full_regs: p.full_regs.into(),
            half_regs: p.half_regs.into(),
            branchstack: p.branchstack.into(),
            merged_regs: flag(flags::MERGED_REGS),
            early_preamble: flag(flags::EARLY_PREAMBLE),
            thread128: flag(flags::DOUBLE_THREADSIZE),
            constlen: p.constlen_vec4.into(),
            instrlen: p.instrlen,
            local_size: p.local_size.map(u32::from),
            shared_bytes: p.shared_bytes,
            private_bytes_per_fiber: 0,
            private_per_wave: flag(flags::PVT_PER_WAVE),
            workgroup_id_reg: register(p.workgroup_id_regid),
            local_id_reg: register(p.local_id_regid),
            imm_base_vec4: u32::from(p.imm_const_dword / 4),
            immediates: &self.immediates,
            length_const: None,
            num_groups_const: None,
            push_const: (p.push_bytes != 0).then_some(p.push_const_dword),
            bindings: &self.bindings,
        }
    }

    /// The push block with these scalars; address words are zero.
    pub fn push_words(&self, scalars: &[u32]) -> List<u32, MAX_PUSH_DWORDS> {
        let mut words = Default::default();
        // `Package::parse` keeps the push block within MAX_PUSH_DWORDS.
        let full = fill(&mut words, usize::from(self.package.push_bytes / 4), 0);
        debug_assert!(full.is_ok());
        for (&at, &v) in self.scalar_words.iter().zip(scalars) {
            if let Some(w) = words.get_mut(at) {
                *w = v;
            }
        }
        words
    }
}

/// The hottest GPU readings seen.
#[derive(Debug, Default, Clone, Copy)]
pub struct Heat {
    pub start_mc: Option<i64>,
    pub max_mc: Option<i64>,
    pub last_mc: Option<i64>,
}

/// One device and its command buffer.
#[allow(missing_debug_implementations)]
pub struct Runner<D: Device> {
    pub dev: D,
    ib: D::Buf,
    fence: D::Buf,
    code: List<(&'static str, D::Buf), MAX_KERNELS>,
    /// Descriptor tables, one per job of a batch; made when first needed.
    tables: Option<D::Buf>,
    pub heat: Heat,
    pub submissions: u64,
    /// The command stream of the last submission, for failure reports.
    pub last_stream: List<u32, IB_WORDS>,
    stopped: Option<Text>,
    /// A submission ended without the words its kernels write: what it did is
    /// not known.
    broken: bool,
    /// How long to poll for completion before sleeping. Zero: never poll.
    pub spin: Duration,
    /// Record the GPU's counter around each batch, into [`Self::busy`].
    pub timestamps: bool,
    /// GPU time between those counters, over all batches.
    pub busy: Duration,
    /// The sensors are read after a submission when this long has passed since
    /// the last reading, the last one was 55 C or more, or the submission
    /// failed. Zero: after every submission.
    pub heat_every: Duration,
    /// Read the sensors before waiting for a submission, while the GPU is still
    /// at it, instead of after: the same readings and limits, taken at most one
    /// submission earlier, and hidden behind the GPU's run. Off by default.
    pub heat_beside: bool,
    /// Time spent reading the sensors.
    pub heat_time: Duration,
    heat_read: Duration,
    /// Also record the counter before the first job and after each one, into
    /// [`Self::job_ticks`].
    pub time_jobs: bool,
    /// 19.2 MHz ticks of each job of the last batch.
    pub job_ticks: List<u64, MAX_TIMED_JOBS>,
    /// The command buffer being built, reused.
    stream: List<u32, IB_WORDS>,
    /// A batch was begun and not finished.
    pending: Option<Pending>,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
    marker: Option<u32>,
    last: &'static str,
    jobs: usize,
}

impl<D: Device> Runner<D> {
    /// Refuses a warm or unreadable GPU before allocating anything.
    pub fn new(mut dev: D) -> Result<Self, Text> {
        let t = heat::check(&dev.zones(), heat::START_LIMIT_MC)
            .map_err(|e: HeatError| text!("not starting: {e}"))?;
        let ib = dev.alloc(IB_WORDS)?;
        let fence = dev.alloc_scratch(1024)?;
        let heat_read = dev.now();
        Ok(Runner {
            dev,
            ib,
            fence,
            code: Default::default(),
            tables: None,
            heat: Heat {
                start_mc: Some(t),
                max_mc: Some(t),
                last_mc: Some(t),
            },
            submissions: 0,
            last_stream: Default::default(),
            stopped: None,
            broken: false,
            spin: Duration::ZERO,
            timestamps: false,
            busy: Duration::ZERO,
            heat_every: Duration::ZERO,
            heat_beside: false,
            heat_time: Duration::ZERO,
            heat_read,
            stream: Default::default(),
            pending: None,
            time_jobs: false,
            job_ticks: Default::default(),
        })
    }

    /// Whether the GPU may still be running, or ran something other than
    /// what was asked: its memory is not to be trusted or reused.
    pub fn hung(&self) -> bool {
        self.broken || self.dev.hung()
    }

    /// Allow submissions again after a failure that left the GPU idle (a heat
    /// stop, a sensor or a speed vote): not [`Self::hung`], and cool enough to
    /// start.
    pub fn recover(&mut self) -> Result<(), Text> {
        if self.hung() || self.pending.is_some() {
            return Err("the GPU may still be running".into());
        }
        let t = heat::check(&self.dev.zones(), heat::START_LIMIT_MC)
            .map_err(|e| text!("not starting again: {e}"))?;
        self.heat.last_mc = Some(t);
        self.stopped = None;
        Ok(())
    }

    /// Submit a ready stream, then check the heat. After any failure nothing
    /// more is submitted.
    pub fn submit(&mut self, stream: &[u32]) -> Result<Duration, Text> {
        self.begin(stream)?;
        self.end()
    }

    fn begin(&mut self, stream: &[u32]) -> Result<(), Text> {
        if let Some(why) = &self.stopped {
            return Err(text!("stopped earlier: {why}"));
        }
        if stream.len() > IB_WORDS {
            return Err("command stream is too long".into());
        }
        self.dev.write(self.ib, 0, stream);
        self.keep(stream);
        self.submissions += 1;
        let begun = self.dev.begin(self.ib, stream.len());
        if let Err(e) = &begun {
            self.stopped = Some(e.clone());
        }
        begun
    }

    /// Keep a copy of `stream`, at most `IB_WORDS` long.
    fn keep(&mut self, stream: &[u32]) {
        self.last_stream.clear();
        #[cfg(feature = "alloc")]
        self.last_stream.extend_from_slice(stream);
        #[cfg(not(feature = "alloc"))]
        {
            let kept = self.last_stream.extend_from_slice(stream);
            debug_assert!(kept.is_ok());
        }
    }

    /// Whether a reading is due now.
    fn heat_due(&mut self) -> bool {
        self.dev.now().saturating_sub(self.heat_read) >= self.heat_every
            || self.heat.last_mc.is_none_or(|t| t >= EVERY_TIME_MC)
    }

    fn read_heat(&mut self) -> Result<i64, HeatError> {
        let start = self.dev.now();
        let heat = heat::check(&self.dev.zones(), heat::RUN_LIMIT_MC);
        self.heat_time += self.dev.now().saturating_sub(start);
        self.heat_read = start;
        heat
    }

    fn end(&mut self) -> Result<Duration, Text> {
        let early = (self.heat_beside && self.heat_due()).then(|| self.read_heat());
        let done = self.dev.end();
        // A failed submission is always followed by a fresh reading.
        let heat = match early {
            Some(heat) if done.is_ok() => heat,
            _ if done.is_err() || self.heat_due() => self.read_heat(),
            _ => Ok(self.heat.last_mc.unwrap_or_default()),
        };
        match heat {
            Ok(t) => self.heat.last_mc = Some(t),
            Err(HeatError::TooHot(t)) => self.heat.last_mc = Some(t),
            Err(_) => {}
        }
        self.heat.max_mc = self.heat.max_mc.max(self.heat.last_mc);
        // Its completion was never seen, whatever the device says of itself.
        self.broken |= done.is_err();
        let result = match (done, heat) {
            (Ok(t), Ok(_)) => Ok(t),
            (Err(e), Ok(_)) => Err(e),
            (Ok(_), Err(h)) => Err(text!("heat limit: {h}")),
            (Err(e), Err(h)) => Err(text!("{e}; heat limit: {h}")),
        };
        if let Err(e) = &result {
            self.stopped = Some(e.clone());
        }
        result
    }

    /// The arena [`Self::preallocate`] would still take for `kernels`.
    pub fn preallocation_bytes(&self, kernels: &[&Loaded]) -> u64 {
        let mut seen: List<&str, MAX_KERNELS> = Default::default();
        let mut bytes = 0;
        for k in kernels {
            let known = self.code.iter().any(|c| c.0 == k.name) || seen.contains(&k.name);
            if !known && add(&mut seen, k.name).is_ok() {
                bytes += page_bytes(k.package.code().len() / 4);
            }
        }
        if self.tables.is_none() {
            bytes += page_bytes(MAX_TABLES * TABLE_WORDS);
        }
        bytes
    }

    /// Upload the code of `kernels` and make the descriptor tables now, in
    /// place of at their first use.
    pub fn preallocate(&mut self, kernels: &[&Loaded]) -> Result<(), Text> {
        for k in kernels {
            self.code(k)?;
        }
        if self.tables.is_none() {
            self.tables = Some(self.dev.alloc(MAX_TABLES * TABLE_WORDS)?);
        }
        Ok(())
    }

    /// Upload a kernel's code once.
    fn code(&mut self, loaded: &Loaded) -> Result<Buffer, Text> {
        let bytes = loaded.package.code();
        let found = self.code.iter().find(|c| c.0 == loaded.name);
        let buf = match found {
            Some(c) => c.1,
            None => {
                if self.code.len() >= MAX_KERNELS {
                    return Err("too many kernels for one runner".into());
                }
                let buf = self.dev.alloc(bytes.len() / 4)?;
                let mut words = [0; 64];
                for (i, part) in bytes.chunks(4 * words.len()).enumerate() {
                    for (w, c) in words.iter_mut().zip(part.chunks_exact(4)) {
                        *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    self.dev.write(buf, 64 * i, &words[..part.len() / 4]);
                }
                add(&mut self.code, (loaded.name, buf))
                    .map_err(|_| Text::from("too many kernels for one runner"))?;
                buf
            }
        };
        Ok(Buffer {
            addr: self.dev.addr(buf),
            size_bytes: bytes.len() as u32,
        })
    }

    /// Dispatch `loaded` with one buffer and its needed length in words per
    /// pointer parameter. Lengths are checked against the buffers here,
    /// before anything is submitted.
    pub fn dispatch(
        &mut self,
        loaded: &Loaded,
        scalars: &[u32],
        groups: [u32; 3],
        buffers: &[(D::Buf, usize)],
    ) -> Result<Duration, Text> {
        self.batch(&[Job {
            loaded,
            scalars,
            groups,
            buffers,
        }])
    }

    /// Several dispatches in one submission. Each one waits for the GPU to be
    /// idle before the next, so later ones may read what earlier ones wrote.
    /// Everything is checked before anything is submitted.
    pub fn batch(&mut self, jobs: &[Job<'_, D::Buf>]) -> Result<Duration, Text> {
        self.begin_batch(jobs)?;
        self.finish_batch()
    }

    /// [`Self::batch`] without the wait: the GPU starts, and the caller must
    /// call [`Self::finish_batch`] before touching any buffer of the jobs.
    pub fn begin_batch(&mut self, jobs: &[Job<'_, D::Buf>]) -> Result<(), Text> {
        // Nothing is written either: a submission may still be running.
        if let Some(why) = &self.stopped {
            return Err(text!("stopped earlier: {why}"));
        }
        if self.pending.is_some() {
            return Err("a batch is already running".into());
        }
        let mut words = core::mem::take(&mut self.stream);
        if words.len() < IB_WORDS {
            fill(&mut words, IB_WORDS, 0).map_err(|_| "no room for a command stream")?;
        }
        let result = self.build_and_begin(jobs, &mut words);
        self.stream = words;
        result
    }

    fn build_and_begin(&mut self, jobs: &[Job<'_, D::Buf>], words: &mut [u32]) -> Result<(), Text> {
        // A watched batch ends in a marker of its own.
        let marker = (!self.spin.is_zero()).then_some(self.submissions as u32 + 3);
        let mut used = 0;
        if self.timestamps {
            used += self.counter(&mut words[used..], START_WORD)?;
        }
        if self.time_jobs {
            if jobs.len() > MAX_TIMED_JOBS {
                return Err("too many jobs to time".into());
            }
            used += self.counter(&mut words[used..], JOB_WORD)?;
        }
        let mut last = "nothing";
        for (index, job) in jobs.iter().enumerate() {
            let loaded = job.loaded;
            let name = loaded.name;
            last = name;
            if job.scalars.len() != loaded.scalar_count()
                || job.buffers.len() != loaded.pointers().len()
            {
                return Err(text!("{name}: arguments do not match the package"));
            }
            let total = job
                .groups
                .iter()
                .try_fold(1u64, |n, &g| n.checked_mul(u64::from(g)));
            if !matches!(total, Some(1..=MAX_GROUPS)) {
                return Err(text!("{name}: bad group counts {:?}", job.groups));
            }
            let mut ranges = [Buffer {
                addr: self.dev.addr(self.fence),
                size_bytes: 0,
            }; MAX_BINDINGS];
            let used_ranges = loaded.bindings.len();
            for (range, (&(buf, len), binding)) in ranges
                .iter_mut()
                .zip(job.buffers.iter().zip(loaded.bindings.iter()))
            {
                let texel = *binding == BindingKind::Texel;
                if len == 0
                    || len > MAX_WORDS
                    || len > self.dev.words(buf)
                    || (texel && !len.is_multiple_of(4))
                {
                    return Err(text!("{name}: a buffer cannot hold {len} words"));
                }
                *range = Buffer {
                    addr: self.dev.addr(buf),
                    size_bytes: len as u32 * 4,
                };
            }
            let code = self.code(loaded)?;
            let push = loaded.push_words(job.scalars);
            let request = Request {
                shader: loaded.metadata(),
                code,
                buffers: &ranges[..used_ranges],
                push: &push,
                // Three dimensions, as Turnip and freedreno dispatch.
                grid: Grid::Groups {
                    counts: job.groups,
                    dims: 3,
                },
                private: None,
                fence: self.dev.addr(self.fence),
                invalidate_before: true,
            };
            let mut table = [0u32; TABLE_WORDS];
            let mut table_at = None;
            if loaded.bindings.contains(&BindingKind::Texel) {
                if index >= MAX_TABLES {
                    return Err(text!("{name}: too many jobs with texel buffers"));
                }
                let buf = match self.tables {
                    Some(b) => b,
                    None => *self
                        .tables
                        .insert(self.dev.alloc(MAX_TABLES * TABLE_WORDS)?),
                };
                table_at = Some((buf, index * TABLE_WORDS));
            }
            let mut stream = Stream::new(&mut words[used..]);
            let uav_table = table_at.map(|(buf, at)| UavTable {
                words: &mut table,
                addr: DeviceAddr(self.dev.addr(buf).get() + 4 * at as u64),
            });
            let done =
                emit(&mut stream, &request, uav_table).map_err(|e| text!("{name}: {e:?}"))?;
            if let Some((buf, at)) = table_at {
                self.dev.write(buf, at, &table);
            }
            let Dispatch::Launched { dwords, .. } = done else {
                return Err(text!("{name}: nothing was launched"));
            };
            used += dwords;
            if self.time_jobs {
                used += self.counter(&mut words[used..], JOB_WORD + 2 * (index + 1))?;
            }
        }
        if jobs.is_empty() {
            return Err("nothing to submit".into());
        }
        if self.timestamps {
            used += self.counter(&mut words[used..], END_WORD)?;
        }
        if let Some(value) = marker {
            let mut stream = Stream::new(&mut words[used..]);
            let at = DeviceAddr(self.dev.addr(self.fence).get() + 4 * MARKER_WORD as u64);
            stream
                .event_timestamp(event::CACHE_FLUSH_TS, at, value, false)
                .map_err(|e| text!("{last}: {e:?}"))?;
            used += stream.len();
        }
        self.dev.write(self.fence, 0, &[0]);
        if let Some(value) = marker {
            self.dev.watch(Watch {
                buf: self.fence,
                at: MARKER_WORD,
                value,
                spin: self.spin,
            });
        }
        self.begin(&words[..used])?;
        self.pending = Some(Pending {
            marker,
            last,
            jobs: jobs.len(),
        });
        Ok(())
    }

    /// Wait for the batch of [`Self::begin_batch`] and check it completed.
    pub fn finish_batch(&mut self) -> Result<Duration, Text> {
        let Pending { marker, last, jobs } = self.pending.take().ok_or("no batch is running")?;
        let time = self.end();
        if self.hung() {
            return time;
        }
        // Also after a heat stop: only a fence that was written says that the
        // GPU is idle.
        let mut fence = [0; 6];
        self.dev.read(self.fence, 0, &mut fence);
        let failed = if fence[0] != FENCE_COMPLETE {
            Some(text!("fence word is {}", fence[0]))
        } else {
            marker
                .filter(|&m| fence[MARKER_WORD] != m)
                .map(|m| text!("end marker is {}, not {m}", fence[MARKER_WORD]))
        };
        if let Some(what) = failed {
            let e = text!("{last}: {what} after completion");
            self.broken = true;
            self.stopped = Some(e.clone());
            return Err(e);
        }
        let time = time?;
        if self.timestamps {
            let at = |i: usize| u64::from(fence[i]) | (u64::from(fence[i + 1]) << 32);
            let ticks = at(END_WORD).saturating_sub(at(START_WORD));
            // A counter that did not advance sensibly is not reported.
            if ticks < TICK_HZ {
                let busy = Duration::from_nanos(ticks * 1_000_000_000 / TICK_HZ);
                self.busy += busy;
                self.dev.ran(busy);
            }
        }
        if self.time_jobs {
            let mut words = [0; 2 * (MAX_TIMED_JOBS + 1)];
            let words = &mut words[..2 * (jobs + 1)];
            self.dev.read(self.fence, JOB_WORD, words);
            let mut ticks = words
                .chunks_exact(2)
                .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32));
            let mut last = ticks.next().unwrap_or(0);
            self.job_ticks.clear();
            for at in ticks {
                add(&mut self.job_ticks, at.saturating_sub(last))
                    .map_err(|_| Text::from("too many jobs to time"))?;
                last = at;
            }
        }
        Ok(time)
    }

    /// A packet that writes the GPU's counter to the fence buffer at `word`.
    fn counter(&self, words: &mut [u32], word: usize) -> Result<usize, Text> {
        let at = DeviceAddr(self.dev.addr(self.fence).get() + 4 * word as u64);
        let mut stream = Stream::new(words);
        let d0 = u32::from(event::RB_DONE_TS) | EVENT_TIMESTAMP;
        stream
            .pkt7(op::EVENT_WRITE, &[d0, at.lo(), at.hi(), 0])
            .map_err(|e| text!("timestamp packet: {e:?}"))?;
        Ok(stream.len())
    }
}

/// One dispatch: see [`Runner::dispatch`].
#[derive(Debug)]
pub struct Job<'a, B> {
    pub loaded: &'a Loaded,
    pub scalars: &'a [u32],
    pub groups: [u32; 3],
    pub buffers: &'a [(B, usize)],
}

/// Buffers by parameter position, grown when a larger one is needed. Old ones
/// stay allocated until the process exits.
#[allow(missing_debug_implementations)]
pub struct Pool<D: Device> {
    slots: List<D::Buf, MAX_BINDINGS>,
}

impl<D: Device> Default for Pool<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Device> Pool<D> {
    pub fn new() -> Self {
        Pool {
            slots: Default::default(),
        }
    }

    /// A buffer of at least `words` words for each position.
    pub fn reserve(
        &mut self,
        run: &mut Runner<D>,
        words: &[usize],
    ) -> Result<List<D::Buf, MAX_BINDINGS>, Text> {
        for (i, &need) in words.iter().enumerate() {
            match self.slots.get(i) {
                Some(&b) if run.dev.words(b) >= need => {}
                Some(_) => self.slots[i] = run.dev.alloc(need)?,
                None => add(&mut self.slots, run.dev.alloc(need)?)
                    .map_err(|_| Text::from("too many buffers in a pool"))?,
            }
        }
        let mut out = Default::default();
        for &buf in self.slots.iter().take(words.len()) {
            add(&mut out, buf).map_err(|_| Text::from("too many buffers in a pool"))?;
        }
        Ok(out)
    }
}
