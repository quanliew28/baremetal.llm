//! Loading a split model so that a failure costs nothing: every heap piece is
//! freed, the GPU's memory is emptied and the started device is kept for the
//! next try. Nothing is leaked before [`Parts::commit`]. [`Gate`] is what the
//! GPU is doing across those tries. `docs/phase27/FAULTS.md`.

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::time::Duration;

use compute::{Backend, WeightMatrix};
use gpu_runner::gpu::{Device, Memory, Watch, Zones};
use gpu_runner::store::Text;
use model_format::{Gguf, Limits};
use model_store::load::IntegrityPolicy;
use model_store::reader::ReadAt;
use platform_api::WorkerPool;
use split_load::load::{self, Held, Loaded, Scratch, Spec, Verify};
use split_load::pipeline;

use crate::sys::{Instant, Mutex};
use crate::{plan, Config, GpuBackend, MemoryPlan, Stop};

/// What the GPU is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Life {
    /// This boot has no GPU.
    NotAsked,
    /// Not started yet.
    Ready,
    /// Started, with no model.
    Running,
    Loaded,
    /// Only a reset of the phone helps.
    Failed,
}

/// The started device while no model has it, and how the loads went.
#[allow(missing_debug_implementations)]
pub struct Gate<D: Device> {
    home: Home<D>,
    life: Life,
    why: Option<String>,
}

type Home<D> = Arc<Mutex<Option<D>>>;

impl<D: Device> Gate<D> {
    /// `asked`: the boot set the GPU up for a model.
    pub fn new(asked: bool) -> Gate<D> {
        Gate {
            home: Arc::new(Mutex::new(None)),
            life: if asked { Life::Ready } else { Life::NotAsked },
            why: None,
        }
    }

    pub fn life(&self) -> Life {
        self.life
    }

    /// Why the last start or load failed.
    pub fn reason(&self) -> Option<&str> {
        self.why.as_deref()
    }

    /// The device for one load, started if it is not yet. `start` fails with
    /// its reason and whether it can be asked again; if not, that is final.
    pub fn begin(
        &mut self,
        start: impl FnOnce() -> Result<D, (String, bool)>,
    ) -> Result<Lent<D>, String> {
        let device = match self.life {
            Life::Running => self.home.lock().take(),
            Life::Ready => match start() {
                Ok(d) => Some(d),
                Err((why, again)) => {
                    if !again {
                        self.life = Life::Failed;
                    }
                    self.why = Some(why.clone());
                    return Err(why);
                }
            },
            Life::NotAsked => return Err("this boot has no GPU".into()),
            Life::Loaded => return Err("a model is already loaded on the GPU".into()),
            Life::Failed => return Err(self.why.clone().unwrap_or_default()),
        };
        // Set now, so a load that never reports back cannot start the GPU twice.
        self.life = Life::Running;
        let device = device.ok_or_else(|| String::from("the GPU is in use"))?;
        Ok(Lent {
            device: Some(device),
            home: self.home.clone(),
        })
    }

    /// What became of the load that had the device.
    pub fn finish(&mut self, loaded: Result<(), &str>) {
        match loaded {
            Ok(()) => {
                self.life = Life::Loaded;
                self.why = None;
            }
            Err(why) => {
                self.why = Some(why.into());
                if self.life == Life::Running && self.home.lock().is_none() {
                    self.life = Life::Failed;
                }
            }
        }
    }

    /// The loaded model was dropped: the device can take another, unless it
    /// kept its memory.
    pub fn unloaded(&mut self) {
        if self.life != Life::Loaded {
            return;
        }
        if self.home.lock().is_some() {
            self.life = Life::Running;
        } else {
            self.life = Life::Failed;
            self.why = Some("the GPU did not give its memory back".into());
        }
    }

    /// The started device, while no model has it.
    pub fn idle<R>(&self, f: impl FnOnce(&mut D) -> R) -> Option<R> {
        self.home.lock().as_mut().map(f)
    }
}

/// A device lent to one load: it goes back, emptied, when this is dropped.
#[allow(missing_debug_implementations)]
pub struct Lent<D: Device> {
    device: Option<D>,
    home: Home<D>,
}

impl<D: Device> Lent<D> {
    pub fn device(&mut self) -> &mut D {
        // Only `drop` takes it.
        self.device.as_mut().expect("a lent device")
    }

    fn get(&self) -> &D {
        self.device.as_ref().expect("a lent device")
    }
}

impl<D: Device> Drop for Lent<D> {
    fn drop(&mut self) {
        if let Some(mut d) = self.device.take() {
            // One that cannot be emptied stays out: its memory is not reused.
            if d.free_all() {
                *self.home.lock() = Some(d);
            }
        }
    }
}

impl<D: Device> Device for Lent<D> {
    type Buf = D::Buf;

    fn chip_id(&self) -> u32 {
        self.get().chip_id()
    }
    fn alloc(&mut self, words: usize) -> Result<D::Buf, Text> {
        self.device().alloc(words)
    }
    fn alloc_scratch(&mut self, words: usize) -> Result<D::Buf, Text> {
        self.device().alloc_scratch(words)
    }
    fn alloc_with(&mut self, words: usize, memory: Memory) -> Result<D::Buf, Text> {
        self.device().alloc_with(words, memory)
    }
    fn free(&mut self, buf: D::Buf) -> bool {
        self.device().free(buf)
    }
    fn hung(&self) -> bool {
        self.get().hung()
    }
    fn free_all(&mut self) -> bool {
        self.device().free_all()
    }
    fn free_bytes(&self) -> Option<u64> {
        self.get().free_bytes()
    }
    fn flags(&self, buf: D::Buf) -> u64 {
        self.get().flags(buf)
    }
    fn scratch_memory(&mut self) -> &'static str {
        self.device().scratch_memory()
    }
    fn pace_weight(&mut self, weight: u32) {
        self.device().pace_weight(weight);
    }
    fn watch(&mut self, watch: Watch<D::Buf>) {
        self.device().watch(watch);
    }
    fn addr(&self, buf: D::Buf) -> adreno::DeviceAddr {
        self.get().addr(buf)
    }
    fn words(&self, buf: D::Buf) -> usize {
        self.get().words(buf)
    }
    fn write(&mut self, buf: D::Buf, at: usize, data: &[u32]) {
        self.device().write(buf, at, data);
    }
    fn read(&self, buf: D::Buf, at: usize, data: &mut [u32]) {
        self.get().read(buf, at, data);
    }
    fn read_f32(&mut self, buf: D::Buf, at: usize, data: &mut [f32]) {
        self.device().read_f32(buf, at, data);
    }
    fn begin(&mut self, ib: D::Buf, dwords: usize) -> Result<(), Text> {
        self.device().begin(ib, dwords)
    }
    fn end(&mut self) -> Result<Duration, Text> {
        self.device().end()
    }
    fn zones(&mut self) -> Zones {
        self.device().zones()
    }
    fn clock_hz(&self) -> Option<u64> {
        self.get().clock_hz()
    }
    fn max_clock(&mut self, on: bool) -> Result<(), Text> {
        self.device().max_clock(on)
    }
    fn now(&mut self) -> Duration {
        self.device().now()
    }
}

/// The file and what its `.sha256` sidecar says.
#[allow(missing_debug_implementations)]
pub struct Source<'s> {
    pub file: &'s mut dyn ReadAt,
    pub sidecar: Option<&'s [u8]>,
    pub policy: IntegrityPolicy,
}

/// How to load, and where heap pieces come from.
#[allow(missing_debug_implementations)]
pub struct Loading<'p> {
    pub config: Config,
    pub spec: Spec,
    pub limits: Limits,
    /// Room for the GGUF header, and the working memory: bytes and words.
    pub header_room: usize,
    pub scratch: usize,
    pub words: usize,
    /// Hash and convert on these cores while the file is read
    /// ([`split_load::pipeline`]); `None`: one core does all in turn.
    pub pool: Option<&'p dyn WorkerPool>,
    /// So many zeroed bytes, or why not.
    pub alloc: &'p mut dyn FnMut(usize) -> Result<Vec<u8>, String>,
    pub stop: Stop,
}

/// Given the parsed file, make the model and pass its matrices to the second
/// argument, which takes them for the GPU. It must keep nothing of either.
pub type Build<'b> = dyn FnMut(
        &Gguf<'_>,
        &mut dyn FnMut(&[&WeightMatrix<'_>]) -> Result<(), String>,
    ) -> Result<(), String>
    + 'b;

/// Aligned for every kernel.
const ALIGN: usize = 64;

/// A tensor's CPU buffer: `len` bytes at `at`.
struct Piece {
    bytes: Vec<u8>,
    at: usize,
    len: usize,
}

/// A load that succeeded, still all given back if dropped.
#[allow(missing_debug_implementations)]
pub struct Parts<D: Device + Send>
where
    D::Buf: Send,
{
    backend: GpuBackend<'static, Lent<D>>,
    header: Vec<u8>,
    pieces: Vec<Piece>,
    /// Each piece's place in the file.
    held: Vec<(u64, usize)>,
    file_len: u64,
    spec: Spec,
    limits: Limits,
    pub sha256: String,
    pub verified: bool,
    /// What the arena was planned for, if asked.
    pub plan: Option<MemoryPlan>,
    /// The one pass over the file.
    pub load_time: Duration,
}

/// Load `source` split into the GPU behind `device` and the heap, over `cpu`.
/// Arena memory is taken as it is needed.
pub fn load_split<D>(
    cpu: &'static dyn Backend,
    device: Lent<D>,
    source: Source<'_>,
    how: Loading<'_>,
    build: &mut Build<'_>,
) -> Result<Parts<D>, String>
where
    D: Device + Send,
    D::Buf: Send,
{
    load_split_planned(cpu, device, source, how, build, None)
}

/// [`load_split`] with the arena planned, if `wanted` is given: the need is
/// worked out before any weight is read, the load is refused if it does not
/// fit, and the rest of it is taken after the weights. `wanted` is the largest
/// prompt chunk; a smaller one is planned if that does not fit, down to
/// [`plan::DEFAULT_CHUNK`].
pub fn load_split_planned<D>(
    cpu: &'static dyn Backend,
    device: Lent<D>,
    source: Source<'_>,
    how: Loading<'_>,
    build: &mut Build<'_>,
    wanted: Option<usize>,
) -> Result<Parts<D>, String>
where
    D: Device + Send,
    D::Buf: Send,
{
    let Loading {
        config,
        spec,
        limits,
        header_room,
        scratch,
        words: word_count,
        pool,
        alloc,
        stop,
    } = how;
    let file = source.file;
    let mut room = alloc(header_room)?;
    let header_len = load::read_header(file, &mut room, &limits, &spec)
        .map_err(|e| e.to_string())?
        .bytes
        .len();
    let file_len = file.size().map_err(|e| e.to_string())?;
    // The header stays, in no more room than it needs.
    let mut kept = alloc(header_len)?;
    kept.copy_from_slice(&room[..header_len]);
    drop(room);
    let header = load::parse_header(&kept, file_len, &limits, &spec).map_err(|e| e.to_string())?;
    let mut pieces = Vec::new();
    for t in &header.tensors {
        let len = t.held_bytes() as usize;
        // An empty one still gets an address of its own.
        let bytes = alloc(len.max(1) + ALIGN - 1).map_err(|e| alloc::format!("{}: {e}", t.name))?;
        let at = bytes.as_ptr().align_offset(ALIGN);
        pieces.push(Piece { bytes, at, len });
    }

    let backend = GpuBackend::new(cpu, device, config)?;
    let (shapes, weights) = plan::shapes(&header);
    let planned = match wanted {
        Some(wanted) => Some(fitting(&backend, &shapes, weights, wanted)?),
        None => None,
    };
    let mut bytes = alloc(scratch)?;
    let mut words = Vec::new();
    words
        .try_reserve_exact(word_count)
        .map_err(|_| String::from("no memory for the scratch words"))?;
    words.resize(word_count, 0);

    let mut next = pieces.iter_mut();
    let mut sink = backend.split_sink();
    let mut place = |_: &load::Tensor<'_>| {
        let p = next.next()?;
        p.bytes.get_mut(p.at..p.at + p.len)
    };
    let mut scratch = Scratch {
        bytes: &mut bytes,
        words: &mut words,
    };
    let verify = Verify {
        sidecar: source.sidecar,
        policy: source.policy,
    };
    let started = Instant::now();
    let loaded = match pool {
        Some(pool) => pipeline::load(
            file,
            &header,
            &mut place,
            &mut sink,
            &mut scratch,
            verify,
            pool,
        ),
        None => load::load(file, &header, &mut place, &mut sink, &mut scratch, verify),
    }
    .map_err(|e| e.to_string())?;
    let load_time = started.elapsed();
    let mut made = Some(sink.finish());
    drop((bytes, words));

    let gguf = loaded
        .gguf(&header, &limits)
        .map_err(|e| alloc::format!("gguf parse {e:?}"))?;
    let mut stop = Some(stop);
    build(&gguf, &mut |matrices| {
        let (Some(made), Some(stop)) = (made.take(), stop.take()) else {
            return Err("the matrices were taken twice".into());
        };
        // No `restore`: the rows the GPU has are in no other memory.
        backend.adopt(matrices, made, &loaded, None, stop)
    })?;
    if made.is_some() {
        return Err("the model gave the GPU no matrices".into());
    }
    if let Some(planned) = planned {
        backend.reserve(&shapes, planned.chunk)?;
    }
    let held = loaded.held.iter().map(|h| (h.start, h.first_row)).collect();
    let (sha256, verified) = (loaded.sha256.clone(), loaded.verified);
    drop((gguf, loaded, header));
    Ok(Parts {
        backend,
        header: kept,
        pieces,
        held,
        file_len,
        spec,
        limits,
        sha256,
        verified,
        plan: planned,
        load_time,
    })
}

/// The plan for the largest chunk, of `wanted` and its halves down to the
/// default, that the arena holds.
fn fitting<D>(
    backend: &GpuBackend<'static, Lent<D>>,
    shapes: &[plan::Shape],
    weights: u64,
    wanted: usize,
) -> Result<MemoryPlan, String>
where
    D: Device + Send,
    D::Buf: Send,
{
    let mut chunk = wanted.max(plan::DEFAULT_CHUNK);
    loop {
        let planned = backend
            .plan_memory(shapes, weights, chunk)
            .ok_or("this device cannot say what its arena holds")?;
        if planned.fits() {
            return Ok(planned);
        }
        if chunk == plan::DEFAULT_CHUNK {
            return Err(alloc::format!("the GPU arena is too small: {planned}"));
        }
        chunk = (chunk / 2).max(plan::DEFAULT_CHUNK);
    }
}

impl<D> Parts<D>
where
    D: Device + Send,
    D::Buf: Send,
{
    pub fn backend(&self) -> &GpuBackend<'static, Lent<D>> {
        &self.backend
    }

    /// Keep it all for the rest of the boot: the pieces are leaked here and
    /// nowhere earlier. What is parsed again has parsed in [`load_split`].
    #[allow(clippy::type_complexity)]
    pub fn commit(self) -> Result<(Gguf<'static>, GpuBackend<'static, Lent<D>>, String), String> {
        let header: &'static [u8] = Box::leak(self.header.into_boxed_slice());
        let data = self
            .pieces
            .into_iter()
            // `into_boxed_slice` could move the bytes; `leak` does not.
            .map(|p| &p.bytes.leak()[p.at..p.at + p.len])
            .collect();
        let gguf = parse_kept(
            header,
            data,
            self.held,
            (self.file_len, self.verified),
            &self.limits,
            &self.spec,
        )?;
        Ok((gguf, self.backend, self.sha256))
    }

    /// As [`Self::commit`], but the memory comes back when [`Kept`] is dropped.
    /// `pin` lengthens the life of a slice of it: the caller sees to it that
    /// the file, the model and the backend are gone before `Kept` is. It comes
    /// first, so that names bound to these in order are dropped in a safe one.
    #[allow(clippy::type_complexity)]
    pub fn keep(
        self,
        pin: &mut dyn FnMut(&[u8]) -> &'static [u8],
    ) -> Result<(Kept, Gguf<'static>, GpuBackend<'static, Lent<D>>, String), String> {
        let data = self
            .pieces
            .iter()
            .map(|p| pin(&p.bytes[p.at..p.at + p.len]))
            .collect();
        let gguf = parse_kept(
            pin(&self.header),
            data,
            self.held,
            (self.file_len, self.verified),
            &self.limits,
            &self.spec,
        )?;
        let kept = Kept {
            _header: self.header,
            _pieces: self.pieces,
        };
        Ok((kept, gguf, self.backend, self.sha256))
    }
}

/// The memory of a model from [`Parts::keep`]. Never read, resized or moved.
#[allow(missing_debug_implementations)]
pub struct Kept {
    _header: Vec<u8>,
    _pieces: Vec<Piece>,
}

fn parse_kept(
    header: &'static [u8],
    data: Vec<&'static [u8]>,
    places: Vec<(u64, usize)>,
    (file_len, verified): (u64, bool),
    limits: &Limits,
    spec: &Spec,
) -> Result<Gguf<'static>, String> {
    let header = load::parse_header(header, file_len, limits, spec).map_err(|e| e.to_string())?;
    let held = data
        .into_iter()
        .zip(places)
        .map(|(data, (start, first_row))| Held {
            start,
            first_row,
            data,
        })
        .collect();
    let loaded = Loaded {
        held,
        gpu: Vec::new(),
        lost: Vec::new(),
        sha256: String::new(),
        verified,
    };
    loaded
        .gguf(&header, limits)
        .map_err(|e| alloc::format!("gguf parse {e:?}"))
}
