//! TUI mode (`bmllm.mode=tui`): ramfb via fw_cfg from the DTB, embedded model,
//! `tui::CoreEngine` over the PSCI WorkerPool, and virtio-input keyboard +
//! absolute tablet (Agent C's `input-drivers` virtio-mmio v2 driver). The
//! UART is output-only and is not an input/touchscreen deliverable.
//!
//! With the `alioth` kernel feature the TUI renders directly to the
//! continuous-splash framebuffer (`SimpleFb`, Normal-NC). Input is the same
//! event-driven loop as QEMU through the `tui::input::InputBackend`
//! abstraction: the USB-serial diagnostic backend (`tap X Y`, `swipe ..`,
//! `key <text>`, `enter`, `cancel`, `reboot`) and the optional FT3658U
//! source when the platform hands off an initialized driver.

#[cfg(not(feature = "panel"))]
use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[cfg(not(feature = "panel"))]
use crate::board::mmu;
use crate::board::KernelPlatform;
use backend_aarch64::Aarch64;
use benchmark::thermal_guard::{SensorError, ThermalGuard, ThermalPolicy, ThermalState};
use compute::Backend;
#[cfg(not(feature = "panel"))]
use fb_drivers::Ramfb;
#[cfg(feature = "panel")]
use fb_drivers::{noop_cache_clean, SimpleFb};
use inference_core::sampler::SamplerConfig;
use inference_core::{Model, SessionOptions};
#[cfg(not(feature = "panel"))]
use input_drivers::fdt::find_virtio_mmio;
#[cfg(not(feature = "panel"))]
use input_drivers::virtio_input::{qemu_transform, DmaMemory, VirtioInput, MAX_QUEUE_SIZE};
use model_format::{Gguf, Limits, MetaValue};
use model_store::{
    estimate, split_fingerprint, CatalogEntry, EstimateError, InspectLimits,
    Integrity as StoreIntegrity, LoadedShards, MemoryBudget, ModelCatalog, ModelError,
    ModelIdentity, ModelInfo, ModelSource, RuntimeConfig,
};
use persist::SlotStore;
use platform_api::{Clock, CpuFrequency, PlatformInfo, ThermalSensor, WorkerPool};
#[cfg(not(feature = "panel"))]
use platform_api::{FramebufferInfo, InputEvent, PixelFormat};
use platform_qemu_virt::memory::QemuMemorySource;
use platform_qemu_virt::timer::GenericTimer;
use storage_api::{FileStore, StoreInfo};
use telemetry::memory::{admit_contiguous, ContiguousAdmission};
use telemetry::{MemoryBreakdown, MemorySource, Profiler};
use tokenizer::Tokenizer;
use tui::app::Screen;
use tui::app::{App, AppConfig};
use tui::bench::{BenchModel, RealBenchRunner};
use tui::context_memory::config::ContextPreset;
use tui::context_memory::panel::with_preset;
use tui::engine::{CoreEngine, Engine, StepSignal};
#[cfg(feature = "panel")]
use tui::input::source::{ByteSource, EarlyLine};
#[cfg(not(feature = "panel"))]
use tui::input::InputItem;
use tui::input::InputOrigin;
#[cfg(feature = "alioth")]
use tui::input::UiAction;
use tui::input::{InputBackend, InputRouter, SystemRequest};
#[cfg(feature = "panel")]
use tui::input::{SerialInput, SourceBackend, UnavailableTouch};
use tui::midstep::MidStep;
#[cfg(feature = "alioth")]
use tui::model_host::VerifyStep;
use tui::model_host::{
    FilesystemKind, IntegrityState, MemoryEstimateView, ModelDetails, ModelEntry as TuiModelEntry,
    ModelErrorKind, ModelHost, ModelHostError, ModelListing, ModelSlot, ModelSourceKind,
    SelectConfig, SelectedModel,
};
use tui::power::{EndStep, Ending, HeatTracker, IdleGate};
use tui::storage::StoreHost;

use crate::bench_mode::detect_quantization;
use crate::result_sink;

#[cfg(feature = "alioth")]
mod files_page;
#[cfg(feature = "alioth")]
mod shared_models;
#[cfg(feature = "alioth")]
mod staging;

#[cfg(not(feature = "alioth"))]
mod load_split_test;
#[cfg(not(feature = "panel"))]
const DEFAULT_FB_WIDTH: u32 = 1024;
#[cfg(not(feature = "panel"))]
const DEFAULT_FB_HEIGHT: u32 = 768;

/// The board's screen, in pixels.
#[cfg(feature = "alioth")]
const PANEL: (u32, u32) = (crate::board::FB_WIDTH, crate::board::FB_HEIGHT);
#[cfg(feature = "ipad-mini4")]
const PANEL: (u32, u32) = (1536, 2048);

/// What stays free at the edges: rounded corners, curved sides, a camera.
#[cfg(feature = "alioth")]
const INSETS: tui::inset::Insets = tui::inset::Insets {
    left: crate::board::screen::MARGIN_X,
    top: crate::board::screen::MARGIN_TOP,
    right: crate::board::screen::MARGIN_X,
    bottom: crate::board::screen::MARGIN_BOTTOM,
};
/// A flat screen with square corners.
#[cfg(feature = "ipad-mini4")]
const INSETS: tui::inset::Insets = tui::inset::Insets {
    left: 24,
    top: 24,
    right: 24,
    bottom: 24,
};

/// Puts a new engine into the context mode of `bmllm.ctxmem=`; on a refusal it
/// keeps the full cache and says why.
fn start_context(engine: &mut CoreEngine<GenericTimer>, preset: ContextPreset) {
    if preset == ContextPreset::FullKv {
        return;
    }
    let Some(panel) = engine.context_panel() else {
        return;
    };
    match engine.set_context(&with_preset(&panel.config, preset), true) {
        Ok(_) => println!("BMLLM: TUI bmllm.ctxmem={}", preset.name()),
        Err(e) => println!(
            "BMLLM: TUI bmllm.ctxmem={} refused: {}; full",
            preset.name(),
            e
        ),
    }
}

/// Parses `bmllm.fb=<W>x<H>` from the kernel command line. Falls back to
/// 1024x768 when absent/invalid; bounds keep the framebuffer buffer sane.
#[cfg(not(feature = "panel"))]
fn parse_fb_size(bootargs: Option<&str>) -> Option<(u32, u32)> {
    let args = bootargs?;
    for tok in args.split([' ', '\t', '\n', '\r']) {
        if let Some(v) = tok.strip_prefix("bmllm.fb=") {
            let (w, h) = v.split_once('x')?;
            let w: u32 = w.parse().ok()?;
            let h: u32 = h.parse().ok()?;
            if w >= 16 && h >= 16 && w <= 4096 && h <= 4096 {
                return Some((w, h));
            }
        }
    }
    None
}

/// Responsiveness instrumentation printed as a single structured serial line.
struct PerfStats {
    input_render_max_ns: u64,
    input_render_total_ns: u64,
    input_render_samples: u64,
    event_queue_max: usize,
    prefill_max_gap_ns: u64,
    decode_max_gap_ns: u64,
    stop_latency_ns: Option<u64>,
    render_calls: u64,
    present_calls: u64,
    render_ns_total: u64,
    gen_render_calls: u64,
    gen_render_ns: u64,
    gen_render_max_ns: u64,
    gen_tokens: u64,
}

impl PerfStats {
    fn new() -> Self {
        Self {
            input_render_max_ns: 0,
            input_render_total_ns: 0,
            input_render_samples: 0,
            event_queue_max: 0,
            prefill_max_gap_ns: 0,
            decode_max_gap_ns: 0,
            stop_latency_ns: None,
            render_calls: 0,
            present_calls: 0,
            render_ns_total: 0,
            gen_render_calls: 0,
            gen_render_ns: 0,
            gen_render_max_ns: 0,
            gen_tokens: 0,
        }
    }

    /// One input's delay until the redraw that shows it.
    fn record_input(&mut self, latency_ns: u64) {
        self.input_render_max_ns = self.input_render_max_ns.max(latency_ns);
        self.input_render_total_ns = self.input_render_total_ns.saturating_add(latency_ns);
        self.input_render_samples += 1;
    }

    fn print_line(&self, reason: &str, tokens: u64, ctx: usize) {
        let stop = match self.stop_latency_ns {
            Some(v) => format!("{}", v),
            None => String::from("null"),
        };
        let avg_call = self
            .render_ns_total
            .checked_div(self.render_calls)
            .unwrap_or(0);
        let per_token = self.gen_render_ns.checked_div(self.gen_tokens).unwrap_or(0);
        let input_avg = self
            .input_render_total_ns
            .checked_div(self.input_render_samples)
            .unwrap_or(0);
        println!(
            "BMLLM: TUI PERF {{\"reason\":\"{}\",\"tokens\":{},\"ctx_used\":{},\"input_to_render_ns_max\":{},\"input_to_render_ns_avg\":{},\"input_to_render_samples\":{},\"event_queue_depth_max\":{},\"prefill_max_ui_gap_ns\":{},\"decode_max_ui_gap_ns\":{},\"stop_request_latency_ns\":{},\"render_calls\":{},\"present_calls\":{},\"render_ns_total\":{},\"render_ns_per_call_avg\":{},\"gen_render_calls\":{},\"gen_render_ns\":{},\"gen_render_ns_max\":{},\"gen_render_ns_per_token\":{}}}",
            reason,
            tokens,
            ctx,
            self.input_render_max_ns,
            input_avg,
            self.input_render_samples,
            self.event_queue_max,
            self.prefill_max_gap_ns,
            self.decode_max_gap_ns,
            stop,
            self.render_calls,
            self.present_calls,
            self.render_ns_total,
            avg_call,
            self.gen_render_calls,
            self.gen_render_ns,
            self.gen_render_max_ns,
            per_token
        );
    }

    fn reset_generation(&mut self) {
        self.prefill_max_gap_ns = 0;
        self.decode_max_gap_ns = 0;
        self.stop_latency_ns = None;
        self.gen_render_calls = 0;
        self.gen_render_ns = 0;
        self.gen_render_max_ns = 0;
        self.gen_tokens = 0;
    }
}

#[cfg(not(feature = "panel"))]
#[repr(align(8))]
struct AlignedDma([u8; 48]);

/// Adapter so a platform-provided `&'static dyn ThermalSensor` can be placed
/// in `AppConfig::thermal`.
struct StaticThermal(&'static dyn ThermalSensor);

impl ThermalSensor for StaticThermal {
    fn read_millicelsius(&self) -> Option<i32> {
        self.0.read_millicelsius()
    }
}

/// One 4 KiB page-aligned, identity-mapped DMA block per virtio-input
/// device. Layout offsets: desc 0, avail 1024, used 2048, events 3072 (all
/// required alignments satisfied; block is leaked for `'static` driver DMA).
#[cfg(not(feature = "panel"))]
fn alloc_input_dma() -> Option<(DmaMemory<'static>, *mut u8, Layout)> {
    const BLOCK: usize = 4096;
    let layout = Layout::from_size_align(BLOCK, 4096).ok()?;
    // SAFETY: zero-sized? no: 4096-byte page-aligned heap allocation; checked
    // for null before any slice is created and leaked on success.
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return None;
    }
    let (desc_len, avail_len, used_len, events_len) = DmaMemory::required(MAX_QUEUE_SIZE);
    // SAFETY: ptr is page-aligned, valid for BLOCK zeroed bytes and never
    // freed after the driver takes ownership; the four ranges are disjoint
    // and within 4096 bytes (1024+132 <= 1156, 2048+516 <= 2564,
    // 3072+512 <= 3584).
    let dma = unsafe {
        DmaMemory {
            desc: core::slice::from_raw_parts_mut(ptr, desc_len),
            avail: core::slice::from_raw_parts_mut(ptr.add(1024), avail_len),
            used: core::slice::from_raw_parts_mut(ptr.add(2048), used_len),
            events: core::slice::from_raw_parts_mut(ptr.add(3072), events_len),
        }
    };
    Some((dma, ptr, layout))
}

const TUI_INFERENCE_RESERVE: u64 = 64 * 1024 * 1024;

/// Context and reply length of the model split with the GPU. Full Loyal's
/// session takes 433 MB at this length, of some 710 MB left after its load.
#[cfg(feature = "alioth-gpu-infer")]
const GPU_CONTEXT: usize = 2048;
#[cfg(feature = "alioth-gpu-infer")]
const GPU_REPLY: usize = 256;

/// LFM3's image encoder, beside the models directory so that it is not listed
/// as one.
const PICTURE_FILE: &str = "encoders/lfm3-omni-2b-mmproj-q4_0.gguf";

struct LoadedMediaFile {
    file: model_store::LoadedModel,
    repacked: inference_core::Q4x4Repacked,
}

impl tui::engine::MediaFile for LoadedMediaFile {
    fn bytes(&self) -> &[u8] {
        self.file.bytes()
    }
    fn repacked(&self) -> Option<&inference_core::Q4x4Repacked> {
        Some(&self.repacked)
    }
}

/// The longest context of an LFM3 model.
const LFM3_CONTEXT: usize = 2048;
/// The most new tokens of a reply, when LFM3 is the first model.
const LFM3_REPLY: usize = 256;

/// Mount the first virtio-blk disk (FAT32 or exFAT auto-detected) for one
/// operation on `dtb`; on alioth there is no writable disk storage, so this
/// always reports `no storage`.
fn with_disk<R>(
    dtb: &'static [u8],
    f: impl FnOnce(&mut dyn FileStore, bool) -> R,
) -> Result<(bool, R), String> {
    #[cfg(not(feature = "alioth"))]
    {
        crate::disk_mode::with_store_write(dtb, |store, _kind, read_only| {
            (read_only, f(store, read_only))
        })
        .map(|(_kind, result)| result)
        .map_err(|error| error.to_string())
    }
    #[cfg(feature = "alioth")]
    {
        let _ = (dtb, f);
        Err(String::from("no storage on alioth"))
    }
}

/// Cheap-info wrapper for persistence operations: `FileStore::info()` must
/// not scan the whole FAT for free space on every settings save (that blocks
/// the TUI event loop for hundreds of ms and caused queued input taps to be
/// lost). Capacity is reported as unknown; read-only is enforced accurately.
struct CheapInfoStore<'a> {
    inner: &'a mut dyn FileStore,
    read_only: bool,
}

impl FileStore for CheapInfoStore<'_> {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: self.read_only,
        }
    }
    fn list(
        &mut self,
        dir: &str,
    ) -> Result<alloc::vec::Vec<storage_api::DirEntry>, storage_api::StorageError> {
        self.inner.list(dir)
    }
    fn size(&mut self, path: &str) -> Result<u64, storage_api::StorageError> {
        self.inner.size(path)
    }
    fn read_at(
        &mut self,
        path: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, storage_api::StorageError> {
        self.inner.read_at(path, offset, buf)
    }
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), storage_api::StorageError> {
        self.inner.write_atomic(path, data)
    }
    fn remove(&mut self, path: &str) -> Result<(), storage_api::StorageError> {
        self.inner.remove(path)
    }
    fn create_dir_all(&mut self, dir: &str) -> Result<(), storage_api::StorageError> {
        self.inner.create_dir_all(dir)
    }
}

/// Mount the model disk for one operation: virtio-blk FAT32 under QEMU; on
/// alioth the read-only DSU image (`bmllm.models=dsu`). Persistence keeps
/// using `with_disk`, which has no storage on alioth (no bare-metal writes).
#[derive(Clone, Debug)]
enum ModelDiskError {
    /// No model disk present (or DSU image missing); embedded fallback is OK.
    NoDisk(String),
    /// A disk was present but could not be mounted/read; show this error.
    Mount(ModelHostError),
}

fn map_fs_kind(kind: fs_mount::FsKind) -> FilesystemKind {
    match kind {
        fs_mount::FsKind::Fat32 => FilesystemKind::Fat32,
        fs_mount::FsKind::ExFat => FilesystemKind::ExFat,
    }
}

#[cfg(not(feature = "alioth"))]
fn classify_mount_error(error: &fs_mount::MountError) -> ModelHostError {
    let kind = match error {
        fs_mount::MountError::UnknownFilesystem => ModelErrorKind::UnknownFilesystem,
        fs_mount::MountError::Device(_) => ModelErrorKind::Device,
        fs_mount::MountError::Fat32(storage_api::StorageError::Device(_))
        | fs_mount::MountError::ExFat(storage_api::StorageError::Device(_)) => {
            ModelErrorKind::Device
        }
        fs_mount::MountError::Fat32(storage_api::StorageError::Corrupt(_))
        | fs_mount::MountError::ExFat(storage_api::StorageError::Corrupt(_)) => {
            ModelErrorKind::Corrupt
        }
        fs_mount::MountError::Fat32(storage_api::StorageError::Unsupported)
        | fs_mount::MountError::ExFat(storage_api::StorageError::Unsupported) => {
            ModelErrorKind::Unsupported
        }
        fs_mount::MountError::Fat32(_) | fs_mount::MountError::ExFat(_) => ModelErrorKind::Corrupt,
    };
    ModelHostError::new(kind, error.to_string())
}

fn with_model_disk<R>(
    dtb: &'static [u8],
    f: impl FnOnce(&mut dyn FileStore, Option<FilesystemKind>) -> R,
) -> Result<R, ModelDiskError> {
    #[cfg(not(feature = "alioth"))]
    {
        match crate::disk_mode::with_store_kind_dtb(dtb, |store| {
            let kind = map_fs_kind(store.kind());
            f(store as &mut dyn FileStore, Some(kind))
        }) {
            Ok((_, result)) => Ok(result),
            Err(crate::disk_mode::OpenError::NoDevice(reason)) => {
                Err(ModelDiskError::NoDisk(reason))
            }
            Err(crate::disk_mode::OpenError::Mount(error)) => {
                Err(ModelDiskError::Mount(classify_mount_error(&error)))
            }
            Err(crate::disk_mode::OpenError::Other(reason)) => Err(ModelDiskError::Mount(
                ModelHostError::new(ModelErrorKind::Other, reason),
            )),
        }
    }
    #[cfg(feature = "alioth")]
    {
        let _ = dtb;
        platform_alioth::ufs_dsu::with_store(|store| {
            let kind = map_fs_kind(store.first.kind());
            f(store as &mut dyn FileStore, Some(kind))
        })
        .map_err(|reason| {
            if reason.starts_with("unknown filesystem") {
                ModelDiskError::Mount(ModelHostError::new(
                    ModelErrorKind::UnknownFilesystem,
                    reason,
                ))
            } else if reason.contains("mount failed") {
                ModelDiskError::Mount(ModelHostError::new(ModelErrorKind::Corrupt, reason))
            } else if reason.contains("storage device error") {
                ModelDiskError::Mount(ModelHostError::new(ModelErrorKind::Device, reason))
            } else {
                ModelDiskError::NoDisk(String::from(reason))
            }
        })
    }
}

/// Mount-per-operation persistence host for the TUI. The disk is only mounted
/// while an operation runs; the host logs unavailability once.
struct KernelStoreHost {
    dtb: &'static [u8],
    reported_unavailable: bool,
    reported_read_only: bool,
}

impl KernelStoreHost {
    fn note_read_only(&mut self, read_only: bool) {
        if read_only && !self.reported_read_only {
            self.reported_read_only = true;
            println!("BMLLM: TUI STORAGE read_only=true (nothing is saved)");
        }
    }
    fn note_unavailable(&mut self, reason: String) {
        if !self.reported_unavailable {
            self.reported_unavailable = true;
            println!("BMLLM: TUI storage unavailable: {}", reason);
        }
    }
}

impl StoreHost for KernelStoreHost {
    fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        match with_disk(self.dtb, |store, _read_only| f(&mut SlotStore::new(store))) {
            Ok((read_only, ())) => {
                self.note_read_only(read_only);
                true
            }
            Err(reason) => {
                self.note_unavailable(reason);
                false
            }
        }
    }

    fn with_store_persist(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        match with_disk(self.dtb, |store, read_only| {
            let mut slots = SlotStore::new(store);
            let mut cheap = CheapInfoStore {
                inner: &mut slots,
                read_only,
            };
            f(&mut cheap)
        }) {
            Ok((read_only, ())) => {
                self.note_read_only(read_only);
                true
            }
            Err(reason) => {
                self.note_unavailable(reason);
                false
            }
        }
    }
}

/// The disk as it is, for records that are kept twice already.
#[cfg(feature = "apps")]
struct RawStoreHost {
    dtb: &'static [u8],
}

#[cfg(feature = "apps")]
impl StoreHost for RawStoreHost {
    fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        with_disk(self.dtb, |inner, read_only| {
            f(&mut CheapInfoStore { inner, read_only });
        })
        .is_ok()
    }
}

/// Model catalogue host over the embedded fallback plus `models/*.gguf` on
/// the virtio-blk FAT32 disk. Runtime selects build a fresh engine/benchmark
/// runner; the old engine is replaced by the App only after this succeeds.
struct KernelModelHost {
    /// `bmllm.ctxmem=`: the context mode every engine starts in.
    context_preset: ContextPreset,
    dtb: &'static [u8],
    embedded: Option<&'static dyn platform_api::ModelStore>,
    backend: &'static dyn Backend,
    pool: &'static dyn WorkerPool,
    clock: GenericTimer,
    bench_clock: &'static dyn Clock,
    info: PlatformInfo,
    thermal: Option<&'static dyn ThermalSensor>,
    frequency: Option<&'static dyn CpuFrequency>,
    memory: QemuMemorySource,
    thermal_policy: ThermalPolicy,
    reported_no_disk: bool,
    /// Phase 20 B2 / G4b: repack Q4_0 and Q8_0 weights of disk models at select.
    repack: Option<crate::model_store::Repack>,
    /// Refusals from the contiguous-allocation admission gate in `select`.
    admission_refusals: u32,
    profiler: Profiler,
    /// Result of the last list/inspect pass per catalogue entry. Header
    /// inspection on QEMU/FAT is slow (many small metadata reads through the
    /// per-call directory/chain lookup), so the detail view reuses the
    /// header-only info already gathered by `list()` instead of re-reading
    /// the model header and blocking the event loop for seconds.
    inspect_cache: Vec<InspectedEntry>,
    #[cfg(feature = "alioth-gpu-infer")]
    bootargs: Option<String>,
    /// What loading the GPU model took: a later selection reuses it.
    #[cfg(feature = "alioth-gpu-infer")]
    gpu_load_ns: Option<u64>,
    /// A selected model's bytes on their way in, a piece a turn.
    #[cfg(feature = "alioth")]
    stage: Option<staging::Stage>,
    /// The models in the shared files; `None` when this boot has none.
    #[cfg(feature = "alioth")]
    shared: Option<shared_models::Shelf>,
}

/// A loaded model and what the engine and benchmark need beside it.
struct ModelParts {
    model: &'static Model<'static>,
    tokenizer: Tokenizer,
    bench_tokenizer: Tokenizer,
    chat_template: Option<String>,
    model_arch: String,
    quant_label: String,
    model_load_ns: u64,
}

struct InspectedEntry {
    entry: CatalogEntry,
    fs: Option<FilesystemKind>,
    /// [`content_token`] of the files when inspected (`None` for embedded).
    token: Option<[u8; 32]>,
    result: Result<ModelInfo, ModelError>,
}

/// Bytes of each shard hashed into [`content_token`] (one read window).
const CONTENT_TOKEN_PREFIX: usize = 64 * 1024;

/// Cheap change token for the inspect cache (Phase 20 A4): SHA-256 over the
/// `.sha256` sidecar (when present) and the first 64 KiB of every shard. A
/// same-size replacement changes the sidecar (required by default) or the
/// GGUF header prefix, so it cannot reuse cached `ModelInfo`. `None` when
/// the token cannot be computed; the caller then re-inspects.
fn content_token(store: &mut dyn FileStore, entry: &CatalogEntry) -> Option<[u8; 32]> {
    let mut hasher = benchmark::sha256::Sha256::new();
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(CONTENT_TOKEN_PREFIX).ok()?;
    buf.resize(CONTENT_TOKEN_PREFIX, 0);
    for path in &entry.shards {
        let mut side = String::from(path.as_str());
        side.push_str(".sha256");
        if storage_api::validate_path(&side).is_ok() {
            if let Ok(size) = store.size(&side) {
                let n = (size as usize).min(buf.len());
                let read = store.read_at(&side, 0, &mut buf[..n]).ok()?;
                hasher.update(b"sidecar");
                hasher.update(&buf[..read]);
            }
        }
        let size = store.size(path).ok()?;
        let n = (size as usize).min(buf.len());
        let read = store.read_at(path, 0, &mut buf[..n]).ok()?;
        hasher.update(b"shard");
        hasher.update(&size.to_le_bytes());
        hasher.update(&buf[..read]);
    }
    Some(hasher.finalize())
}

fn model_error_kind(error: &ModelError) -> ModelErrorKind {
    match error {
        ModelError::Storage(storage_api::StorageError::Device(_)) => ModelErrorKind::Device,
        ModelError::Storage(storage_api::StorageError::Unsupported) => ModelErrorKind::Unsupported,
        ModelError::Storage(storage_api::StorageError::Corrupt(_))
        | ModelError::Storage(storage_api::StorageError::BadPath) => ModelErrorKind::Corrupt,
        ModelError::Storage(storage_api::StorageError::ReadOnly) => ModelErrorKind::Unsupported,
        ModelError::BadMagic
        | ModelError::UnsupportedVersion(_)
        | ModelError::Truncated
        | ModelError::Limit(_)
        | ModelError::InvalidUtf8
        | ModelError::BadValueType(_)
        | ModelError::BadTensor(_)
        | ModelError::Split(_) => ModelErrorKind::Corrupt,
        ModelError::OutOfBudget { .. }
        | ModelError::OutOfBudgetEstimate { .. }
        | ModelError::AllocFailed { .. } => ModelErrorKind::OutOfBudget,
        ModelError::ChecksumMismatch { .. } | ModelError::BadSidecar => {
            ModelErrorKind::ChecksumMismatch
        }
        ModelError::NoFileStore => ModelErrorKind::NoDisk,
        ModelError::Unverified => ModelErrorKind::ChecksumMismatch,
        _ => ModelErrorKind::Other,
    }
}

fn map_model_error(error: ModelError) -> ModelHostError {
    let kind = model_error_kind(&error);
    ModelHostError::new(kind, error.to_string())
}

fn identity_state(identity: &ModelIdentity, integrity: &StoreIntegrity) -> IntegrityState {
    match integrity {
        StoreIntegrity::Verified { .. } => IntegrityState::Verified {
            sha256: identity.as_str().to_string(),
        },
        StoreIntegrity::Unverified { .. } => IntegrityState::Unverified {
            sha256: identity.as_str().to_string(),
        },
        StoreIntegrity::Mismatch { expected, actual } => IntegrityState::Mismatch {
            expected: expected.clone(),
            actual: actual.clone(),
        },
    }
}

/// Aggregate split fingerprint from each shard's size and actual digest.
fn split_identity(
    store: &mut dyn FileStore,
    entry: &CatalogEntry,
    integrities: &[StoreIntegrity],
) -> Result<ModelIdentity, ModelHostError> {
    let mut triples: Vec<(u32, u64, &str)> = Vec::new();
    triples.try_reserve_exact(entry.shards.len()).map_err(|_| {
        ModelHostError::new(
            ModelErrorKind::OutOfBudget,
            "out of memory reserving fingerprint table",
        )
    })?;
    for (i, (path, integrity)) in entry.shards.iter().zip(integrities).enumerate() {
        let index = u32::try_from(i + 1)
            .map_err(|_| ModelHostError::new(ModelErrorKind::Corrupt, "too many split shards"))?;
        let size = store
            .size(path)
            .map_err(|error| map_model_error(ModelError::from(error)))?;
        triples.push((index, size, integrity.sha256()));
    }
    let fingerprint = split_fingerprint(&triples).map_err(map_model_error)?;
    Ok(ModelIdentity::Split {
        fingerprint,
        shards: entry.shards.len(),
    })
}

fn source_kind(source: &ModelSource) -> ModelSourceKind {
    match source {
        ModelSource::Embedded { .. } => ModelSourceKind::Embedded,
        ModelSource::File { .. } => ModelSourceKind::Disk,
    }
}

fn model_id_for(entry: &CatalogEntry) -> String {
    match &entry.source {
        ModelSource::Embedded { .. } => entry.name.clone(),
        ModelSource::File { path } => path.clone(),
    }
}

fn model_path_for(entry: &CatalogEntry) -> Option<String> {
    match &entry.source {
        ModelSource::Embedded { .. } => None,
        ModelSource::File { path } => Some(path.clone()),
    }
}

fn row_from_inspect(
    entry: &CatalogEntry,
    result: Result<ModelInfo, ModelError>,
    fs: Option<FilesystemKind>,
) -> TuiModelEntry {
    let (arch, quant, supported, note) = match result {
        Ok(info) => (
            info.arch,
            info.quant,
            info.supported,
            info.unsupported_reason.map(String::from),
        ),
        Err(error) => (None, String::from("?"), false, Some(error.to_string())),
    };
    TuiModelEntry {
        id: entry.id,
        model_id: model_id_for(entry),
        name: entry.name.clone(),
        path: model_path_for(entry),
        arch,
        quant,
        size: entry.size,
        fs,
        shard_count: entry.shard_count.max(1),
        source: source_kind(&entry.source),
        integrity: IntegrityState::Unchecked,
        supported,
        note,
    }
}

fn estimate_error_text(error: EstimateError) -> String {
    match error {
        EstimateError::Missing(key) => format!("missing metadata: {}", key),
        EstimateError::InvalidConfig(key) => format!("invalid geometry: {}", key),
        EstimateError::Overflow => String::from("size overflow"),
    }
}

fn detail_from_inspect(
    entry: &CatalogEntry,
    info: &ModelInfo,
    fs: Option<FilesystemKind>,
    estimate: Option<MemoryEstimateView>,
    estimate_error: Option<String>,
) -> ModelDetails {
    ModelDetails {
        id: entry.id,
        model_id: model_id_for(entry),
        name: entry.name.clone(),
        path: model_path_for(entry),
        source: source_kind(&entry.source),
        fs,
        shard_count: entry.shard_count.max(1),
        size: entry.size,
        gguf_version: info.gguf_version,
        arch: info.arch.clone(),
        quant: info.quant.clone(),
        file_type: info.file_type,
        params: info.params,
        context_len: info.context_len,
        embedding: info.embedding,
        layers: info.layers,
        vocab: info.vocab,
        tokenizer: info.tokenizer.clone(),
        tensor_count: info.tensor_count,
        kv_count: info.kv_count,
        data_offset: info.data_offset,
        supported: info.supported,
        unsupported_reason: info.unsupported_reason.map(String::from),
        integrity: Some(IntegrityState::Unchecked),
        estimate,
        estimate_error,
    }
}

/// Bytes backing a loaded model: embedded static data or owned shard buffers.
enum ModelBytes {
    Embedded(&'static [u8]),
    Owned(LoadedShards),
    /// Shared files used where they lie; unchangeable while these live.
    #[cfg(feature = "alioth")]
    Pinned(Vec<file_share::ram::Pin>),
}

/// Self-referential owner for a loaded model: keeps the backing bytes and the
/// borrowed `Model<'static>` views together on the heap and drops the model
/// (norms/layer descriptors) before the bytes. The engine and benchmark
/// runner reference the model while this owner stays alive in the App.
struct PinnedModel {
    // Declaration order matters: `model` drops before `bytes`.
    model: Option<Model<'static>>,
    bytes: ModelBytes,
}

impl PinnedModel {
    fn new(bytes: ModelBytes) -> Box<Self> {
        Box::new(Self { model: None, bytes })
    }

    /// 'static slices into the owned buffers. Sound because the buffers are
    /// never resized/reallocated and the boxed owner outlives every reference
    /// handed out (dropped after engine/bench in `App`). The slice table is
    /// allocated fallibly; the single `Box<PinnedModel>` itself remains an
    /// accepted OOM residual (no stable fallible Box constructor on this
    /// toolchain, documented in the unsafe inventory/review).
    fn byte_slices(&self) -> Result<Vec<&'static [u8]>, ModelHostError> {
        let count = match &self.bytes {
            ModelBytes::Embedded(_) => 1,
            ModelBytes::Owned(shards) => shards.shards().len(),
            #[cfg(feature = "alioth")]
            ModelBytes::Pinned(pins) => pins.len(),
        };
        let mut out: Vec<&'static [u8]> = Vec::new();
        out.try_reserve(count).map_err(|_| {
            ModelHostError::new(
                ModelErrorKind::OutOfBudget,
                "out of memory reserving shard slice table",
            )
        })?;
        let keep = |bytes: &[u8]| -> &'static [u8] {
            // SAFETY: `bytes` points into a Vec<u8> this pinned owner holds,
            // directly or through a `Pin`; neither is resized, written by
            // another or freed until the owner is dropped after all model
            // references.
            unsafe { core::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) }
        };
        match &self.bytes {
            ModelBytes::Embedded(bytes) => out.push(*bytes),
            ModelBytes::Owned(shards) => {
                out.extend(shards.shards().iter().map(|shard| keep(shard.bytes())))
            }
            #[cfg(feature = "alioth")]
            ModelBytes::Pinned(pins) => out.extend(pins.iter().map(|pin| keep(pin))),
        }
        Ok(out)
    }

    fn set_model(&mut self, model: Model<'static>) {
        self.model = Some(model);
    }

    fn model_ref(&self) -> Option<&'static Model<'static>> {
        let model = self.model.as_ref()?;
        // SAFETY: the Model lives inside this heap-pinned box. Its lifetime is
        // tied to the owner that SelectedModel/App keep alive alongside (and
        // dropped after) the engine and benchmark runner.
        Some(unsafe { &*(model as *const Model<'static>) })
    }
}

/// Allocation sizes (file bytes plus model-store alignment slack) for each
/// contiguous shard buffer the model loader will allocate for `entry`.
fn shard_allocation_sizes(
    store: &mut dyn FileStore,
    entry: &CatalogEntry,
) -> Result<Vec<u64>, ModelError> {
    if entry.shards.is_empty() {
        return Err(ModelError::Split("no_shards"));
    }
    let slack = model_store::ALIGN as u64 - 1;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(entry.shards.len())
        .map_err(|_| ModelError::AllocFailed {
            needed: (entry.shards.len() as u64).saturating_mul(core::mem::size_of::<u64>() as u64),
        })?;
    for path in &entry.shards {
        let size = store.size(path)?;
        let needed = size
            .checked_add(slack)
            .ok_or(ModelError::AllocFailed { needed: u64::MAX })?;
        sizes.push(needed);
    }
    Ok(sizes)
}

/// The longest context a model on the CPU is given.
fn longest_context(arch: &str) -> usize {
    match arch {
        "lfm3" => LFM3_CONTEXT,
        _ => 512,
    }
}

impl KernelModelHost {
    fn build_catalog(&self) -> ModelCatalog {
        let mut catalog = ModelCatalog::new();
        if let Some(embedded) = self.embedded {
            catalog.add_embedded(embedded);
        }
        catalog
    }

    fn memory_budget(&self) -> MemoryBudget {
        let mut breakdown = MemoryBreakdown::default();
        MemorySource::fill_memory(&self.memory, &mut breakdown);
        MemoryBudget::new(
            breakdown.heap_free_bytes.unwrap_or(0),
            TUI_INFERENCE_RESERVE,
        )
    }

    fn estimate_view(&self, info: &ModelInfo) -> Result<MemoryEstimateView, String> {
        let context_len = match info.context_len {
            Some(max) => max.min(2048) as usize,
            None => 2048,
        }
        .max(1);
        self.estimate_at(info, context_len)
    }

    fn estimate_at(
        &self,
        info: &ModelInfo,
        context_len: usize,
    ) -> Result<MemoryEstimateView, String> {
        let runtime = RuntimeConfig::new(context_len, TUI_INFERENCE_RESERVE)
            .with_kv(crate::estimate_kv(info));
        let available = self.memory_budget().available;
        let batch = crate::prefill_batch(
            info.file_size,
            info.layers.unwrap_or(0) as usize,
            self.pool.workers(),
        );
        // The session falls back to 16 when the larger chunk does not fit.
        let est = estimate(info, &runtime.with_prefill_batch(batch))
            .ok()
            .filter(|est| est.total <= available)
            .map_or_else(|| estimate(info, &runtime), Ok)
            .map_err(estimate_error_text)?;
        Ok(MemoryEstimateView {
            weights: est.weights,
            kv_cache: est.kv_cache,
            runtime_buffers: est.runtime_buffers,
            tokenizer: est.tokenizer,
            temporary: est.temporary,
            platform_reserve: est.platform_reserve,
            total: est.total,
            storage: est.storage,
            context_len,
            available,
            fits: est.total <= available,
        })
    }

    /// Reuses a previous header-only inspection when the catalogue entry
    /// (path, size, shard set, filesystem) is unchanged. A model replaced on
    /// disk with a different size/shard set is re-inspected.
    fn cached_inspection(
        &self,
        entry: &CatalogEntry,
        fs: Option<FilesystemKind>,
        token: Option<[u8; 32]>,
    ) -> Option<Result<ModelInfo, ModelError>> {
        // Disk entries without a token are always re-inspected.
        if fs.is_some() && token.is_none() {
            return None;
        }
        self.inspect_cache
            .iter()
            .find(|cached| {
                cached.fs == fs
                    && cached.token == token
                    && cached.entry.size == entry.size
                    && cached.entry.shard_count == entry.shard_count
                    && cached.entry.shards == entry.shards
                    && model_id_for(&cached.entry) == model_id_for(entry)
            })
            .map(|cached| cached.result.clone())
    }

    fn build_selected(
        &mut self,
        entry: &CatalogEntry,
        bytes: ModelBytes,
        integrity: IntegrityState,
        sha256: String,
        start_ns: u64,
        config: &SelectConfig,
    ) -> Result<SelectedModel, ModelHostError> {
        let mut bytes = bytes;
        // Phase 20 B2 / G4b: interleave Q4_0 and Q8_0 weights of disk models
        // in place (`sha256` above was taken from the file bytes before this).
        let proofs = match &mut bytes {
            ModelBytes::Embedded(_) => crate::model_store::embedded_proofs(),
            // Others can read these files: they are not rewritten.
            #[cfg(feature = "alioth")]
            ModelBytes::Pinned(_) => None,
            ModelBytes::Owned(shards) => {
                let mut views: Vec<&mut [u8]> = Vec::new();
                views
                    .try_reserve_exact(shards.shards().len())
                    .map_err(|_| {
                        ModelHostError::new(
                            ModelErrorKind::OutOfBudget,
                            "out of memory reserving repack shard table",
                        )
                    })?;
                for shard in shards.shards_mut() {
                    views.push(shard.bytes_mut());
                }
                crate::model_store::repack_buffers(self.repack, true, &self.clock, &mut views)
                    .map_err(|e| ModelHostError::new(ModelErrorKind::Corrupt, e))?
                    .map(alloc::sync::Arc::new)
            }
        };
        let mut owner = PinnedModel::new(bytes);
        let shard_slices = owner.byte_slices()?;
        let gguf = Gguf::parse_shards(&shard_slices, &Limits::default()).map_err(|e| {
            ModelHostError::new(ModelErrorKind::Corrupt, format!("gguf parse {:?}", e))
        })?;
        let chat_template: Option<String> = match gguf.get("tokenizer.chat_template") {
            Some(MetaValue::Str(s)) => Some(String::from(s)),
            _ => None,
        };
        let model_arch = match gguf.get("general.architecture") {
            Some(MetaValue::Str(s)) => String::from(s),
            _ => String::from("llama"),
        };
        let quant_label = detect_quantization(&gguf);
        let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| {
            ModelHostError::new(ModelErrorKind::Corrupt, format!("tokenizer {:?}", e))
        })?;
        let bench_tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| {
            ModelHostError::new(ModelErrorKind::Corrupt, format!("bench tokenizer {:?}", e))
        })?;
        let mut model = Model::load(&gguf).map_err(|e| {
            ModelHostError::new(ModelErrorKind::Corrupt, format!("model load {:?}", e))
        })?;
        if let Some(proofs) = &proofs {
            if let Some(p) = &proofs.q4_0x4 {
                model.adopt_q4_0x4(p).map_err(|e| {
                    ModelHostError::new(ModelErrorKind::Corrupt, format!("repack adopt {:?}", e))
                })?;
            }
            if let Some(p) = &proofs.q8_0x4 {
                model.adopt_q8_0x4(p).map_err(|e| {
                    ModelHostError::new(ModelErrorKind::Corrupt, format!("repack adopt {:?}", e))
                })?;
            }
            if let Some(p) = &proofs.kx4 {
                model.adopt_kx4(p).map_err(|e| {
                    ModelHostError::new(ModelErrorKind::Corrupt, format!("repack adopt {:?}", e))
                })?;
            }
        }
        let model_load_ns = self.clock.now_ns().saturating_sub(start_ns);
        // Drop metadata/temporary buffers before creating the session so the
        // heap's small free extents coalesce instead of fragmenting.
        drop(gguf);
        drop(shard_slices);
        owner.set_model(model);
        let Some(model) = owner.model_ref() else {
            return Err(ModelHostError::new(
                ModelErrorKind::Other,
                "model owner missing",
            ));
        };
        let longest = longest_context(&model_arch);
        let parts = ModelParts {
            model,
            tokenizer,
            bench_tokenizer,
            chat_template,
            model_arch,
            quant_label: quant_label.clone(),
            model_load_ns,
        };
        let (engine, bench) = self.engine_and_bench(
            entry,
            parts,
            self.backend,
            sha256.clone(),
            config,
            longest,
            false,
        )?;
        // SAFETY: `CoreEngine` and `RealBenchRunner` hold references into the
        // `Model` stored in the heap-pinned `Box<PinnedModel>` (`owner`). Its
        // bytes are never resized/reallocated while the slot lives, and
        // `ModelSlot` keeps the owner alongside engine/bench and drops
        // engine, then bench, then owner.
        let slot = unsafe { ModelSlot::with_owner(Box::new(engine), Some(Box::new(bench)), owner) };
        Ok(SelectedModel::new(
            model_id_for(entry),
            entry.name.clone(),
            crate::quant_facts(&quant_label, model.config.head_dim),
            sha256,
            source_kind(&entry.source),
            Some(integrity),
            slot,
        ))
    }

    /// The engine and benchmark runner over a loaded model, if the session's
    /// memory is admitted.
    #[allow(clippy::too_many_arguments)]
    fn engine_and_bench(
        &mut self,
        entry: &CatalogEntry,
        parts: ModelParts,
        backend: &'static dyn Backend,
        sha256: String,
        config: &SelectConfig,
        longest_context: usize,
        accelerated: bool,
    ) -> Result<(CoreEngine<GenericTimer>, RealBenchRunner), ModelHostError> {
        let ModelParts {
            model,
            tokenizer,
            bench_tokenizer,
            chat_template,
            model_arch,
            quant_label,
            model_load_ns,
        } = parts;
        // `Model::load` dispatches on the architecture (llama or qwen35) and
        // exposes the shared geometry view in `model.config`.
        let max_seq_len = model.config.max_seq_len.max(1);
        let context_len = config
            .context_len
            .clamp(32, longest_context)
            .min(max_seq_len)
            .max(1);
        let max_new_tokens = config.max_new_tokens.clamp(1, context_len);
        let session_opts = SessionOptions {
            kv_type: crate::kv_type(model.config.head_dim),
            context_len,
            max_bytes: 512 * 1024 * 1024,
        };
        // KV/session admission gate (Phase 20 D1, contract 8): plan every
        // contiguous session buffer without allocating and admit each one
        // against the heap's largest free block and the memory budget before
        // the engine allocates any session state.
        let planned = if accelerated {
            #[cfg(feature = "alioth-gpu-infer")]
            let planned = crate::gpu_mode::session_plan(model, &session_opts);
            #[cfg(not(feature = "alioth-gpu-infer"))]
            let planned =
                inference_core::Session::plan(model, &session_opts).map(|plan| (16, plan));
            planned
        } else {
            crate::session_plan(
                model,
                &session_opts,
                entry.size,
                self.pool.workers(),
                crate::board::heap::stats()
                    .largest_free_block
                    .min(self.memory_budget().usable()),
            )
        };
        let (batch, plan) = match planned {
            Ok(planned) => planned,
            Err(error) => {
                let kind = match error {
                    inference_core::InferenceError::OutOfMemoryBudget { .. } => {
                        ModelErrorKind::OutOfBudget
                    }
                    _ => ModelErrorKind::Corrupt,
                };
                return Err(ModelHostError::new(
                    kind,
                    format!("session plan: {:?}", error),
                ));
            }
        };
        let mut plan_sizes: Vec<u64> = Vec::new();
        plan_sizes
            .try_reserve_exact(plan.buffers().len())
            .map_err(|_| {
                ModelHostError::new(
                    ModelErrorKind::OutOfBudget,
                    "out of memory reserving session plan sizes",
                )
            })?;
        for buffer in plan.buffers() {
            plan_sizes.push(buffer.bytes);
        }
        let heap = crate::board::heap::stats();
        let budget_usable = self.memory_budget().usable();
        if let ContiguousAdmission::Refused {
            index,
            bytes,
            largest_free_block,
            budget_headroom,
        } = admit_contiguous(
            &plan_sizes,
            Some(budget_usable),
            Some(heap.largest_free_block),
        ) {
            self.admission_refusals = self.admission_refusals.saturating_add(1);
            let largest = largest_free_block.unwrap_or(0);
            let headroom = budget_headroom.unwrap_or(0);
            let name = plan
                .buffers()
                .get(index)
                .map(|b| b.name)
                .unwrap_or("session-buffer");
            let message = format!(
                "session buffer {} needs {} bytes but largest free block is {} bytes (budget headroom {} bytes, budget usable {} bytes; total free {} bytes is not proof of contiguous space)",
                name,
                bytes,
                largest,
                headroom,
                budget_usable,
                heap.free_bytes,
            );
            println!(
                "BMLLM: TUI MODEL admission refused buffer={} size={} largest_free_block={} budget_headroom={} refusals={}",
                name,
                bytes,
                largest,
                headroom,
                self.admission_refusals
            );
            return Err(ModelHostError::new(ModelErrorKind::OutOfBudget, message));
        }
        let backends: [&'static dyn Backend; 1] = [backend];
        println!("BMLLM: TUI MODEL prefill_batch={}", batch);
        let mut engine = CoreEngine::new_with_prefill_batch(
            model,
            tokenizer,
            &backends,
            0,
            self.pool,
            session_opts,
            config.sampler,
            chat_template.as_deref(),
            max_new_tokens,
            self.clock,
            batch,
        )
        .map_err(|e| {
            ModelHostError::new(
                ModelErrorKind::Other,
                format!("engine load: {}", e.message()),
            )
        })?
        .with_largest_free_block_fn(|| crate::board::heap::stats().largest_free_block)
        // Contiguous space, as the other admissions count it.
        .with_free_ram_fn(|| crate::board::heap::stats().largest_free_block);
        if accelerated {
            engine = engine.without_context_switching();
        } else {
            start_context(&mut engine, self.context_preset);
        }
        let mut bench = RealBenchRunner::new(self.info, self.bench_clock, self.pool)
            .with_memory_budget(512 * 1024 * 1024)
            .with_free_blocks_fn(free_blocks_beside_chat)
            .with_thermal_policy(self.thermal_policy)
            .with_kv_type(session_opts.kv_type);
        if let Some(sensor) = self.thermal {
            bench = bench.with_thermal(sensor);
        }
        if let Some(freq) = self.frequency {
            bench = bench.with_frequency(freq);
        }
        bench.add_backend(backend);
        bench.add_model(BenchModel {
            name: entry.name.clone(),
            model,
            tokenizer: bench_tokenizer,
            model_sha256: sha256,
            model_arch,
            quantization: quant_label,
            model_load_ns: Some(model_load_ns),
        });
        Ok((engine, bench))
    }

    /// The model of `bmllm.model=`, split between the CPU and the GPU: loaded
    /// at its first selection and kept, so later ones are quick. `None`: this
    /// is not that model, or the boot has no GPU.
    #[cfg(feature = "alioth-gpu-infer")]
    fn select_gpu(
        &mut self,
        id: usize,
        config: &SelectConfig,
        start_ns: u64,
    ) -> Option<Result<SelectedModel, ModelHostError>> {
        let entry = self
            .inspect_cache
            .iter()
            .map(|c| &c.entry)
            .find(|e| e.id == id)?
            .clone();
        if !self.is_gpu_model(&entry) {
            return None;
        }
        let other = |e: String| ModelHostError::new(ModelErrorKind::Other, e);
        // Chosen again after a heat stop: the same load goes on.
        if let Err(e) = crate::gpu_mode::recover() {
            return Some(Err(other(e)));
        }
        let gpu = match crate::gpu_mode::loaded() {
            Some(gpu) => gpu,
            None => match crate::gpu_mode::load(self.bootargs.as_deref(), self.info.cpu_features) {
                Ok(gpu) => {
                    self.gpu_load_ns = Some(self.clock.now_ns().saturating_sub(start_ns));
                    gpu
                }
                Err(e) => {
                    println!("BMLLM: TUI MODEL gpu load failed: {}", e);
                    return Some(Err(other(format!("GPU load: {e}"))));
                }
            },
        };
        let text = |key: &str| match gpu.gguf.get(key) {
            Some(MetaValue::Str(s)) => Some(String::from(s)),
            _ => None,
        };
        let tokenizer = || {
            Tokenizer::from_gguf(&gpu.gguf).map_err(|e| {
                ModelHostError::new(ModelErrorKind::Corrupt, format!("tokenizer {:?}", e))
            })
        };
        let (Ok(first), Ok(second)) = (tokenizer(), tokenizer()) else {
            return Some(Err(other(String::from("tokenizer"))));
        };
        let quant_label = detect_quantization(&gpu.gguf);
        let parts = ModelParts {
            model: &gpu.model,
            tokenizer: first,
            bench_tokenizer: second,
            chat_template: text("tokenizer.chat_template"),
            model_arch: text("general.architecture").unwrap_or_else(|| String::from("llama")),
            quant_label: quant_label.clone(),
            model_load_ns: self
                .gpu_load_ns
                .unwrap_or_else(|| self.clock.now_ns().saturating_sub(start_ns)),
        };
        let made = self.engine_and_bench(
            &entry,
            parts,
            &gpu.backend,
            gpu.sha256.clone(),
            config,
            GPU_CONTEXT,
            true,
        );
        // SAFETY: both hold references into the GPU's model alone, which is in
        // the heap and freed only while no `InUse` exists; the slot drops this
        // one after them.
        let slot = |engine, bench| unsafe {
            ModelSlot::with_owner(
                Box::new(engine),
                Some(Box::new(bench)),
                Box::new(crate::gpu_mode::InUse::new()),
            )
        };
        Some(made.map(|(engine, bench)| {
            println!("BMLLM: TUI MODEL gpu id={}", model_id_for(&entry));
            SelectedModel::new(
                model_id_for(&entry),
                entry.name.clone(),
                crate::quant_facts(&quant_label, gpu.model.config.head_dim),
                gpu.sha256.clone(),
                source_kind(&entry.source),
                // The load refuses a file whose sidecar does not match.
                Some(IntegrityState::Verified {
                    sha256: gpu.sha256.clone(),
                }),
                slot(engine, bench),
            )
        }))
    }

    /// Whether `entry` is the model of `bmllm.model=`.
    #[cfg(feature = "alioth-gpu-infer")]
    fn is_boot_model(&self, entry: &CatalogEntry) -> bool {
        let path = self.bootargs.as_deref().and_then(|args| {
            args.split_whitespace()
                .find_map(|t| t.strip_prefix("bmllm.model="))
        });
        matches!(&entry.source, ModelSource::File { path: p } if Some(p.as_str()) == path)
    }

    /// Whether `entry` is the model this boot runs on the GPU. Also after a
    /// failure: the answer is then the GPU's reason, not the CPU.
    #[cfg(feature = "alioth-gpu-infer")]
    fn is_gpu_model(&self, entry: &CatalogEntry) -> bool {
        if !crate::gpu_mode::asked() || !self.is_boot_model(entry) {
            return false;
        }
        // One that is loaded there stays; one that was not read has its error
        // told by the load.
        let info = self.inspect_cache.iter().find(|c| c.entry.id == entry.id);
        let Some(Ok(info)) = info.map(|c| &c.result) else {
            return true;
        };
        crate::gpu_mode::loaded().is_some()
            || crate::gpu_mode::split_is_faster(
                self.bootargs.as_deref(),
                &info.quant,
                info.embedding,
            )
    }
}

impl ModelHost for KernelModelHost {
    fn list(&mut self) -> Result<ModelListing, ModelHostError> {
        let mut catalog = self.build_catalog();
        let mut entries: Vec<TuiModelEntry> = Vec::new();
        let mut disk_available = false;
        let mut disk_error: Option<ModelHostError> = None;
        let mut filesystem: Option<FilesystemKind> = None;
        let mut cache: Vec<InspectedEntry> = Vec::new();
        let mounted = with_model_disk(self.dtb, |store, fs| {
            filesystem = fs;
            if let Err(error) = catalog.discover(store) {
                disk_error = Some(map_model_error(error));
                return;
            }
            disk_available = true;
            let total = catalog.entries().len();
            for id in 0..total {
                let entry = catalog.entries()[id].clone();
                let token = match &entry.source {
                    ModelSource::File { .. } => content_token(&mut *store, &entry),
                    _ => None,
                };
                let result = self
                    .cached_inspection(&entry, fs, token)
                    .unwrap_or_else(|| {
                        catalog.inspect(id, Some(&mut *store), &InspectLimits::default())
                    });
                cache.push(InspectedEntry {
                    entry: entry.clone(),
                    fs,
                    token,
                    result: result.clone(),
                });
                entries.push(row_from_inspect(&entry, result, fs));
            }
        });
        match mounted {
            Ok(()) => {
                if let Some(error) = disk_error {
                    return Err(error);
                }
            }
            Err(ModelDiskError::Mount(error)) => return Err(error),
            Err(ModelDiskError::NoDisk(reason)) => {
                filesystem = None;
                if !self.reported_no_disk {
                    self.reported_no_disk = true;
                    println!("BMLLM: TUI model disk unavailable: {}", reason);
                }
                let fallback = self.build_catalog();
                let total = fallback.entries().len();
                for id in 0..total {
                    let entry = fallback.entries()[id].clone();
                    let result = self
                        .cached_inspection(&entry, None, None)
                        .unwrap_or_else(|| fallback.inspect(id, None, &InspectLimits::default()));
                    cache.push(InspectedEntry {
                        entry: entry.clone(),
                        fs: None,
                        token: None,
                        result: result.clone(),
                    });
                    entries.push(row_from_inspect(&entry, result, None));
                }
            }
        }
        self.inspect_cache = cache;
        #[cfg(feature = "alioth")]
        let before = entries.len();
        #[cfg(feature = "alioth")]
        self.list_shared(&mut entries);
        #[cfg(feature = "alioth")]
        let shared = entries.len() > before;
        #[cfg(not(feature = "alioth"))]
        let shared = false;
        let note = if disk_available || shared {
            None
        } else if entries.is_empty() {
            Some(String::from(
                "no storage: disk unavailable and no embedded model",
            ))
        } else {
            Some(String::from(
                "no storage: disk unavailable (embedded fallback only)",
            ))
        };
        Ok(ModelListing {
            entries,
            disk_available,
            filesystem,
            note,
        })
    }

    fn inspect(&mut self, id: usize) -> Result<ModelDetails, ModelHostError> {
        #[cfg(feature = "alioth")]
        if shared_models::is_shared(id) {
            return self.inspect_shared(id);
        }
        // Fast path: detail view for a catalogue entry already inspected by
        // the last `list()` call. Re-reading the header here made the tap
        // handler block the event loop for several seconds on QEMU/FAT.
        if let Some(cached) = self.inspect_cache.iter().find(|c| c.entry.id == id) {
            return match &cached.result {
                Ok(info) => {
                    let (est, est_err) = match self.estimate_view(info) {
                        Ok(view) => (Some(view), None),
                        Err(reason) => (None, Some(reason)),
                    };
                    Ok(detail_from_inspect(
                        &cached.entry,
                        info,
                        cached.fs,
                        est,
                        est_err,
                    ))
                }
                Err(error) => Err(map_model_error(error.clone())),
            };
        }
        let mut catalog = self.build_catalog();
        let mut outcome: Option<Result<ModelDetails, ModelHostError>> = None;
        let mounted = with_model_disk(self.dtb, |store, fs| {
            if let Err(error) = catalog.discover(store) {
                outcome = Some(Err(map_model_error(error)));
                return;
            }
            let entry = match catalog.get(id) {
                Ok(entry) => entry.clone(),
                Err(error) => {
                    outcome = Some(Err(map_model_error(error)));
                    return;
                }
            };
            let result = catalog.inspect(id, Some(&mut *store), &InspectLimits::default());
            outcome = Some(match result {
                Ok(info) => {
                    let (est, est_err) = match self.estimate_view(&info) {
                        Ok(view) => (Some(view), None),
                        Err(reason) => (None, Some(reason)),
                    };
                    Ok(detail_from_inspect(&entry, &info, fs, est, est_err))
                }
                Err(error) => Err(map_model_error(error)),
            });
        });
        match mounted {
            Ok(()) => outcome.unwrap_or_else(|| {
                Err(ModelHostError::new(
                    ModelErrorKind::Other,
                    "inspect produced no result",
                ))
            }),
            Err(ModelDiskError::Mount(error)) => Err(error),
            Err(ModelDiskError::NoDisk(_)) => {
                let fallback = self.build_catalog();
                let entry = match fallback.get(id) {
                    Ok(entry) => entry.clone(),
                    Err(_) => {
                        return Err(ModelHostError::new(
                            ModelErrorKind::NoDisk,
                            "disk model detail requires storage",
                        ))
                    }
                };
                fallback
                    .inspect(id, None, &InspectLimits::default())
                    .map(|info| {
                        let (est, est_err) = match self.estimate_view(&info) {
                            Ok(view) => (Some(view), None),
                            Err(reason) => (None, Some(reason)),
                        };
                        detail_from_inspect(&entry, &info, None, est, est_err)
                    })
                    .map_err(map_model_error)
            }
        }
    }

    fn verify(&mut self, id: usize) -> Result<IntegrityState, ModelHostError> {
        // Hashing a whole model is loading too.
        let _loading = crate::thermal::loading();
        #[cfg(feature = "alioth")]
        if shared_models::is_shared(id) {
            return self.verify_shared(id);
        }
        let mut catalog = self.build_catalog();
        let mut outcome: Option<Result<IntegrityState, ModelHostError>> = None;
        let mounted = with_model_disk(self.dtb, |store, _fs| {
            if let Err(error) = catalog.discover(store) {
                outcome = Some(Err(map_model_error(error)));
                return;
            }
            outcome = Some(
                catalog
                    .verify_identity_sha256(id, Some(&mut *store))
                    .map(|(identity, integrity)| identity_state(&identity, &integrity))
                    .map_err(map_model_error),
            );
        });
        match mounted {
            Ok(()) => outcome.unwrap_or_else(|| {
                Err(ModelHostError::new(
                    ModelErrorKind::Other,
                    "verify produced no result",
                ))
            }),
            Err(ModelDiskError::Mount(error)) => Err(error),
            Err(ModelDiskError::NoDisk(_)) => {
                let fallback = self.build_catalog();
                if fallback.get(id).is_err() {
                    return Err(ModelHostError::new(
                        ModelErrorKind::NoDisk,
                        "disk model verify requires storage",
                    ));
                }
                fallback
                    .verify_identity_sha256(id, None)
                    .map(|(identity, integrity)| identity_state(&identity, &integrity))
                    .map_err(map_model_error)
            }
        }
    }

    #[cfg(feature = "alioth")]
    fn verify_step(&mut self, id: usize) -> Result<VerifyStep, ModelHostError> {
        // A model in the shared files is hashed a piece a turn.
        if shared_models::is_shared(id) {
            let _loading = crate::thermal::loading();
            return self.verify_shared_step(id);
        }
        self.verify(id).map(VerifyStep::Done)
    }

    #[cfg(feature = "alioth")]
    fn verify_cancel(&mut self) {
        self.shared_verify_cancel();
    }

    fn select(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Result<SelectedModel, ModelHostError> {
        #[cfg(feature = "alioth")]
        if let Some(done) = self.select_staged(id, config) {
            return done;
        }
        let first = self.select_once(id, config);
        // The GPU's model stays loaded beside a small one, so that going back
        // to it is quick; one that does not fit beside it takes its place.
        #[cfg(feature = "alioth-gpu-infer")]
        if matches!(&first, Err(e) if e.kind == ModelErrorKind::OutOfBudget) {
            // SAFETY: the App dropped the old engine before it called this, and
            // `select_gpu` keeps no reference but the one its `InUse` is for.
            if unsafe { crate::gpu_mode::unload() } {
                self.gpu_load_ns = None;
                return self.select_once(id, config);
            }
        }
        first
    }

    #[cfg(feature = "alioth")]
    fn changed(&mut self) -> bool {
        self.shared_changed()
    }

    #[cfg(feature = "alioth")]
    fn restores_previous(&self) -> bool {
        self.shared.is_some()
    }

    #[cfg(feature = "alioth")]
    fn load_step(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Result<tui::model_host::LoadStep, ModelHostError> {
        self.step_load(id, config)
    }

    #[cfg(feature = "alioth")]
    fn load_cancel(&mut self) {
        self.stage = None;
    }

    fn media_file(&mut self) -> Result<Box<dyn tui::engine::MediaFile>, ModelHostError> {
        let start = self.clock.now_ns();
        let budget = self.memory_budget();
        let mounted = with_model_disk(self.dtb, |store, _fs| {
            let loaded = model_store::load_file(store, PICTURE_FILE, budget)?;
            let path = format!("{PICTURE_FILE}.sha256");
            let mut sum = [0u8; 64];
            store.read_at(&path, 0, &mut sum)?;
            let sum = core::str::from_utf8(&sum).map_err(|_| ModelError::Split("sha256"))?;
            match model_store::verify_bytes(loaded.bytes(), Some(sum))? {
                StoreIntegrity::Verified { .. } => Ok(loaded),
                _ => Err(ModelError::Split("sha256")),
            }
        });
        let mut file = match mounted {
            Ok(loaded) => loaded.map_err(map_model_error)?,
            Err(ModelDiskError::Mount(error)) => return Err(error),
            Err(ModelDiskError::NoDisk(reason)) => {
                return Err(ModelHostError::new(ModelErrorKind::NoDisk, reason))
            }
        };
        let limits = Limits::default();
        let repacked =
            inference_core::repack_q4_0x4(&mut [file.bytes_mut()], &limits, &mut || true).map_err(
                |e| ModelHostError::new(ModelErrorKind::Corrupt, format!("repack {e:?}")),
            )?;
        let loaded = LoadedMediaFile { file, repacked };
        println!(
            "BMLLM: TUI PICTURES encoder={} bytes={} load_ms={}",
            PICTURE_FILE,
            loaded.file.len(),
            self.clock.now_ns().saturating_sub(start) / 1_000_000
        );
        Ok(Box::new(loaded))
    }

    fn profile_snapshot(&mut self) -> telemetry::ProfileSnapshot {
        self.profiler.record_peak_heap(crate::ALLOC.peak_bytes());
        self.profiler
            .record_alloc_failures(crate::ALLOC.alloc_failures());
        self.profiler.snapshot()
    }
}

impl KernelModelHost {
    fn select_once(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Result<SelectedModel, ModelHostError> {
        let start_ns = self.clock.now_ns();
        // Boot and every switch load through here.
        let _loading = crate::thermal::loading();
        // The reset is on its way; nothing else is started before it.
        #[cfg(feature = "alioth-gpu-infer")]
        if crate::gpu_mode::hung() {
            return Err(ModelHostError::new(
                ModelErrorKind::Other,
                format!(
                    "the GPU hung and the phone is resetting: {}",
                    crate::gpu_mode::reason().unwrap_or_default()
                ),
            ));
        }
        #[cfg(feature = "alioth-gpu-infer")]
        if let Some(outcome) = self.select_gpu(id, config, start_ns) {
            if outcome.is_ok() {
                crate::gpu_mode::set_in_use(true);
            }
            return outcome;
        }
        #[cfg(feature = "alioth")]
        if shared_models::is_shared(id) {
            return self.select_shared(id, config, start_ns);
        }
        let budget = self.memory_budget();
        let mut loaded_disk = false;
        let mut loaded_bytes = 0u64;
        let mut outcome: Result<SelectedModel, ModelHostError> = Err(ModelHostError::new(
            ModelErrorKind::NoDisk,
            "disk model load requires storage",
        ));
        let mounted = with_model_disk(self.dtb, |store, _fs| {
            let mut catalog = self.build_catalog();
            if let Err(error) = catalog.discover(store) {
                outcome = Err(map_model_error(error));
                return;
            }
            let entry = match catalog.get(id) {
                Ok(entry) => entry.clone(),
                Err(error) => {
                    outcome = Err(map_model_error(error));
                    return;
                }
            };
            // Header-only estimator gate: refuse an over-budget model before
            // reading tensor bytes.
            let info = match catalog.inspect(id, Some(&mut *store), &InspectLimits::default()) {
                Ok(info) => info,
                Err(error) => {
                    outcome = Err(map_model_error(error));
                    return;
                }
            };
            // A model the engine cannot run is refused in those words, before
            // the estimate says something else about it.
            if let Some(why) = model_store::shared::refusal(&info) {
                outcome = Err(ModelHostError::new(ModelErrorKind::Unsupported, why));
                return;
            }
            match self.estimate_view(&info) {
                Ok(view) if !view.fits => {
                    outcome = Err(ModelHostError::new(
                        ModelErrorKind::OutOfBudget,
                        format!(
                            "estimated memory {} bytes (weights {}, kv {}, runtime {}, tokenizer {}, temporary {}, reserve {}) exceeds {} available (context {})",
                            view.total,
                            view.weights,
                            view.kv_cache,
                            view.runtime_buffers,
                            view.tokenizer,
                            view.temporary,
                            view.platform_reserve,
                            view.available,
                            view.context_len
                        ),
                    ));
                    return;
                }
                Ok(_) => {}
                Err(reason) => {
                    outcome = Err(ModelHostError::new(
                        ModelErrorKind::Corrupt,
                        format!("memory estimate: {}", reason),
                    ));
                    return;
                }
            }
            match &entry.source {
                ModelSource::Embedded { bytes } => {
                    let bytes: &'static [u8] = bytes;
                    loaded_bytes = entry.size;
                    let integrity = match crate::model_store::embedded_integrity(bytes) {
                        Ok(integrity) => integrity,
                        Err(error) => {
                            outcome = Err(map_model_error(error));
                            return;
                        }
                    };
                    let identity = ModelIdentity::Single {
                        sha256: integrity.sha256().to_string(),
                    };
                    let state = identity_state(&identity, &integrity);
                    let sha256 = identity.as_str().to_string();
                    outcome = self.build_selected(
                        &entry,
                        ModelBytes::Embedded(bytes),
                        state,
                        sha256,
                        start_ns,
                        config,
                    );
                }
                ModelSource::File { path } => {
                    if let Some(reason) = entry.split_error {
                        outcome = Err(map_model_error(ModelError::Split(reason)));
                        return;
                    }
                    loaded_disk = true;
                    loaded_bytes = entry.size;
                    let is_split = entry.shard_count > 1
                        || entry.shards.len() > 1
                        || model_format::parse_shard_file_name(path).is_some();
                    // Contiguous-allocation admission gate: check each shard
                    // buffer against the existing budget and the largest
                    // contiguous heap extent before loading any shard bytes.
                    let shard_sizes = match shard_allocation_sizes(&mut *store, &entry) {
                        Ok(sizes) => sizes,
                        Err(error) => {
                            outcome = Err(map_model_error(error));
                            return;
                        }
                    };
                    let heap = crate::board::heap::stats();
                    let budget_usable = budget.usable();
                    if let ContiguousAdmission::Refused {
                        index,
                        bytes,
                        largest_free_block,
                        budget_headroom,
                    } = admit_contiguous(
                        &shard_sizes,
                        Some(budget_usable),
                        Some(heap.largest_free_block),
                    ) {
                        self.admission_refusals = self.admission_refusals.saturating_add(1);
                        let largest = largest_free_block.unwrap_or(0);
                        let headroom = budget_headroom.unwrap_or(0);
                        let message = format!(
                            "shard {} of {} needs {} bytes but largest free block is {} bytes (budget headroom {} bytes, budget usable {} bytes; total free {} bytes is not proof of contiguous space)",
                            index + 1,
                            shard_sizes.len(),
                            bytes,
                            largest,
                            headroom,
                            budget_usable,
                            heap.free_bytes,
                        );
                        println!(
                            "BMLLM: TUI MODEL admission refused shard={} size={} largest_free_block={} budget_headroom={} refusals={}",
                            index + 1,
                            bytes,
                            largest,
                            headroom,
                            self.admission_refusals
                        );
                        outcome = Err(ModelHostError::new(ModelErrorKind::OutOfBudget, message));
                        return;
                    }
                    if is_split {
                        match catalog.load_shards(id, &mut *store, budget) {
                            Ok((shards, integrities)) => {
                                // Weakest shard wins (Mismatch > Unverified >
                                // Verified), matching ModelCatalog::verify_sha256
                                // (P18-R-13): one unverified shard means the
                                // model is not shown as verified.
                                let all = integrities.as_deref().unwrap_or(&[]);
                                let weakest = all
                                    .iter()
                                    .find(|i| matches!(i, StoreIntegrity::Mismatch { .. }))
                                    .or_else(|| {
                                        all.iter().find(|i| {
                                            matches!(i, StoreIntegrity::Unverified { .. })
                                        })
                                    })
                                    .or_else(|| all.first());
                                let identity = match split_identity(&mut *store, &entry, all) {
                                    Ok(identity) => identity,
                                    Err(error) => {
                                        outcome = Err(error);
                                        return;
                                    }
                                };
                                let state = match weakest {
                                    Some(integrity) => identity_state(&identity, integrity),
                                    None => IntegrityState::Unverified {
                                        sha256: identity.as_str().to_string(),
                                    },
                                };
                                let sha256 = identity.as_str().to_string();
                                outcome = self.build_selected(
                                    &entry,
                                    ModelBytes::Owned(shards),
                                    state,
                                    sha256,
                                    start_ns,
                                    config,
                                );
                            }
                            Err(error) => outcome = Err(map_model_error(error)),
                        }
                    } else {
                        match catalog.load(id, Some(&mut *store), budget) {
                            Ok((loaded, integrity)) => {
                                let (identity, state) = match integrity.as_ref() {
                                    Some(value) => {
                                        let identity = ModelIdentity::Single {
                                            sha256: value.sha256().to_string(),
                                        };
                                        let state = identity_state(&identity, value);
                                        (identity, state)
                                    }
                                    None => {
                                        let identity = ModelIdentity::Single {
                                            sha256: String::new(),
                                        };
                                        let state = IntegrityState::Unverified {
                                            sha256: String::new(),
                                        };
                                        (identity, state)
                                    }
                                };
                                let sha256 = identity.as_str().to_string();
                                outcome = self.build_selected(
                                    &entry,
                                    ModelBytes::Owned(LoadedShards::from_single(loaded)),
                                    state,
                                    sha256,
                                    start_ns,
                                    config,
                                );
                            }
                            Err(error) => outcome = Err(map_model_error(error)),
                        }
                    }
                }
            }
        });
        let result: Result<SelectedModel, ModelHostError> = match mounted {
            Ok(()) => outcome,
            Err(ModelDiskError::Mount(error)) => Err(error),
            Err(ModelDiskError::NoDisk(reason)) => {
                let fallback = self.build_catalog();
                if let Ok(entry) = fallback.get(id).cloned() {
                    match &entry.source {
                        ModelSource::Embedded { bytes } => {
                            let bytes: &'static [u8] = bytes;
                            crate::model_store::embedded_integrity(bytes)
                                .map_err(map_model_error)
                                .and_then(|integrity| {
                                    let identity = ModelIdentity::Single {
                                        sha256: integrity.sha256().to_string(),
                                    };
                                    let state = identity_state(&identity, &integrity);
                                    let sha256 = identity.as_str().to_string();
                                    loaded_bytes = entry.size;
                                    self.build_selected(
                                        &entry,
                                        ModelBytes::Embedded(bytes),
                                        state,
                                        sha256,
                                        start_ns,
                                        config,
                                    )
                                })
                        }
                        ModelSource::File { .. } => {
                            if !self.reported_no_disk {
                                self.reported_no_disk = true;
                                println!("BMLLM: TUI model disk unavailable: {}", reason);
                            }
                            Err(ModelHostError::new(
                                ModelErrorKind::NoDisk,
                                "disk unavailable",
                            ))
                        }
                    }
                } else {
                    Err(ModelHostError::new(
                        ModelErrorKind::NoDisk,
                        "disk unavailable",
                    ))
                }
            }
        };
        if result.is_ok() {
            let select_ns = self.clock.now_ns().saturating_sub(start_ns);
            // Audit P20-A-06: the TUI select span covers mount, read,
            // verify and model build together; record it only as the load
            // total. Storage rate, mount and discovery stay unrecorded (null)
            // because this span does not measure them separately.
            #[cfg(feature = "alioth-gpu-infer")]
            crate::gpu_mode::set_in_use(false);
            let _ = loaded_disk;
            self.profiler.record_model_load(loaded_bytes, select_ns);
            self.profiler.record_peak_heap(crate::ALLOC.peak_bytes());
            self.profiler
                .record_alloc_failures(crate::ALLOC.alloc_failures());
        }
        result
    }
}

fn kernel_heap_free(memory: &QemuMemorySource) -> Option<u64> {
    let mut breakdown = MemoryBreakdown::default();
    MemorySource::fill_memory(memory, &mut breakdown);
    breakdown.heap_free_bytes
}

/// QEMU/host lifecycle self-test (`bmllm.tui_model_switch_test=N`): load and
/// drop a model N times through the real catalogue host and assert heap live
/// bytes return exactly to baseline (plus bounded free-list drift), proving
/// the owned model slot drops previous bytes, Model norms and session/KV on
/// every switch.
///
/// `refuse` names, comma separated, the models whose selection must fail
/// (`bmllm.tui_model_switch_refuse=`): the heap must come back after those too.
fn run_model_switch_selftest(host: &mut KernelModelHost, iterations: usize, refuse: &str) -> bool {
    let refused = |name: &str| refuse.split(',').any(|wanted| wanted == name);
    let listing = match host.list() {
        Ok(listing) => listing,
        Err(error) => {
            println!(
                "BMLLM: TUI MODEL_SWITCH_TEST FAIL list error={}",
                error.ui_message()
            );
            return false;
        }
    };
    // Only cycle models this engine can run; list the rest so a catalogue
    // that marks an unloadable model as supported is visible in the log.
    let mut loadable = Vec::new();
    for entry in &listing.entries {
        println!(
            "BMLLM: TUI MODEL_SWITCH_TEST entry id={} name={} arch={} supported={}",
            entry.id,
            entry.name,
            entry.arch.as_deref().unwrap_or("-"),
            entry.supported
        );
        if entry.supported || refused(&entry.name) {
            loadable.push(entry);
        }
    }
    if loadable.is_empty() || iterations == 0 {
        println!(
            "BMLLM: TUI MODEL_SWITCH_TEST FAIL loadable=0 iterations={}",
            iterations
        );
        return false;
    }
    // Allocated before the baselines so it is part of them.
    let mut history: Vec<u64> = Vec::with_capacity(iterations);
    let Some(baseline) = kernel_heap_free(&host.memory) else {
        println!("BMLLM: TUI MODEL_SWITCH_TEST FAIL no heap stats");
        return false;
    };
    let baseline_live = crate::ALLOC.live_bytes();
    // CountingAlloc live bytes is the authoritative leak check; heap_lost
    // must stay 0. Free bytes: the small-object arenas cost a one-time,
    // bounded amount (arena tails smaller than one chunk) while the first
    // pass through the models warms them up, so (a) the total drift from the
    // boot baseline is bounded and (b) after the first full pass, every
    // cycle must return to the free value of the same model one pass earlier
    // (steady state: any per-cycle leak fails here).
    let warmup_slack: i128 = 1 << 20;
    let steady_slack: i128 = 4096;

    let config = SelectConfig {
        context_len: 64,
        max_new_tokens: 8,
        workers: 1,
        backend: 0,
        sampler: SamplerConfig::GREEDY,
    };
    let mut ok = true;
    for i in 0..iterations {
        let entry = loadable[i % loadable.len()];
        let outcome = match host.select(entry.id, &config) {
            Ok(selected) => {
                drop(selected);
                match refused(&entry.name) {
                    false => Ok(()),
                    true => Err(String::from("loaded, though it must be refused")),
                }
            }
            Err(error) if refused(&entry.name) => {
                println!(
                    "BMLLM: TUI MODEL_SWITCH_TEST refused iter={} model={} reason={}",
                    i + 1,
                    entry.name,
                    error.ui_message()
                );
                Ok(())
            }
            Err(error) => Err(error.ui_message()),
        };
        match outcome {
            Ok(()) => {
                let Some(free) = kernel_heap_free(&host.memory) else {
                    println!(
                        "BMLLM: TUI MODEL_SWITCH_TEST FAIL iter={} no heap stats",
                        i + 1
                    );
                    return false;
                };
                let live = crate::ALLOC.live_bytes();
                let free_delta = free as i128 - baseline as i128;
                let lost = crate::board::heap::stats().lost_bytes;
                println!(
                    "BMLLM: TUI MODEL_SWITCH_TEST iter={} model={} free={} baseline={} free_delta={} live={} live_baseline={} heap_lost={}",
                    i + 1,
                    entry.name,
                    free,
                    baseline,
                    free_delta,
                    live,
                    baseline_live,
                    lost
                );
                let steady_drift = if i >= loadable.len() {
                    free as i128 - history[i - loadable.len()] as i128
                } else {
                    0
                };
                history.push(free);
                if live != baseline_live
                    || free_delta.abs() > warmup_slack
                    || steady_drift.abs() > steady_slack
                    || lost != 0
                {
                    println!(
                        "BMLLM: TUI MODEL_SWITCH_TEST iter={} drift={} (steady limit {}, warmup limit {})",
                        i + 1,
                        steady_drift,
                        steady_slack,
                        warmup_slack
                    );
                    ok = false;
                }
            }
            Err(error) => {
                println!(
                    "BMLLM: TUI MODEL_SWITCH_TEST FAIL iter={} model={} error={}",
                    i + 1,
                    entry.name,
                    error
                );
                return false;
            }
        }
    }
    let final_free = kernel_heap_free(&host.memory).unwrap_or(0);
    let final_live = crate::ALLOC.live_bytes();
    let free_delta = final_free as i128 - baseline as i128;
    let final_lost = crate::board::heap::stats().lost_bytes;
    let passed =
        ok && final_live == baseline_live && free_delta.abs() <= warmup_slack && final_lost == 0;
    println!(
        "BMLLM: TUI MODEL_SWITCH_TEST summary iterations={} entries={} admission_refusals={} free_baseline={} free_final={} free_delta={} live_baseline={} live_final={} heap_lost={} ok={}",
        iterations,
        loadable.len(),
        host.admission_refusals,
        baseline,
        final_free,
        free_delta,
        baseline_live,
        final_live,
        final_lost,
        passed
    );
    passed
}

/// Configures ramfb from the DTB fw_cfg node and runs the TUI event loop.
/// Returns false after printing `BMLLM: TUI FAIL` on setup errors.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let thermal_policy = crate::thermal::policy(platform);
    println!(
        "BMLLM: TUI thermal allow_bounded_no_sensor={}",
        thermal_policy.no_sensor.is_allowed()
    );
    #[cfg(feature = "alioth")]
    println!("BMLLM: mode=tui framebuffer=alioth input=usb-serial-diagnostic+ft3658u");
    #[cfg(feature = "ipad-mini4")]
    println!("BMLLM: mode=tui framebuffer=ipad input=usb-serial+touch");
    #[cfg(not(feature = "panel"))]
    println!("BMLLM: mode=tui input=virtio-input keyboard+tablet (Agent C driver)");
    #[cfg(feature = "panel")]
    let (fb_width, fb_height) = platform
        .framebuffer
        .as_ref()
        .map_or(PANEL, |f| (f.info.width, f.info.height));
    #[cfg(not(feature = "panel"))]
    let (fb_width, fb_height) =
        parse_fb_size(platform.bootargs()).unwrap_or((DEFAULT_FB_WIDTH, DEFAULT_FB_HEIGHT));
    let Some(fb_stride) = fb_width.checked_mul(4) else {
        println!("BMLLM: TUI FAIL: bad framebuffer width");
        return false;
    };
    let Some(fb_size) = (fb_stride as usize).checked_mul(fb_height as usize) else {
        println!("BMLLM: TUI FAIL: bad framebuffer size");
        return false;
    };
    println!("BMLLM: TUI fb-config {}x{}", fb_width, fb_height);
    let dtb = platform.dtb_slice();
    let clock = platform.clock;
    let info = platform.info;
    let thermal = platform.thermal;
    let frequency = platform.frequency;
    let memory = platform.memory;
    let embedded = crate::model_store::embedded(platform);
    let backend = Aarch64::new(info.cpu_features);
    #[cfg(feature = "ipad-mini4")]
    let backend = crate::board::gpu::share::WithGpu::new(backend);
    let backend: &'static dyn Backend = Box::leak(Box::new(backend));
    let backend_name = String::from(backend.name());
    let pool: &'static dyn WorkerPool = Box::leak(Box::new(platform.workers));
    let bench_clock: &'static dyn Clock = Box::leak(Box::new(clock));
    // The phone's storage is never written: its chats stay in memory.
    let in_memory = cfg!(feature = "panel")
        || platform
            .bootargs()
            .is_some_and(|args| args.split_whitespace().any(|a| a == "bmllm.history=ram"));
    let mut store_host: Box<dyn StoreHost> = if in_memory {
        println!("BMLLM: TUI STORAGE memory only, lost at restart");
        Box::new(tui::storage::RamHost::new())
    } else {
        Box::new(KernelStoreHost {
            dtb,
            reported_unavailable: false,
            reported_read_only: false,
        })
    };
    // Before any model is loaded, so that its memory estimate sees it.
    #[cfg(feature = "panel")]
    let shadow_buffers = tui::shadow::ShadowBuffers::try_new(
        platform
            .framebuffer
            .as_ref()
            .map_or(fb_stride, |f| f.info.stride_bytes) as usize,
        fb_height as usize,
    );
    #[cfg(feature = "alioth")]
    crate::random::check(platform.bootargs());
    #[cfg(feature = "alioth")]
    {
        use platform_alioth::failsafe::turned;
        // From here a step that hangs ends in a reset within a minute or so,
        // not at the deadline.
        turned();
        crate::adsp::check(dtb, platform.bootargs());
        turned();
        crate::audio::boot(dtb, platform.bootargs());
        turned();
        crate::camera::boot(platform.bootargs());
        crate::wifi::boot(platform.bootargs());
        turned();
    }
    #[cfg(feature = "alioth")]
    let files = crate::files::Files::new(platform.bootargs());
    let persisted_selection = tui::storage::load_model_selection_with(store_host.as_mut());
    let mut model_host = KernelModelHost {
        context_preset: crate::chat_mode::boot_context(platform.bootargs()),
        dtb,
        embedded,
        backend,
        pool,
        clock,
        bench_clock,
        info,
        thermal,
        frequency,
        memory,
        thermal_policy,
        reported_no_disk: false,
        repack: crate::model_store::repack_enabled(platform),
        admission_refusals: 0,
        profiler: Profiler::new(crate::infer::profiling_enabled(platform)),
        inspect_cache: Vec::new(),
        #[cfg(feature = "alioth")]
        stage: None,
        #[cfg(feature = "alioth-gpu-infer")]
        bootargs: platform.bootargs().map(String::from),
        #[cfg(feature = "alioth-gpu-infer")]
        gpu_load_ns: None,
        #[cfg(feature = "alioth")]
        shared: files.clone().map(shared_models::Shelf::new),
    };
    if let Some(iterations) = platform
        .bootargs()
        .and_then(|args| {
            args.split_whitespace()
                .find_map(|arg| arg.strip_prefix("bmllm.tui_model_switch_test="))
        })
        .and_then(|value| value.parse::<usize>().ok())
    {
        let refuse = platform.bootargs().and_then(|args| {
            args.split_whitespace()
                .find_map(|arg| arg.strip_prefix("bmllm.tui_model_switch_refuse="))
        });
        let ok = run_model_switch_selftest(&mut model_host, iterations, refuse.unwrap_or(""));
        println!(
            "BMLLM: TUI MODEL_SWITCH_TEST {}",
            if ok { "PASS" } else { "FAIL" }
        );
        return ok;
    }
    #[cfg(not(feature = "alioth"))]
    if let (true, Some(bytes)) = (
        platform.bootargs().is_some_and(|args| {
            args.split_whitespace()
                .any(|a| a == "bmllm.load_split_test=1")
        }),
        embedded.and_then(|store| store.bytes(0)),
    ) {
        return load_split_test::run(bytes, &clock);
    }
    let (context_len, max_new_tokens) = (512, 64);
    // The split model leaves room for a longer conversation.
    #[cfg(feature = "alioth-gpu-infer")]
    let (context_len, max_new_tokens) = if crate::gpu_mode::asked() {
        (GPU_CONTEXT, GPU_REPLY)
    } else {
        (context_len, max_new_tokens)
    };
    // So does LFM3, whose sliding attention keeps it cheap.
    let lfm3 = platform.bootargs().is_some_and(|args| {
        let mut models = args
            .split_whitespace()
            .filter_map(|arg| arg.strip_prefix("bmllm.model="));
        models.any(|path| path.contains("lfm3"))
    });
    let (context_len, max_new_tokens) = if lfm3 {
        (LFM3_CONTEXT, LFM3_REPLY)
    } else {
        (context_len, max_new_tokens)
    };
    // Its two gigabytes hold the small models and a long conversation.
    #[cfg(feature = "ipad-mini4")]
    let (context_len, max_new_tokens) = (2048.max(context_len), 512.max(max_new_tokens));
    let boot_cfg = SelectConfig {
        context_len,
        max_new_tokens,
        workers: pool.workers().max(1),
        backend: 0,
        sampler: SamplerConfig::GREEDY,
    };
    let bootarg_model = platform
        .bootargs()
        .and_then(|args| {
            args.split_whitespace()
                .find_map(|arg| arg.strip_prefix("bmllm.model="))
        })
        .map(String::from);
    let mut selected: Option<SelectedModel> = None;
    let mut selection_via = "fallback";
    let mut boot_failure: Option<String> = None;
    let mut changed_model: Option<String> = None;
    let listing = match model_host.list() {
        Ok(listing) => Some(listing),
        Err(error) => {
            boot_failure = Some(format!("model catalogue: {}", error.ui_message()));
            None
        }
    };
    crate::model_store::report_catalogue(store_host.as_mut());
    if let Some(listing) = listing.as_ref() {
        if let Some(arg) = bootarg_model.as_deref() {
            println!("BMLLM: TUI MODEL bootarg={}", arg);
            if let Some(entry) = listing
                .entries
                .iter()
                .find(|entry| entry.model_id == arg || entry.name == arg)
            {
                match model_host.select(entry.id, &boot_cfg) {
                    Ok(model) => {
                        selected = Some(model);
                        selection_via = "bootarg";
                    }
                    Err(error) => {
                        let reason = error.ui_message();
                        println!(
                            "BMLLM: TUI MODEL bootarg={} unavailable: {}; trying fallback",
                            arg, reason
                        );
                        boot_failure = Some(reason);
                    }
                }
            } else {
                println!(
                    "BMLLM: TUI MODEL bootarg={} not in catalogue; trying fallback",
                    arg
                );
                boot_failure = Some(format!("model not found: {}", arg));
            }
        } else if let Some(selection) = persisted_selection.as_ref() {
            let entry = listing
                .entries
                .iter()
                .find(|entry| entry.model_id == selection.model_id);
            if let Some(entry) = entry {
                match model_host.select(entry.id, &boot_cfg) {
                    Ok(model) => match crate::model_store::changed_since_saved(
                        store_host.as_mut(),
                        selection,
                        &model.sha256,
                    ) {
                        None => {
                            selected = Some(model);
                            selection_via = "restored";
                        }
                        Some(reason) => {
                            println!("BMLLM: TUI MODEL {}; trying embedded", reason);
                            changed_model = Some(format!("boot: {reason}"));
                            boot_failure = Some(reason);
                        }
                    },
                    Err(error) => {
                        let reason = error.ui_message();
                        println!(
                            "BMLLM: TUI MODEL restored={} unavailable: {}; trying embedded",
                            selection.model_id, reason
                        );
                        boot_failure = Some(reason);
                    }
                }
            } else {
                println!(
                    "BMLLM: TUI MODEL restored={} not in catalogue; trying embedded",
                    selection.model_id
                );
                boot_failure = Some(format!("model not found: {}", selection.model_id));
            }
        }
        if selected.is_none() {
            let fallback = listing
                .entries
                .iter()
                .find(|entry| entry.source == ModelSourceKind::Embedded)
                .or_else(|| listing.entries.first());
            if let Some(entry) = fallback {
                match model_host.select(entry.id, &boot_cfg) {
                    Ok(model) => {
                        selected = Some(model);
                        selection_via = "fallback";
                    }
                    Err(error) => {
                        let reason = error.ui_message();
                        println!(
                            "BMLLM: TUI MODEL fallback {} unavailable: {}",
                            entry.model_id, reason
                        );
                        boot_failure = Some(reason);
                    }
                }
            } else if boot_failure.is_none() {
                boot_failure = Some(String::from("no model available"));
            }
        }
    }
    let mut app_cfg = AppConfig::new(
        info,
        Box::new(tui::engine::NullEngine),
        Box::new(tui::engine::NullBenchRunner),
    );
    if let Some(selected) = selected {
        println!(
            "BMLLM: TUI MODEL boot id={} name={} source={} quant={} sha256={} via={}",
            selected.model_id,
            selected.name,
            selected.source.as_str(),
            selected.quant,
            selected.sha256,
            selection_via
        );
        app_cfg.model_name = selected.name.clone();
        app_cfg.model_id = selected.model_id.clone();
        app_cfg.model_quant = Some(selected.quant.clone());
        app_cfg.models.push(selected.name.clone());
        app_cfg.install_selected(selected);
    } else {
        let reason = boot_failure.unwrap_or_else(|| String::from("no model available"));
        println!("BMLLM: TUI MODEL boot state=failed reason={}", reason);
        app_cfg.fail_model_load(reason);
    }
    app_cfg.allow_reboot = cfg!(feature = "panel");
    app_cfg.allow_poweroff = cfg!(feature = "alioth")
        && platform
            .bootargs()
            .is_some_and(|args| args.split_whitespace().any(|a| a == "bmllm.poweroff=on"));
    app_cfg.result_sink = Some(result_sink::for_boot_env(info.boot_env));
    app_cfg.worker_pool = Some(pool);
    app_cfg.cpu_frequency = frequency;
    // QEMU topology + memory sources are Copy snapshots; leaking them gives
    // the TUI the 'static trait objects it samples on the refresh interval.
    // QemuMemorySource::fill_memory reads live heap counters inside platform.
    app_cfg.cpu_topology = Some(Box::leak(Box::new(platform.topology)));
    app_cfg.memory_source = Some(Box::leak(Box::new(memory)));
    app_cfg.backend_name = backend_name;
    app_cfg.engine_version = String::from("inference-core/bmllm-kernel");
    app_cfg.model_host = Some(Box::new(model_host));
    app_cfg.store_host = Some(store_host);
    #[cfg(feature = "alioth")]
    if let Some(files) = &files {
        app_cfg.files_host = Some(Box::new(files_page::KernelFilesHost(files.clone())));
    }
    app_cfg.memory_map.push(format!(
        "RAM {} MiB",
        platform
            .info
            .ram_total_bytes
            .unwrap_or(0)
            .saturating_div(1024 * 1024)
    ));
    if let Some(sensor) = thermal {
        app_cfg.thermal = Some(Box::new(StaticThermal(sensor)));
    }
    #[cfg(feature = "panel")]
    app_cfg.initial_log.push(String::from(
        "boot: TUI mode on the board's framebuffer (serial diagnostic input)",
    ));
    #[cfg(not(feature = "panel"))]
    app_cfg
        .initial_log
        .push(String::from("boot: TUI mode on QEMU virt"));
    app_cfg.initial_log.extend(changed_model.clone());
    let mut app = App::new(app_cfg);
    if let Some(warning) = &changed_model {
        app.warn(warning);
    }
    if cfg!(feature = "ipad-mini4") {
        app.navigate(Screen::Chat);
        app.suggest_screen_minutes(3);
    }
    println!("BMLLM: TUI RESTORE {}", app.debug_restore_status());

    #[cfg(feature = "panel")]
    let fb = {
        #[cfg(feature = "alioth")]
        let (info, base, size) = platform.framebuffer.as_ref().map_or(
            (
                crate::board::framebuffer_info(),
                crate::board::CONT_SPLASH_BASE,
                crate::board::CONT_SPLASH_SIZE,
            ),
            |f| (f.info, f.base, f.size),
        );
        #[cfg(feature = "ipad-mini4")]
        let Some((info, base, size)) = platform
            .framebuffer
            .as_ref()
            .map(|f| (f.info, f.base, f.size))
        else {
            println!("BMLLM: TUI FAIL: the loader left no framebuffer");
            return false;
        };
        let _ = (fb_stride, fb_size);
        println!(
            "BMLLM: TUI board fb {}x{} stride={} base=0x{:x} size=0x{:x}",
            info.width, info.height, info.stride_bytes, base, size
        );
        // SAFETY: the board's MMU identity-maps `base..base+size` (the
        // framebuffer that its loader left on) Normal-NC; this SimpleFb is
        // the sole owner for the rest of this diverging TUI loop and passes
        // noop_cache_clean because Normal-NC needs no cache maintenance.
        match unsafe { SimpleFb::new(base as usize, size as usize, info, noop_cache_clean) } {
            Ok(f) => f,
            Err(e) => {
                println!("BMLLM: TUI FAIL: board framebuffer init: {}", e);
                return false;
            }
        }
    };

    #[cfg(not(feature = "panel"))]
    let mut dma = AlignedDma([0u8; 48]);
    #[cfg(not(feature = "panel"))]
    let mut fb = {
        let fb_layout = match Layout::from_size_align(fb_size, 4096) {
            Ok(l) => l,
            Err(_) => {
                println!("BMLLM: TUI FAIL: bad framebuffer layout");
                return false;
            }
        };
        // SAFETY: page-aligned zeroed heap allocation of fb_size bytes; it lives
        // for the entire TUI loop (never freed) and is exclusively owned by the
        // framebuffer below.
        let pixels_ptr = unsafe { alloc_zeroed(fb_layout) };
        if pixels_ptr.is_null() {
            println!("BMLLM: TUI FAIL: framebuffer allocation failed");
            return false;
        }
        // SAFETY: pixels_ptr is non-null, page-aligned and valid for fb_size bytes
        // for the rest of this function; Ramfb is the only owner and never frees it.
        let pixels: &'static mut [u8] =
            unsafe { core::slice::from_raw_parts_mut(pixels_ptr, fb_size) };
        let info = FramebufferInfo {
            width: fb_width,
            height: fb_height,
            stride_bytes: fb_stride,
            format: PixelFormat::Xrgb8888,
        };
        let fw_cfg_base = platform
            .fw_cfg()
            .map(|f| f.base as usize)
            .unwrap_or(fb_drivers::QEMU_VIRT_FW_CFG_BASE);
        println!(
            "BMLLM: TUI fb {}x{} stride={} fw_cfg=0x{:x} (source={})",
            fb_width,
            fb_height,
            fb_stride,
            fw_cfg_base,
            if platform.fw_cfg().is_some() {
                "dtb"
            } else {
                "qemu-virt-default"
            }
        );
        // SAFETY: fw_cfg_base comes from the DTB qemu,fw-cfg-mmio node (or QEMU
        // virt default), dma is 8-byte aligned and pixels is identity-mapped RAM;
        // both outlive the returned Ramfb in this function. The pixel buffer is
        // Normal-WB heap RAM, so pass mmu::clean_range as the mandatory clean hook
        // and mmu::clean_invalidate_range as the invalidate hook for the
        // device-written DMA status word (Ramfb cleans descriptors and dirty rows).
        match unsafe {
            Ramfb::new(
                fw_cfg_base,
                &mut dma.0[..],
                pixels,
                info,
                mmu::clean_range,
                mmu::clean_invalidate_range,
            )
        } {
            Ok(r) => r,
            Err(e) => {
                println!("BMLLM: TUI FAIL: ramfb init: {}", e);
                return false;
            }
        }
    };

    #[cfg(feature = "panel")]
    crate::board::screen::suspend();

    // Keep the UI inside the panel's safe area (rounded corners, curved side
    // edges, punch-hole camera): the same page margins as the boot console.
    #[cfg(feature = "panel")]
    let insets = INSETS;
    #[cfg(feature = "panel")]
    let fb = match tui::inset::InsetFramebuffer::new(fb, insets) {
        Ok(f) => f,
        Err(_) => {
            println!("BMLLM: TUI FAIL: safe-area insets leave no drawable area");
            return false;
        }
    };
    // Draw off screen and copy finished rows, so a redraw does not flash.
    #[cfg(feature = "panel")]
    let mut fb = {
        let fb = tui::shadow::ShadowFramebuffer::new(fb, shadow_buffers);
        println!("BMLLM: TUI off-screen buffer bytes={}", fb.buffer_bytes());
        fb
    };
    // From here on, coordinates are in app (safe-area) space.
    let (fb_width, fb_height) = {
        let info = platform_api::Framebuffer::info(&fb);
        (info.width, info.height)
    };
    #[cfg(feature = "panel")]
    println!(
        "BMLLM: TUI safe-area insets l={} t={} r={} b={} app={}x{}",
        insets.left, insets.top, insets.right, insets.bottom, fb_width, fb_height
    );

    app.render(&mut fb);
    #[cfg(feature = "alioth")]
    {
        // The TUI is healthy and owns the screen: disarm the deadline /
        // failsafe reset as the chat and hold modes do.
        crate::board::failsafe::mark_done();
    }

    println!(
        "BMLLM: TUI HOME RENDERED screen={} stats_ctx_limit={}",
        app.screen().as_str(),
        app.stats().context_limit
    );
    for line in app.debug_hit_lines() {
        println!("BMLLM: TUI {}", line);
    }

    // ---- input backends -------------------------------------------------
    #[cfg(feature = "panel")]
    let mut serial = SerialInput::new(UsbBytes, fb_width, fb_height);
    #[cfg(feature = "panel")]
    let mut transfer = tui::transfer::Transfer::default();
    #[cfg(feature = "panel")]
    let touch: Box<dyn InputBackend> = match crate::board::touch::take_input() {
        Some(source) => Box::new(SourceBackend::new(
            crate::board::touch::NAME,
            InputOrigin::Touchscreen,
            source,
        )),
        None => {
            println!(
                "BMLLM: TUI touch unavailable: {:?}",
                crate::board::touch::init_state()
            );
            Box::new(UnavailableTouch::new(
                "platform did not start its touch screen",
            ))
        }
    };
    #[cfg(feature = "panel")]
    let mut touch: Box<dyn InputBackend> = Box::new(tui::inset::InsetBackend::new(
        touch, insets, fb_width, fb_height,
    ));
    #[cfg(feature = "panel")]
    println!(
        "BMLLM: TUI input backends: {} (tap X Y | swipe X1 Y1 X2 Y2 | key TEXT | enter | backspace | cancel | back | up | down | status | reboot [bootloader]); touch: {}",
        serial.name(),
        touch.name(),
    );

    #[cfg(not(feature = "panel"))]
    let mut devices = {
        // Discover virtio-mmio transports from the DTB and attach the QEMU
        // virtio-input keyboard/tablet devices (Agent C driver).
        let mut mmio_bases = [0u64; 32];
        let n_bases = find_virtio_mmio(platform.dtb_slice(), &mut mmio_bases);
        let mut devices: [Option<VirtioBackend>; 2] = [None, None];
        let mut found = 0usize;
        for &base in &mmio_bases[..n_bases] {
            if found >= devices.len() {
                break;
            }
            let Some((dma, ptr, layout)) = alloc_input_dma() else {
                break;
            };
            // SAFETY: base is a DTB virtio,mmio window mapped Device-nGnRE by the
            // identity MMU; dma is page-aligned identity-mapped heap memory with
            // disjoint ring slices and is leaked on success.
            match unsafe { VirtioInput::new(base as usize, dma) } {
                Ok(mut dev) => {
                    dev.set_transform(qemu_transform(fb_width, fb_height));
                    devices[found] = Some(VirtioBackend(dev));
                    found += 1;
                    println!("BMLLM: TUI virtio-input[{}] base=0x{:x}", found - 1, base);
                }
                Err(_) => {
                    // SAFETY: VirtioInput::new returned Err and dropped its DMA
                    // slices without retaining them; the allocation is ours.
                    unsafe { dealloc(ptr, layout) };
                }
            }
        }
        if found == 0 {
            println!(
            "BMLLM: TUI FAIL: no virtio-input device (use -device virtio-keyboard-device -device virtio-tablet-device)"
        );
            return false;
        }
        devices
    };

    // Tap tolerance follows the panel's pixel density.
    #[cfg(feature = "panel")]
    let shorter_side = PANEL.0;
    #[cfg(not(feature = "panel"))]
    let shorter_side = fb_width.min(fb_height);
    let mut router = InputRouter::for_screen(shorter_side);
    let mut guard = GenGuard::new(thermal_policy, platform.thermal, bench_clock);
    #[cfg(feature = "alioth")]
    crate::thermal::connect_clocks(&mut guard.guard);
    let mut last_screen = app.screen();
    let mut last_tokens = 0usize;
    let mut printed_keycaps = false;
    let mut perf = PerfStats::new();
    // Input inside engine steps; `bmllm.midstep=off` leaves it to the loop.
    let mut mid = MidStep::new(
        !platform
            .bootargs()
            .is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.midstep=off")),
        (fb_width / 16).clamp(24, 80),
    );
    println!(
        "BMLLM: TUI midstep={}",
        if mid.enabled { "on" } else { "off" }
    );
    // Touch events still in the ring that had their feedback inside a step.
    #[cfg(feature = "panel")]
    let mut ring_seen = 0usize;
    // A console tap that had its feedback inside a step.
    #[cfg(feature = "panel")]
    let mut serial_seen = false;
    // virtio events cannot be looked at without taking them.
    #[cfg(not(feature = "panel"))]
    let mut held = tui::midstep::Held::new(InputOrigin::PhysicalKeyboard);
    let mut pending_input_ns: Option<u64> = None;
    let mut last_ui_ns: Option<u64> = None;
    let mut last_generating = app.is_generating();
    let mut last_bench_status = app.bench_debug_status();
    let mut last_config_epoch = app.reconfig_epoch();
    let mut last_model_epoch = app.model_epoch();
    let mut last_storage_epoch = app.storage_epoch();
    let mut last_hits_epoch = app.hits_epoch();
    let mut last_seen_tokens = app.stats().generated_tokens as u64;
    let mut recorded_tokens_total = 0u64;
    #[cfg(feature = "panel")]
    let mut last_serial_counts = (0u32, 0u32);
    #[cfg(feature = "panel")]
    let mut touch_log = TouchLog::default();
    #[cfg(feature = "panel")]
    let mut stop_tap_ns: Option<u64> = None;
    #[cfg(feature = "panel")]
    let mut last_render_ns = 0u64;
    #[cfg(feature = "alioth")]
    let free_before_web = crate::board::heap::stats().free_bytes;
    #[cfg(feature = "alioth")]
    if let Some(camera) = crate::camera::for_chat(platform.bootargs()) {
        app.set_camera(camera);
    }
    #[cfg(feature = "alioth")]
    let mut web = crate::web::Web::new(platform.bootargs(), &mut app, files.clone());
    #[cfg(feature = "alioth")]
    let mut voice = crate::voice::Voice::new(dtb, platform.bootargs());
    #[cfg(feature = "alioth")]
    let mut station =
        crate::wifi_station::Station::new(platform.bootargs(), &mut app, web.as_mut());
    #[cfg(feature = "alioth")]
    let web_buffers = web
        .is_some()
        .then(|| free_before_web.saturating_sub(crate::board::heap::stats().free_bytes));
    #[cfg(feature = "alioth")]
    let report = |app: &App| {
        if let Some(files) = &files {
            if let Ok(mut files) = files.try_borrow_mut() {
                files.measure();
            }
            let mut given = crate::memory_report::Given {
                ram: platform.info.ram_total_bytes,
                platform: Default::default(),
                weights: app.stats().weight_bytes,
                kv_cache: app.stats().kv_cache_bytes,
                scratch: app.stats().scratch_bytes,
                web_buffers,
            };
            MemorySource::fill_memory(&memory, &mut given.platform);
            crate::memory_report::print(platform.bootargs(), files, &given);
        }
    };
    #[cfg(feature = "alioth")]
    report(&app);
    #[cfg(feature = "panel")]
    let mut prompt_lines = 0u32;
    #[cfg(feature = "alioth")]
    let mut idle_loop = IdleLoop::default();
    #[cfg(feature = "alioth")]
    let mut sample_due_ns = 0u64;
    let has_bootarg = |arg: &str| {
        platform
            .bootargs()
            .is_some_and(|args| args.split_whitespace().any(|a| a == arg))
    };
    let mut load_gaps: Option<Box<flight_recorder::Recorder>> = None;
    let mut heat = HeatTracker::default();
    // The longest turn since the health answer was last made, and when that is
    // next due.
    #[cfg(feature = "alioth")]
    let (mut turn_max_ns, mut last_turn_ns, mut health_due_ns) = (0u64, None::<u64>, 0u64);
    let mut idle = IdleGate::new(cfg!(feature = "panel") && !has_bootarg("bmllm.idle=off"));
    #[cfg(feature = "alioth")]
    if idle.enabled() {
        platform_alioth::platform::enable_brief_waits();
    }
    #[cfg(feature = "alioth")]
    let mut usb_events_seen = 0u64;
    let mut ending: Option<(SystemRequest, Ending)> = None;
    let mut screen_level = app.screen_level();
    #[cfg(feature = "apps")]
    let apps =
        has_bootarg("bmllm.apps=on").then(|| crate::apps::launcher(Box::new(RawStoreHost { dtb })));
    #[cfg(not(feature = "apps"))]
    let apps = None;
    let mut guest = crate::guest::Host::new(&mut app, apps, has_bootarg("bmllm.apps_trace=on"));
    println!(
        "BMLLM: TUI POWER idle={}",
        if idle.enabled() { "on" } else { "off" }
    );
    #[cfg(feature = "tune")]
    let mut tune =
        crate::tune::Tune::new(platform.bootargs(), info, &mut app, platform.clock.now_ns());
    #[cfg(feature = "ipad-mini4")]
    let mut battery_due_ns = 0u64;
    loop {
        let now = platform.clock.now_ns();
        // It takes the gauge a twentieth of a second to answer.
        #[cfg(feature = "ipad-mini4")]
        if now >= battery_due_ns && !app.is_working() {
            battery_due_ns = now + 60_000_000_000;
            crate::board::gauge::refresh();
            app.set_battery(crate::board::gauge::level().map(|b| (b.percent, b.milliamps > 0)));
        }
        #[cfg(feature = "alioth")]
        {
            platform_alioth::failsafe::served(flight_recorder::Service::MainLoop);
            platform_alioth::failsafe::turned();
            if now >= sample_due_ns {
                sample_due_ns = now + 1_000_000_000;
                record_sample(platform);
                platform_alioth::spmi::poll();
            }
            platform_alioth::spmi::buttons::poll(&mut |button| {
                use platform_alioth::spmi::buttons::Button;
                app.wake_screen(now);
                if let Some(voice) = voice.as_mut().filter(|_| button != Button::Power) {
                    voice.press(&mut app, button == Button::VolumeUp);
                }
                if button == Button::VolumeDown {
                    app.on_action(UiAction::Cancel);
                }
            });
        }
        #[cfg(feature = "alioth")]
        idle_loop.turn(
            now,
            app.is_generating() || last_bench_status.starts_with("running"),
        );
        match (&load_gaps, app.is_loading()) {
            (None, true) => {
                let gaps = Box::new(flight_recorder::Recorder::new());
                gaps.start();
                gaps.served(flight_recorder::Service::MainLoop, now / 1_000);
                load_gaps = Some(gaps);
            }
            (Some(gaps), loading) => {
                gaps.served(flight_recorder::Service::MainLoop, now / 1_000);
                if !loading {
                    let longest = gaps
                        .gap_us(flight_recorder::Service::MainLoop, now / 1_000)
                        .map_or(0, |(longest, _)| longest);
                    println!("BMLLM: TUI MODEL load_longest_turn_ms={}", longest / 1_000);
                    load_gaps = None;
                }
            }
            (None, false) => {}
        }
        // A benchmark's turn may be a whole run.
        #[cfg(feature = "alioth")]
        let _long = last_bench_status
            .starts_with("running")
            .then(platform_alioth::failsafe::long_step);
        guard.prepare(&mut app, now);
        if let Some(state) = heat.update(guard.temp_mc, guard.guard.policy().max_millicelsius) {
            println!(
                "BMLLM: TUI HEAT state=\"{}\" temp_mc={:?}",
                state.name(),
                guard.temp_mc
            );
            app.set_heat(state);
            #[cfg(feature = "alioth")]
            platform_alioth::failsafe::note(flight_recorder::Kind::Heat, state as u32);
        }
        #[cfg(feature = "alioth")]
        {
            if let Some(last) = last_turn_ns.replace(now) {
                turn_max_ns = turn_max_ns.max(now.saturating_sub(last));
            }
            if let Some(web) = web.as_mut().filter(|_| now >= health_due_ns) {
                health_due_ns = now + 1_000_000_000;
                let temp = guard
                    .temp_mc
                    .map_or_else(|| String::from("null"), |t| format!("{t}"));
                let stats = app.stats();
                let rate = stats
                    .decode_tok_s
                    .map_or_else(|| String::from("null"), |r| format!("{r:.2}"));
                web.set_health(format!(
                    "{{\"up_ms\":{},\"temp_mc\":{temp},\"heat\":\"{}\",\"turn_max_ms\":{},\"generating\":{},\"tokens\":{},\"decode_tok_s\":{rate}}}",
                    now / 1_000_000,
                    heat.state().name(),
                    turn_max_ns / 1_000_000,
                    app.is_generating(),
                    stats.generated_tokens
                ));
                turn_max_ns = 0;
            }
        }
        // Poll every backend once per loop iteration: one engine step (one
        // decode token, or one 32-token prefill chunk) runs between polls, so
        // Cancel is seen within a step, never after a whole turn.
        let gen_before_input = app.is_generating();
        let mut inp = LoopInput::default();
        if gen_before_input || last_bench_status.starts_with("running") {
            mid.read_at(now);
        } else {
            mid.idle();
        }
        #[cfg(feature = "panel")]
        {
            // A tap is two events.
            inp.marked = if core::mem::take(&mut serial_seen) {
                2
            } else {
                0
            };
            inp.pump(&mut serial, &mut router, &mut app, now);
            // Drain what the tick sampled. Redraw between taps, so that each
            // one meets the controls that are on the screen after the last.
            inp.marked = core::mem::take(&mut ring_seen);
            inp.pump(touch.as_mut(), &mut router, &mut app, now);
            // A finger that keeps moving fills the queue as fast as a slow
            // redraw empties it: the rest waits for the next turn, so that the
            // console and the guard get theirs.
            for _ in 0..MAX_TAPS_PER_TURN {
                if !crate::board::touch::pending() {
                    break;
                }
                render_marked(&mut app, &mut fb, &mut mid, now);
                inp.pump(touch.as_mut(), &mut router, &mut app, now);
            }
            touch_log.print(now, router.taps());
            let mut say = |line: &str| println!("BMLLM: TUI {line}");
            while let Some(_talk) = serial.take_voice() {
                #[cfg(feature = "alioth")]
                if let Some(voice) = voice.as_mut() {
                    voice.press(&mut app, _talk);
                }
            }
            while let Some(command) = serial.take_transfer() {
                transfer.handle(command, &mut app, &mut say);
            }
            transfer.pump(&mut say);
            let counts = (serial.accepted(), serial.rejected());
            if counts != last_serial_counts {
                last_serial_counts = counts;
                if let Some((line, why)) = serial.take_error() {
                    // A password half typed must not come back to the console.
                    let line = if app.typing_secret() {
                        "<hidden>".into()
                    } else {
                        line
                    };
                    println!(
                        "BMLLM: TUI serial-input REJECT reason={} line={:?}",
                        why.as_str(),
                        line
                    );
                }
                println!(
                    "BMLLM: TUI serial-input accepted={} rejected={}",
                    counts.0, counts.1
                );
            }
        }
        #[cfg(not(feature = "panel"))]
        {
            inp.marked = held.len();
            inp.pump(&mut held, &mut router, &mut app, now);
            for dev in devices.iter_mut().flatten() {
                inp.pump(dev, &mut router, &mut app, now);
            }
        }
        perf.event_queue_max = perf.event_queue_max.max(inp.items);
        if let Some(t) = inp.first_ns {
            if pending_input_ns.is_none() {
                pending_input_ns = Some(t);
            }
        }
        // A restart: stop, save, give files on their way a moment, and go. A
        // second request does not wait.
        let asked_now = inp.system.or_else(|| app.take_system_request());
        if let Some(req) = asked_now.filter(|_| ending.is_none()) {
            app.prepare_end();
            ending = Some((req, Ending::new(now)));
        }
        if let Some((req, end)) = ending {
            #[cfg(feature = "alioth")]
            if let Some(voice) = voice.as_mut() {
                voice.shutdown(&mut app);
            }
            #[cfg(feature = "alioth")]
            let moving = transfer.is_sending() || web.as_ref().is_some_and(|w| w.transferring());
            #[cfg(feature = "ipad-mini4")]
            let moving = transfer.is_sending();
            #[cfg(not(feature = "panel"))]
            let moving = false;
            let again = asked_now.is_some() && !end.began_at(now);
            if end.step(now, moving, again) == EndStep::Finish {
                #[cfg(feature = "alioth")]
                if let Some(station) = &mut station {
                    station.off();
                }
                render_marked(&mut app, &mut fb, &mut mid, now);
                handle_system_request(platform, req);
                ending = None;
                app.end_failed("restart is not available here");
            }
        }
        router.tick(&mut app, now);
        if gen_before_input && !app.is_generating() {
            #[cfg(feature = "panel")]
            println!("BMLLM: TUI CHAT interrupted by input");
            // From the release of the Stop tap to the engine being idle.
            #[cfg(feature = "panel")]
            if inp.items > 0 && router.last_tap_ns() > 0 {
                let idle = platform.clock.now_ns();
                println!(
                    "BMLLM: TUI TOUCH stop_delay_ms={}",
                    idle.saturating_sub(router.last_tap_ns()) / 1_000_000
                );
            }
            if let Some(t0) = inp.first_ns {
                perf.stop_latency_ns = Some(platform.clock.now_ns().saturating_sub(t0));
            }
        }
        // The next engine step can take half a second and more: what the input
        // changed is drawn before it.
        if inp.items > 0 && app.is_generating() {
            render_marked(&mut app, &mut fb, &mut mid, now);
            let presents = app.last_present_count();
            perf.present_calls += presents as u64;
            if presents > 0 {
                if let Some(t0) = pending_input_ns.take() {
                    perf.record_input(platform.clock.now_ns().saturating_sub(t0));
                }
            }
            // A finger or key not seen inside a step: the step that starts
            // now would hide that it was.
            if let Some((x, y, sample)) = inp.fresh.filter(|_| mid.enabled) {
                let accent = app.theme().accent;
                mid.marks
                    .place(&mut fb, x.min(fb_width), y.min(fb_height), accent, now);
                mid.drawn(now, sample, platform.clock.now_ns());
            } else if let Some((_, _, sample)) = inp.fresh {
                if presents > 0 {
                    mid.drawn(now, sample, platform.clock.now_ns());
                }
            }
        }
        // A console line seen inside the step that stops the reply.
        #[cfg(not(feature = "panel"))]
        let early_stop = false;
        #[cfg(feature = "panel")]
        let mut early_stop = false;
        #[cfg(feature = "panel")]
        let step_start = platform.clock.now_ns();
        #[cfg(feature = "panel")]
        let prompt_before = (app.is_generating() && app.stats().decode_tok_s.is_none())
            .then(|| app.stats().context_used);
        // Between layers of a long step the guard is polled as in infer mode,
        // and a tap on Stop that is still queued abandons the step; the tap
        // itself is dispatched by the next drain.
        #[cfg(feature = "alioth-gpu-infer")]
        let was_computing = app.is_generating();
        let accent = app.theme().accent;
        let clock = platform.clock;
        app.tick_gated(
            now,
            &mut guard,
            |guard, app| {
                guard.before_step(app, now);
                // The prime core's clock: the main program runs on it.
                #[cfg(feature = "alioth")]
                app.set_engine_clock_mhz(crate::board::cpufreq::cluster_clocks()[2].1);
            },
            &mut |guard, stop| {
                if !guard.between_layers() {
                    return StepSignal::Abort;
                }
                // A long step that moves is not a stalled loop.
                #[cfg(feature = "alioth")]
                platform_alioth::failsafe::turned();
                let start = clock.now_ns();
                if mid.due(start) {
                    // A short turn for input: read, mark, leave for the loop.
                    #[cfg(feature = "panel")]
                    {
                        while let Some(event) = crate::board::touch::peek(ring_seen) {
                            ring_seen += 1;
                            let event = tui::inset::inset_event(event, insets, fb_width, fb_height);
                            if let platform_api::InputEvent::Touch {
                                phase: platform_api::TouchPhase::Down,
                                x,
                                y,
                                t_ns,
                                ..
                            } = event
                            {
                                mid.marks.place(&mut fb, x, y, accent, start);
                                mid.drawn(start, Some(t_ns), clock.now_ns());
                            }
                        }
                        match serial.poll_early() {
                            Some(EarlyLine::Tap { x, y }) => {
                                mid.marks.place(&mut fb, x, y, accent, start);
                                mid.drawn(start, None, clock.now_ns());
                                serial_seen = true;
                                if stop.is_some_and(|r| {
                                    x.wrapping_sub(r.x) < r.w && y.wrapping_sub(r.y) < r.h
                                }) {
                                    stop_tap_ns = Some(start);
                                    early_stop = true;
                                }
                            }
                            Some(EarlyLine::Cancel) => early_stop = true,
                            None => {}
                        }
                        #[cfg(feature = "alioth")]
                        if let Some(web) = &mut web {
                            web.poll(start);
                            early_stop |= web.stop_asked();
                        }
                        #[cfg(feature = "alioth")]
                        if let Some(station) = &mut station {
                            station.poll(start);
                        }
                    }
                    #[cfg(not(feature = "panel"))]
                    {
                        let before = held.len();
                        for dev in devices.iter_mut().flatten() {
                            dev.poll(start, &mut |item| {
                                if let InputItem::Event(event) = item {
                                    held.push(event);
                                }
                            });
                        }
                        for i in before..held.len() {
                            let at = match held.get(i) {
                                Some(InputEvent::Touch {
                                    phase: platform_api::TouchPhase::Down,
                                    x,
                                    y,
                                    ..
                                }) => (x, y),
                                Some(InputEvent::Key { pressed: true, .. }) => {
                                    (fb_width / 2, fb_height)
                                }
                                _ => continue,
                            };
                            mid.marks.place(&mut fb, at.0, at.1, accent, start);
                            mid.drawn(start, None, clock.now_ns());
                        }
                    }
                    mid.polled(start, clock.now_ns());
                }
                #[cfg(feature = "alioth")]
                if let Some(voice) = voice.as_mut() {
                    voice.between();
                    // Otherwise the presses are the main loop's, as always.
                    if voice.busy() {
                        platform_alioth::spmi::buttons::poll(&mut |button| {
                            use platform_alioth::spmi::buttons::Button;
                            if button != Button::Power {
                                early_stop |= voice.interrupt(button == Button::VolumeUp);
                            }
                        });
                    }
                }
                if early_stop {
                    return StepSignal::Stop;
                }
                #[cfg(not(feature = "panel"))]
                if stop.is_some_and(|r| router.queued_tap_in(r, held.events()).is_some()) {
                    return StepSignal::Stop;
                }
                #[cfg(feature = "panel")]
                if let Some(rect) = stop {
                    let events = (0..)
                        .map_while(crate::board::touch::peek)
                        .map(|e| tui::inset::inset_event(e, insets, fb_width, fb_height));
                    let tap = router.queued_tap_in(rect, events);
                    if tap.is_some() {
                        stop_tap_ns = tap;
                    }
                    if tap.is_some() {
                        return StepSignal::Stop;
                    }
                }
                StepSignal::Go
            },
        );
        #[cfg(feature = "panel")]
        let step_ns = platform.clock.now_ns().saturating_sub(step_start);
        // A Stop that ended the step: its delay, from the release to idle.
        #[cfg(feature = "panel")]
        if let Some(tap_ns) = stop_tap_ns.take() {
            if !app.is_generating() {
                println!(
                    "BMLLM: TUI TOUCH stop_delay_ms={}",
                    platform.clock.now_ns().saturating_sub(tap_ns) / 1_000_000
                );
            }
        }
        // Where the time before the first token goes, a few lines per turn.
        #[cfg(feature = "panel")]
        match prompt_before {
            // Not the tick that only left room to draw the progress line.
            Some(before)
                if prompt_lines < 16
                    && (step_ns >= 1_000_000 || app.stats().context_used > before) =>
            {
                prompt_lines += 1;
                println!(
                    "BMLLM: TUI PREFILL tokens={} step_ms={} prev_render_ms={}",
                    app.stats().context_used.saturating_sub(before),
                    step_ns / 1_000_000,
                    last_render_ns / 1_000_000
                );
            }
            Some(_) => {}
            None => prompt_lines = 0,
        }
        guard.after_step(&mut app, platform.clock.now_ns());
        #[cfg(feature = "alioth")]
        if let Some(files) = &files {
            files.borrow_mut().poll(clock.now_ns() / 1_000_000);
        }
        #[cfg(feature = "alioth")]
        if let Some(web) = &mut web {
            web.serve(&mut app, &|| clock.now_ns());
        }
        #[cfg(feature = "alioth")]
        if let Some(station) = &mut station {
            station.turn(&mut app, web.as_mut(), clock.now_ns());
        }
        #[cfg(feature = "alioth")]
        if let Some(voice) = voice.as_mut() {
            voice.turn(&mut app);
        }
        // A step the GPU failed ends the reply; the loop, and input, go on.
        #[cfg(feature = "alioth-gpu-infer")]
        if was_computing && !app.is_generating() {
            #[cfg(feature = "alioth-gpu-infer")]
            crate::gpu_mode::print_trace();
            // Not by the backend's name: a GPU that is off gives the CPU's.
            if let Some(why) = crate::gpu_mode::fault_in_use() {
                println!(
                    "BMLLM: TUI GPU fault hung={} why={}",
                    crate::gpu_mode::hung(),
                    why
                );
                app.note_reply_end(if crate::gpu_mode::hung() {
                    "(the GPU hung; the phone is resetting)"
                } else {
                    "(reply stopped by a GPU fault; send again to retry)"
                });
            }
        }
        // UI update gap while generating: prefill phase is before the first
        // measured decode rate, decode phase afterwards.
        let ui_ns = platform.clock.now_ns();
        let generating_before_render = app.is_generating();
        if generating_before_render {
            if let Some(prev) = last_ui_ns {
                let gap = ui_ns.saturating_sub(prev);
                if app.stats().decode_tok_s.is_none() {
                    perf.prefill_max_gap_ns = perf.prefill_max_gap_ns.max(gap);
                } else {
                    // Where a long decode iteration went: the engine step, the
                    // previous redraw, or the rest (mostly console output).
                    #[cfg(feature = "panel")]
                    if gap > perf.decode_max_gap_ns && gap > 1_000_000_000 {
                        println!(
                            "BMLLM: TUI SLOW decode_gap_ms={} step_ms={} last_render_ms={}",
                            gap / 1_000_000,
                            step_ns / 1_000_000,
                            last_render_ns / 1_000_000
                        );
                    }
                    perf.decode_max_gap_ns = perf.decode_max_gap_ns.max(gap);
                }
            }
        }
        last_ui_ns = Some(ui_ns);
        let render_start = platform.clock.now_ns();
        #[cfg(feature = "tune")]
        if let Some(tune) = &mut tune {
            tune.command(&mut app);
        }
        guest.turn(
            &mut app,
            &mut router,
            &mut mid,
            &mut fb,
            render_start,
            guard.temp_mc,
        );
        render_marked(&mut app, &mut fb, &mut mid, render_start);
        #[cfg(feature = "alioth")]
        platform_alioth::failsafe::served(flight_recorder::Service::Display);
        let render_end = platform.clock.now_ns();
        let render_ns = render_end.saturating_sub(render_start);
        #[cfg(feature = "panel")]
        {
            last_render_ns = render_ns;
        }
        perf.render_calls += 1;
        perf.render_ns_total = perf.render_ns_total.saturating_add(render_ns);
        let presents = app.last_present_count();
        #[cfg(feature = "panel")]
        if serial.take_status_request() {
            #[cfg(feature = "alioth")]
            {
                record_sample(platform);
                platform_alioth::failsafe::report();
            }
            println!(
                "BMLLM: TUI STATUS screen={} width={} height={} model={:?}",
                app.screen().as_str(),
                fb_width,
                fb_height,
                app.model_display_name()
            );
            if let Some((rect, prompt, history, scroll)) = app.debug_chat_view() {
                println!(
                    "BMLLM: TUI VIEW {} {} {} {} {} {} {}",
                    rect.x, rect.y, rect.w, rect.h, prompt, history, scroll
                );
            }
            for line in app.debug_hit_lines() {
                println!("BMLLM: TUI {}", line);
            }
            for cap in app.keycaps() {
                println!(
                    "BMLLM: TUI KEYCAP {} {} {} {} {}",
                    cap.label, cap.rect.x, cap.rect.y, cap.rect.w, cap.rect.h
                );
            }
            println!(
                "BMLLM: TUI LATENCY reason=status backend={} {}",
                app.backend_name(),
                mid.report()
            );
            #[cfg(feature = "alioth")]
            if let Some(web) = &web {
                web.print_address();
            }
            #[cfg(feature = "alioth")]
            report(&app);
            let (waits, waited_ns) = idle.totals();
            println!(
                "BMLLM: TUI POWER idle={} waits={} waited_ms={} up_ms={} screen={}",
                if idle.enabled() { "on" } else { "off" },
                waits,
                waited_ns / 1_000_000,
                now / 1_000_000,
                app.screen_level().as_str()
            );
            println!("BMLLM: TUI STATUS END");
        }
        perf.present_calls += presents as u64;
        let cur_tokens = app.stats().generated_tokens as u64;
        if cur_tokens > last_seen_tokens {
            let delta = cur_tokens - last_seen_tokens;
            perf.gen_tokens += delta;
            recorded_tokens_total += delta;
        }
        last_seen_tokens = cur_tokens;
        let generating_after_render = app.is_generating();
        if generating_before_render || generating_after_render {
            perf.gen_render_calls += 1;
            perf.gen_render_ns = perf.gen_render_ns.saturating_add(render_ns);
            perf.gen_render_max_ns = perf.gen_render_max_ns.max(render_ns);
        }
        if presents > 0 {
            if let Some(t0) = pending_input_ns.take() {
                perf.record_input(render_end.saturating_sub(t0));
                if !generating_before_render {
                    let sample = inp.fresh.and_then(|(_, _, sample)| sample);
                    mid.drawn(t0, sample, render_end);
                }
            }
        } else {
            pending_input_ns = None;
        }
        let screen = app.screen();
        let screen_changed = screen != last_screen;
        if screen_changed {
            println!("BMLLM: TUI screen={}", screen.as_str());
            last_screen = screen;
        }
        if screen_changed || app.hits_epoch() != last_hits_epoch {
            for line in app.debug_hit_lines() {
                println!("BMLLM: TUI {}", line);
            }
            last_hits_epoch = app.hits_epoch();
        }
        if screen == Screen::Chat && !printed_keycaps && !app.keycaps().is_empty() {
            for cap in app.keycaps() {
                println!(
                    "BMLLM: TUI KEYCAP {} {} {} {} {}",
                    cap.label, cap.rect.x, cap.rect.y, cap.rect.w, cap.rect.h
                );
            }
            printed_keycaps = true;
        }
        let stats = app.stats();
        if stats.generated_tokens != last_tokens {
            last_tokens = stats.generated_tokens;
            println!(
                "BMLLM: TUI tokens={} screen={} ttft_ms={:?} decode_tok_s={:?}",
                last_tokens,
                screen.as_str(),
                stats.ttft_ms,
                stats.decode_tok_s
            );
        }
        let generating_now = app.is_generating();
        if last_generating && !generating_now {
            println!(
                "BMLLM: TUI CHAT state=idle ctx={} tokens={}",
                stats.context_used, stats.generated_tokens
            );
            perf.print_line("generation_end", recorded_tokens_total, stats.context_used);
            perf.reset_generation();
            println!("BMLLM: TUI LATENCY reason=generation_end {}", mid.report());
        } else if !last_generating && generating_now {
            mid.clear_counters();
            println!(
                "BMLLM: TUI CHAT state=generating ctx={} tokens={}",
                stats.context_used, stats.generated_tokens
            );
        }
        last_generating = generating_now;
        let bench_status = app.bench_debug_status();
        if bench_status != last_bench_status {
            println!("BMLLM: TUI BENCH {}", bench_status);
            if bench_status.contains("OutOfMemoryBudget") {
                let mut blocks = [0u64; 16];
                let n = crate::board::heap::free_blocks(&mut blocks);
                println!("BMLLM: TUI BENCH free blocks {:?}", &blocks[..n]);
            }
            if bench_status.starts_with("running") && !last_bench_status.starts_with("running") {
                mid.clear_counters();
            }
            if bench_status.starts_with("finished")
                || bench_status.starts_with("failed")
                || bench_status.starts_with("cancelled")
            {
                perf.print_line("benchmark_end", recorded_tokens_total, stats.context_used);
                perf.reset_generation();
                println!("BMLLM: TUI LATENCY reason=benchmark_end {}", mid.report());
            }
            last_bench_status = bench_status;
        }
        let config_epoch = app.reconfig_epoch();
        if config_epoch != last_config_epoch {
            println!("BMLLM: TUI CONFIG {}", app.reconfig_debug_status());
            last_config_epoch = config_epoch;
        }
        let model_epoch = app.model_epoch();
        if model_epoch != last_model_epoch {
            println!("BMLLM: TUI MODEL {}", app.model_debug_status());
            last_model_epoch = model_epoch;
        }
        let storage_epoch = app.storage_epoch();
        if storage_epoch != last_storage_epoch {
            println!("BMLLM: TUI STORAGE {}", app.storage_debug_status());
            last_storage_epoch = storage_epoch;
        }
        if app.screen_level() != screen_level {
            screen_level = app.screen_level();
            println!("BMLLM: TUI POWER screen={}", screen_level.as_str());
            #[cfg(feature = "ipad-mini4")]
            crate::board::backlight::set(match screen_level {
                tui::power::ScreenLevel::Normal => 100,
                tui::power::ScreenLevel::Dim => 30,
                tui::power::ScreenLevel::Blank => 0,
            });
        }
        // Nothing computes, moves or has come in: wait a few milliseconds. The
        // timer tick on core 0 serves the watchdog, USB and touch as before.
        #[cfg(feature = "alioth")]
        let traffic = {
            // Also what the tick itself took from the computer.
            let events = crate::board::usb::stats().map_or(0, |s| s.0);
            let moved = core::mem::replace(&mut usb_events_seen, events) != events;
            moved
                || crate::board::touch::pending()
                || transfer.is_sending()
                || web.as_ref().is_some_and(|w| w.transferring())
        };
        #[cfg(feature = "ipad-mini4")]
        let traffic = crate::board::touch::pending() || transfer.is_sending();
        #[cfg(not(feature = "panel"))]
        let traffic = false;
        let busy =
            traffic || inp.items > 0 || ending.is_some() || app.is_working() || guest.is_busy();
        #[cfg(feature = "tune")]
        if let Some(tune) = &mut tune {
            // Not every USB event: the console's own lines are some too.
            let now_ns = platform.clock.now_ns();
            #[cfg(feature = "alioth")]
            let traffic = {
                let events = crate::board::usb::stats().map_or(0, |s| s.0);
                tune.flows(now_ns, events)
                    || crate::board::touch::pending()
                    || transfer.is_sending()
                    || web.as_ref().is_some_and(|w| w.transferring())
            };
            let busy =
                traffic || inp.items > 0 || ending.is_some() || app.is_working() || guest.is_busy();
            #[cfg(feature = "alioth")]
            let busy = busy || voice.as_ref().is_some_and(|v| v.busy());
            let turn = crate::tune::Turn {
                now_ns,
                busy,
                downloading: traffic,
                temp_mc: guard.temp_mc,
                stop_mc: guard.guard.policy().max_millicelsius,
            };
            tune.turn(&mut app, &turn, &platform.clock);
        }
        if idle.turn(platform.clock.now_ns(), busy) {
            #[cfg(feature = "alioth")]
            {
                let from = platform.clock.now_ns();
                platform_alioth::platform::wait_briefly();
                let waited = platform.clock.now_ns().saturating_sub(from);
                idle.waited(waited);
                flight_recorder::RECORDER.idled(waited / 1_000);
            }
            #[cfg(feature = "ipad-mini4")]
            {
                let from = platform.clock.now_ns();
                platform.rest();
                idle.waited(platform.clock.now_ns().saturating_sub(from));
            }
        } else {
            core::hint::spin_loop();
        }
    }
}

/// USB CDC-ACM console as the diagnostic byte source.
#[cfg(feature = "panel")]
struct UsbBytes;

#[cfg(feature = "panel")]
impl ByteSource for UsbBytes {
    fn read_byte(&mut self) -> Option<u8> {
        crate::board::read_byte()
    }
}

/// The temperature and the heap, for the flight record.
#[cfg(feature = "alioth")]
fn record_sample(platform: &KernelPlatform) {
    use flight_recorder::RECORDER;
    if let Some(mc) = platform.thermal.and_then(|t| t.read_millicelsius()) {
        platform_alioth::failsafe::served(flight_recorder::Service::Thermal);
        RECORDER.temperature_mc(mc);
    }
    let heap = crate::board::heap::stats();
    RECORDER.heap(
        heap.total_bytes.saturating_sub(heap.free_bytes) as u64,
        heap.largest_free_block as u64,
    );
}

/// Says in the log when the interface is slow while nothing is computed, and
/// where the time went.
#[cfg(feature = "alioth")]
#[derive(Default)]
struct IdleLoop {
    last_ns: Option<u64>,
    max_ns: u64,
    slow: u32,
    since_ns: u64,
}

#[cfg(feature = "alioth")]
impl IdleLoop {
    const SLOW_NS: u64 = 50_000_000;
    const EVERY_NS: u64 = 2_000_000_000;

    fn turn(&mut self, now: u64, computing: bool) {
        if let Some(last) = self.last_ns {
            let took = now.saturating_sub(last);
            if took > Self::SLOW_NS {
                self.slow += 1;
                self.max_ns = self.max_ns.max(took);
            }
        }
        self.last_ns = (!computing).then_some(now);
        if now.saturating_sub(self.since_ns) < Self::EVERY_NS {
            return;
        }
        let (tick_max, tick_total) = crate::board::take_tick_us();
        let (waited, repairs, lost) = crate::board::usb::take_link_state();
        if self.slow > 0 {
            println!(
                "BMLLM: TUI SLOW LOOP n={} max_ms={} of_ms={} tick_max_us={} tick_total_us={} usb_wait_us={} usb_repairs={} usb_lost={}",
                self.slow,
                self.max_ns / 1_000_000,
                now.saturating_sub(self.since_ns) / 1_000_000,
                tick_max,
                tick_total,
                waited,
                repairs,
                lost
            );
        }
        (self.slow, self.max_ns, self.since_ns) = (0, 0, now);
    }
}

/// Touch counters for the log: printed when they change, at most every 5 s.
#[cfg(feature = "panel")]
#[derive(Default)]
struct TouchLog {
    last: (crate::board::touch::Counts, u64),
    next_ns: u64,
}

#[cfg(feature = "panel")]
impl TouchLog {
    fn print(&mut self, now: u64, taps: u64) {
        let c = crate::board::touch::counts();
        // The longest read alone changing is not worth a line.
        let mut same = c;
        same.longest_read_us = self.last.0.longest_read_us;
        if now < self.next_ns || (same, taps) == self.last {
            return;
        }
        self.next_ns = now.saturating_add(5_000_000_000);
        self.last = (c, taps);
        println!(
            "BMLLM: TUI TOUCH down={} up={} taps={} ring_drop_moves={} ring_lost_edges={} read_errors={} read_max_us={}",
            c.downs, c.ups, taps, c.dropped_moves, c.lost_edges, c.read_errors, c.longest_read_us
        );
    }
}

/// QEMU virtio-input device as an input backend. Keys are physical-keyboard
/// origin (they hide the soft keyboard); the tablet's touches are unaffected.
#[cfg(not(feature = "panel"))]
struct VirtioBackend(VirtioInput<'static>);

#[cfg(not(feature = "panel"))]
impl InputBackend for VirtioBackend {
    fn name(&self) -> &'static str {
        "virtio-input"
    }
    fn origin(&self) -> InputOrigin {
        InputOrigin::PhysicalKeyboard
    }
    fn poll(&mut self, now_ns: u64, sink: &mut dyn FnMut(InputItem)) {
        let _ = self.0.poll(now_ns, &mut |event: InputEvent| {
            sink(InputItem::Event(event))
        });
    }
}

/// Where and when `item` is a finger coming down or a key press. A key has no
/// place: it is marked at the bottom of the screen.
fn press_of(item: tui::input::InputItem, origin: InputOrigin) -> Option<(u32, u32, Option<u64>)> {
    match item {
        tui::input::InputItem::Event(platform_api::InputEvent::Touch {
            phase: platform_api::TouchPhase::Down,
            x,
            y,
            t_ns,
            ..
        }) => Some((x, y, (origin == InputOrigin::Touchscreen).then_some(t_ns))),
        tui::input::InputItem::Event(platform_api::InputEvent::Key { pressed: true, .. }) => {
            Some((u32::MAX, u32::MAX, None))
        }
        _ => None,
    }
}

/// Renders, with the marks of input read inside a step kept on top.
fn render_marked(
    app: &mut App,
    fb: &mut dyn platform_api::Framebuffer,
    mid: &mut MidStep,
    now: u64,
) {
    if mid.is_covered() {
        return;
    }
    if mid.marks.is_empty() {
        app.render(fb);
    } else {
        mid.marks.lift(fb);
        app.render(fb);
        mid.marks.put(fb, now);
    }
}

/// Queued taps handled, each with its own redraw, before the rest of the loop.
#[cfg(feature = "panel")]
const MAX_TAPS_PER_TURN: usize = 4;

/// Per-iteration input bookkeeping.
#[derive(Default)]
struct LoopInput {
    items: usize,
    first_ns: Option<u64>,
    /// How many of the next events had their feedback inside a step.
    marked: usize,
    /// The last new finger or key press: where to mark it, and the time the
    /// touch driver stamped it.
    fresh: Option<(u32, u32, Option<u64>)>,
    system: Option<SystemRequest>,
}

impl LoopInput {
    fn pump(
        &mut self,
        backend: &mut dyn InputBackend,
        router: &mut InputRouter,
        app: &mut App,
        now: u64,
    ) {
        let origin = backend.origin();
        let (items, first, system) = (&mut self.items, &mut self.first_ns, &mut self.system);
        let (marked, fresh) = (&mut self.marked, &mut self.fresh);
        backend.poll(now, &mut |item| {
            *items += 1;
            if *marked > 0 {
                *marked -= 1;
            } else if let Some(at) = press_of(item, origin) {
                *fresh = Some(at);
            }
            if first.is_none() {
                *first = Some(now);
            }
            if let Some(req) = router.dispatch(app, origin, item, now) {
                *system = Some(req);
            }
        });
    }
}

/// Carries out a platform request. alioth: PSCI SYSTEM_RESET through the
/// existing `serial_command` path (no new register writes); QEMU has no
/// reboot target so the request is logged and ignored.
fn handle_system_request(platform: &KernelPlatform, req: SystemRequest) {
    let name = match req {
        SystemRequest::Reboot => "reboot",
        SystemRequest::RebootBootloader => "reboot bootloader",
        SystemRequest::PowerOff => "power off",
    };
    println!("BMLLM: TUI system request: {}", name);
    #[cfg(feature = "alioth")]
    {
        if req == SystemRequest::PowerOff {
            platform.power_off();
        }
        let _ = platform.serial_command(name);
    }
    #[cfg(feature = "ipad-mini4")]
    {
        // Everything ran from memory: a restart brings iPadOS back.
        let _ = platform;
        crate::board::watchdog::restart();
    }
    #[cfg(not(feature = "panel"))]
    {
        let _ = platform;
        println!("BMLLM: TUI system request ignored (no reboot target on QEMU)");
    }
}

/// Thermal admission and cancellation at chat step boundaries, backed by the
/// shared fail-closed `ThermalGuard`.
struct GenGuard {
    guard: ThermalGuard<'static>,
    sensor: Option<&'static dyn ThermalSensor>,
    last_end_ns: Option<u64>,
    next_sample_ns: u64,
    temp_mc: Option<i32>,
    hot: bool,
    stopped_warning: bool,
    /// The "Slowing down to cool" banner is up.
    braking: bool,
}

impl GenGuard {
    fn new(
        mut policy: ThermalPolicy,
        sensor: Option<&'static dyn ThermalSensor>,
        clock: &'static dyn Clock,
    ) -> Self {
        // Fixed pacing is a live UI setting. Keep the guard's fault/emergency
        // state across changes and let the app compute the visible delay
        // from its configurable pacing interval; the guard still requires a
        // fresh cool reading before admitting the next turn.
        policy.cool_down_ns = 0;
        let guard = ThermalGuard::new(policy, sensor, clock);
        Self {
            guard,
            sensor,
            last_end_ns: None,
            next_sample_ns: 0,
            temp_mc: None,
            hot: false,
            stopped_warning: false,
            braking: false,
        }
    }

    fn sample(&self) -> Result<i32, SensorError> {
        match self.sensor.and_then(ThermalSensor::read_millicelsius) {
            Some(t) => {
                #[cfg(feature = "alioth")]
                {
                    platform_alioth::failsafe::served(flight_recorder::Service::Thermal);
                    flight_recorder::RECORDER.temperature_mc(t);
                }
                Ok(t)
            }
            None => Err(SensorError::Unavailable),
        }
    }

    fn prepare(&mut self, app: &mut App, now: u64) {
        let policy = self.guard.policy();
        if now >= self.next_sample_ns {
            self.next_sample_ns = now.saturating_add(policy.poll_interval_ns);
            self.temp_mc = self.sensor.and_then(ThermalSensor::read_millicelsius);
            let warn_at = policy.max_millicelsius - 5_000;
            let hot = self.temp_mc.is_some_and(|t| {
                let margin = if self.hot { 2_000 } else { 0 };
                t >= warn_at - margin
            });
            if self.hot != hot {
                self.hot = hot;
                if !self.stopped_warning {
                    self.show_hot_warning(app);
                }
            }
        }
        self.update_cooldown(app, now);
    }

    fn update_cooldown(&self, app: &mut App, now: u64) {
        let pacing = self.last_end_ns.map_or(0, |end| {
            app.pacing_interval_ns()
                .saturating_sub(now.saturating_sub(end))
        });
        // As the console's chat. A stop is remembered until the next run.
        let pacing = benchmark::thermal_guard::chat_pause_ns(
            pacing,
            self.stopped_warning,
            self.temp_mc,
            // The guard reads the sensor again and must not find it warmer.
            crate::thermal::CHAT_RESUME_BELOW_MC - 1_000,
        );
        let cooldown = self.guard.cooldown_remaining_ns(now);
        app.set_thermal_cooldown_at(now, pacing.max(cooldown));
    }

    fn before_step(&mut self, app: &mut App, now: u64) {
        if !self.guard.is_active() {
            let requested = app.active_config().map_or(64, |c| c.max_new_tokens);
            let sample = self.sample();
            // `requested_ns = 0`: sensor-backed turns rely on temperature,
            // rise and sensor-loss checks plus token budget; no-sensor policy
            // still applies its own bounded envelope inside the guard.
            #[cfg(feature = "alioth")]
            crate::board::cpufreq::governor_run_starting();
            match self.guard.begin_at(now, requested, 0, sample) {
                Ok(()) => {
                    self.stopped_warning = false;
                    self.show_hot_warning(app);
                    println!(
                        "BMLLM: TUI thermal armed state={} reason={} no_sensor={} max_tokens={} temp_mc={:?}",
                        self.guard.state().as_str(),
                        self.guard.reason(),
                        self.guard.policy().no_sensor.as_str(),
                        requested,
                        self.guard.last_temperature_mc()
                    );
                }
                Err(refusal) => {
                    self.stop(app, format!("refused: {}", refusal.reason()));
                    return;
                }
            }
        }
        // The decode rate appears once the prompt has been processed.
        crate::thermal::phase(if app.stats().decode_tok_s.is_none() {
            crate::thermal::Phase::Prefill
        } else {
            crate::thermal::Phase::Decode
        });
        if !self.guard.check_now() {
            self.stop(
                app,
                format!(
                    "generation stopped: {}",
                    self.guard
                        .stop_reason()
                        .map(|reason| reason.as_str())
                        .unwrap_or("Unknown")
                ),
            );
        } else if self.braking != self.guard.is_braking() {
            self.braking = self.guard.is_braking();
            self.show_hot_warning(app);
        }
    }

    /// Called between the layers of a step; `false` abandons the step. The
    /// stop itself is reported by `after_step`.
    fn between_layers(&mut self) -> bool {
        !self.guard.is_active() || self.guard.check_now()
    }

    fn after_step(&mut self, app: &mut App, now: u64) {
        if !self.guard.is_active() {
            return;
        }
        // A stop taken inside the step.
        if self.guard.is_halted() && !self.stopped_warning {
            let reason = self.guard.stop_reason();
            self.stop(
                app,
                format!(
                    "generation stopped: {}",
                    reason.map(|reason| reason.as_str()).unwrap_or("Unknown")
                ),
            );
        }
        if app.stats().generated_tokens > self.guard.generated_tokens() && !self.guard.note_token()
        {
            self.stop(
                app,
                format!(
                    "generation stopped: {}",
                    self.guard
                        .stop_reason()
                        .map(|reason| reason.as_str())
                        .unwrap_or("Unknown")
                ),
            );
        }
        if !app.is_generating() {
            self.guard.end_run(now);
            crate::thermal::phase(crate::thermal::Phase::Idle);
            if core::mem::take(&mut self.braking) && !self.stopped_warning {
                self.show_hot_warning(app);
            }
            self.last_end_ns = Some(now);
            // The reading from before the reply would let the next one begin.
            self.temp_mc = self.sensor.and_then(ThermalSensor::read_millicelsius);
            self.update_cooldown(app, now);
        }
    }

    fn stop(&mut self, app: &mut App, warning: String) {
        println!("BMLLM: TUI thermal {}", warning);
        // Refused only because the phone had not cooled yet: not a stop that
        // the whole pause must follow.
        self.stopped_warning |= self.guard.state() != ThermalState::Cooldown;
        self.braking = false;
        app.set_thermal_warning(Some(warning));
        app.thermal_stop();
        if let Some(reason) = self.guard.stop_reason() {
            app.note_reply_end(&crate::thermal::stopped_line(reason));
        }
    }

    fn show_hot_warning(&self, app: &mut App) {
        if self.braking {
            app.set_thermal_warning(Some("Slowing down to cool".into()));
            return;
        }
        app.set_thermal_warning(self.temp_mc.filter(|_| self.hot).map(|t| {
            format!(
                "hot {} C (stop at {} C)",
                t / 1000,
                self.guard.policy().max_millicelsius / 1000
            )
        }));
    }
}

/// The heap's free blocks for the benchmark's session beside the chat's, the
/// largest 16 MiB shorter: what the interface still allocates must not fail.
fn free_blocks_beside_chat(out: &mut [u64]) -> usize {
    let n = crate::board::heap::free_blocks(out);
    if let Some(largest) = out[..n].iter_mut().max() {
        *largest = largest.saturating_sub(16 << 20);
    }
    n
}
