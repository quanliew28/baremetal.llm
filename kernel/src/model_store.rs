//! Shared boot-time model selection for the inference modes.

use crate::KernelPlatform;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use model_store::{load_verified_file_with_policy_estimated, MemoryBudget, MemoryEstimate};
use model_store::{IntegrityPolicy, LoadedModel};
use storage_api::validate_path;
use storage_api::FileStore;

// Leave heap for the GGUF parser, tokenizer, session KV/scratch, and UI.
// Session allocation remains separately bounded by each mode.
const INFERENCE_RESERVE: u64 = 64 * 1024 * 1024;
// Conservative KV context for the pre-load estimator: chat defaults to 2048
// and clamps to the model's own context length inside the estimator.
const KERNEL_ESTIMATE_CONTEXT_CAP: usize = 2048;

pub enum BootModel {
    Embedded {
        name: &'static str,
        bytes: &'static [u8],
    },
    File {
        path: String,
        model: LoadedModel,
        /// Audit P20-A-06: separate filesystem mount from header inspection +
        /// tensor read + integrity hash.
        timing: FileLoadTiming,
    },
}

/// Platform-clock split of a disk model load (nanoseconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct FileLoadTiming {
    /// `with_store` call until the mounted store is handed to the loader.
    pub mount_ns: u64,
    /// Header inspection, estimator gate, tensor read and SHA-256.
    pub read_verify_ns: u64,
}

impl BootModel {
    pub fn name(&self) -> &str {
        match self {
            Self::Embedded { name, .. } => name,
            Self::File { path, .. } => path,
        }
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Embedded { bytes, .. } => bytes,
            Self::File { model, .. } => model.bytes(),
        }
    }

    /// Phase 20 B2 / Phase 21 G4b: repacks Q4_0 and Q8_0 weights of a
    /// disk-loaded model in place when enabled (see [`repack_enabled`]);
    /// an embedded model was dealt with by [`embedded`]. Hash the
    /// bytes before calling this. On error the buffer is partially rewritten
    /// and must not be used.
    pub fn repack(
        &mut self,
        platform: &KernelPlatform,
    ) -> Result<Option<Arc<RepackProofs>>, String> {
        self.repack_with_q8(platform, true)
    }

    /// Like [`Self::repack`], but `q8_enabled = false` leaves Q8_0 weights
    /// plain for an accelerator that consumes plain Q8_0 matrices.
    pub fn repack_with_q8(
        &mut self,
        platform: &KernelPlatform,
        q8_enabled: bool,
    ) -> Result<Option<Arc<RepackProofs>>, String> {
        match self {
            Self::Embedded { .. } => Ok(embedded_proofs()),
            Self::File { model, .. } => repack_buffers(
                repack_enabled(platform),
                q8_enabled,
                &platform.clock,
                &mut [model.bytes_mut()],
            )
            .map(|proofs| proofs.map(Arc::new)),
        }
    }
}

/// Proofs for the load-time in-place repacks. Each field is `Some` when that
/// layout was rewritten (even if the model had zero eligible tensors).
#[derive(Debug)]
pub struct RepackProofs {
    pub q4_0x4: Option<inference_core::Q4x4Repacked>,
    pub q8_0x4: Option<inference_core::Q8x4Repacked>,
    pub kx4: Option<inference_core::KRepacked>,
}

/// What [`embedded`] did to the platform's own model.
#[derive(Clone)]
struct Embedded {
    proofs: Option<Arc<RepackProofs>>,
    /// Of the bytes as they came.
    integrity: Option<model_store::Integrity>,
}

static EMBEDDED: spin_mutex::Mutex<Option<Embedded>> = spin_mutex::Mutex::new(None);

/// The platform's own models. The first call, before anyone reads one, puts
/// the first model's weights in order like a disk model's, where the platform
/// has it in writable memory. The bytes stay so: every later user takes
/// [`embedded_proofs`] with them.
pub fn embedded(platform: &KernelPlatform) -> Option<&'static dyn platform_api::ModelStore> {
    let store = platform.model_store()?;
    let mut done = EMBEDDED.lock();
    if done.is_none() {
        let repack = repack_enabled(platform);
        let mut result = Ok(None);
        let mut integrity = None;
        if repack.is_some() {
            store.rewrite(0, &mut |bytes| {
                integrity = model_store::verify_bytes(bytes, None).ok();
                result = repack_buffers(repack, true, &platform.clock, &mut [bytes]);
            });
        }
        match result {
            Ok(proofs) => {
                *done = Some(Embedded {
                    proofs: proofs.map(Arc::new),
                    integrity,
                })
            }
            Err(e) => {
                // Half changed: of no use to anyone.
                println!("BMLLM: MODEL_SOURCE embedded unusable: {}", e);
                return None;
            }
        }
    }
    Some(store)
}

/// How [`embedded`] left the platform's own model.
pub fn embedded_proofs() -> Option<Arc<RepackProofs>> {
    EMBEDDED.lock().as_ref()?.proofs.clone()
}

/// The checksum of an embedded model as it came, not as it lies in memory.
pub fn embedded_integrity(bytes: &[u8]) -> Result<model_store::Integrity, model_store::ModelError> {
    let known = EMBEDDED.lock().as_ref().and_then(|e| e.integrity.clone());
    known.map_or_else(|| model_store::verify_bytes(bytes, None), Ok)
}

/// Which kernels the weights are put into another order for at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repack {
    /// Q4_0, Q8_0 and the K quants, for chips with DotProd.
    DotProd,
    /// Q4_0 alone, for chips without.
    Neon,
}

/// The order for this chip; `None` with `bmllm.repack=off`.
pub fn repack_enabled(platform: &KernelPlatform) -> Option<Repack> {
    let off = platform
        .bootargs()
        .is_some_and(|args| args.split_whitespace().any(|a| a == "bmllm.repack=off"));
    // `bmllm.gemm4x4=off`: the 8-token `Q4_0x4` / `Q8_0x4` prompt kernels
    // (same results). Read here because every load path asks this first.
    if platform
        .bootargs()
        .is_some_and(|args| args.split_whitespace().any(|a| a == "bmllm.gemm4x4=off"))
    {
        backend_aarch64::set_x4_interleaved(false);
    }
    let cpu = &platform.info.cpu_features;
    match (off, cpu.dotprod, cpu.neon) {
        (true, ..) | (_, false, false) => None,
        (_, true, _) => Some(Repack::DotProd),
        _ => Some(Repack::Neon),
    }
}

/// Repacks the given shard buffers in place for `repack` (see
/// [`repack_enabled`]), printing one `BMLLM: REPACK` line per layout.
/// `Ok(None)` without one. `q8_enabled = false` leaves Q8_0 plain.
pub fn repack_buffers(
    repack: Option<Repack>,
    q8_enabled: bool,
    clock: &dyn platform_api::Clock,
    shards: &mut [&mut [u8]],
) -> Result<Option<RepackProofs>, String> {
    let Some(repack) = repack else {
        return Ok(None);
    };
    let q8_enabled = q8_enabled && repack == Repack::DotProd;
    let limits = model_format::Limits::default();
    let t0 = clock.now_ns();
    let (q4, layout) = match repack {
        Repack::DotProd => (
            inference_core::repack_q4_0x4(shards, &limits, &mut || true),
            "q4_0x4",
        ),
        Repack::Neon => (
            inference_core::repack_q4_0r4(shards, &limits, &mut || true),
            "q4_0r4",
        ),
    };
    let q4 = q4.map_err(|e| format!("repack {:?}", e))?;
    println!(
        "BMLLM: REPACK {layout} tensors={} bytes={} ms={}",
        q4.tensors(),
        q4.bytes,
        clock.now_ns().saturating_sub(t0) / 1_000_000
    );
    let q8 = if q8_enabled {
        let t0 = clock.now_ns();
        let proof = inference_core::repack_q8_0x4(shards, &limits, &mut || true)
            .map_err(|e| format!("repack {:?}", e))?;
        println!(
            "BMLLM: REPACK q8_0x4 tensors={} bytes={} ms={}",
            proof.tensors(),
            proof.bytes,
            clock.now_ns().saturating_sub(t0) / 1_000_000
        );
        Some(proof)
    } else {
        None
    };
    // Q4_K and Q6_K likewise; an accelerator that wants plain Q8_0 reads the
    // file's K layouts too.
    let kx4 = if q8_enabled {
        let t0 = clock.now_ns();
        let proof = inference_core::repack_kx4(shards, &limits, &mut || true)
            .map_err(|e| format!("repack {:?}", e))?;
        println!(
            "BMLLM: REPACK kx4 tensors={} bytes={} ms={}",
            proof.tensors(),
            proof.bytes,
            clock.now_ns().saturating_sub(t0) / 1_000_000
        );
        Some(proof)
    } else {
        None
    };
    Ok(Some(RepackProofs {
        q4_0x4: Some(q4),
        q8_0x4: q8,
        kx4,
    }))
}

/// What a model may take of the memory that is free now.
#[cfg(feature = "alioth")]
pub fn budget(platform: &KernelPlatform) -> MemoryBudget {
    let free = platform.memory_breakdown().heap_free_bytes.unwrap_or(0);
    MemoryBudget::new(free, INFERENCE_RESERVE)
}

/// Integrity policy from bootargs: a `.sha256` sidecar is required by default;
/// `bmllm.model_integrity=allow-unverified` explicitly opts out.
fn integrity_policy(platform: &KernelPlatform) -> IntegrityPolicy {
    let allow_unverified = platform.bootargs().is_some_and(|args| {
        args.split_whitespace()
            .any(|arg| arg == "bmllm.model_integrity=allow-unverified")
    });
    if allow_unverified {
        IntegrityPolicy::AllowUnverified
    } else {
        IntegrityPolicy::RequireSidecar
    }
}

/// Load and verify `path` from the boot disk. QEMU: first virtio-blk disk,
/// FAT32 or exFAT auto-detected. alioth: read-only DSU `system_gsi` image.
fn from_file(
    platform: &KernelPlatform,
    path: &str,
) -> Result<(LoadedModel, FileLoadTiming), String> {
    validate_path(path).map_err(|err| err.to_string())?;
    let policy = integrity_policy(platform);
    let clock: &dyn platform_api::Clock = &platform.clock;
    let t0 = clock.now_ns();
    let (model, integrity, estimate, timing) = load_from_disk(platform, path, policy)?;
    let load_ns = clock.now_ns().saturating_sub(t0);
    println!(
        "BMLLM: MODEL_SOURCE file path={} bytes={} integrity={} sha256={} est_total={} est_weights={} est_kv={} est_runtime={} est_tokenizer={} est_temporary={} est_reserve={}",
        path,
        model.len(),
        integrity.label(),
        integrity.sha256(),
        estimate.total,
        estimate.weights,
        estimate.kv_cache,
        estimate.runtime_buffers,
        estimate.tokenizer,
        estimate.temporary,
        estimate.platform_reserve
    );
    // Phase 20 H4: storage throughput on real hardware (UFS DSU on alioth,
    // virtio-blk on QEMU). Covers header inspection, the tensor read and the
    // integrity hash together, as one platform-clock interval.
    let mib = model.len() as f64 / (1024.0 * 1024.0);
    let secs = load_ns as f64 / 1e9;
    println!(
        "BMLLM: MODEL_LOAD path={} bytes={} ms={} mib_s={:.1} mount_ms={} read_verify_ms={} integrity={}",
        path,
        model.len(),
        load_ns / 1_000_000,
        if secs > 0.0 { mib / secs } else { 0.0 },
        timing.mount_ns / 1_000_000,
        timing.read_verify_ns / 1_000_000,
        integrity.label()
    );
    Ok((model, timing))
}

/// The loader's estimate, redone for the prefill chunk the session will
/// take (the loader assumes 16). Keeps the loader's if the header cannot be
/// read again.
fn session_estimate(
    store: &mut dyn FileStore,
    path: &str,
    workers: usize,
    loaded: MemoryEstimate,
) -> MemoryEstimate {
    let Ok(info) = model_store::inspect_file(store, path, &model_store::InspectLimits::default())
    else {
        return loaded;
    };
    let cap = KERNEL_ESTIMATE_CONTEXT_CAP;
    let context_len = info
        .context_len
        .map_or(cap, |max| max.min(cap as u64) as usize);
    let layers = info.layers.unwrap_or(0) as usize;
    let batch = crate::prefill_batch(info.file_size, layers, workers);
    let runtime = model_store::RuntimeConfig::new(context_len, INFERENCE_RESERVE)
        .with_prefill_batch(batch)
        .with_kv(crate::estimate_kv(&info));
    model_store::estimate(&info, &runtime).unwrap_or(loaded)
}

#[cfg(not(feature = "alioth"))]
fn load_from_disk(
    platform: &KernelPlatform,
    path: &str,
    policy: IntegrityPolicy,
) -> Result<
    (
        LoadedModel,
        model_store::Integrity,
        MemoryEstimate,
        FileLoadTiming,
    ),
    String,
> {
    let clock: &dyn platform_api::Clock = &platform.clock;
    let t_call = clock.now_ns();
    let mut timing = FileLoadTiming::default();
    match crate::disk_mode::with_store(platform, |store| {
        let t_mounted = clock.now_ns();
        timing.mount_ns = t_mounted.saturating_sub(t_call);
        // Sample the heap budget after with_store has allocated its 8 KiB DMA
        // block, so loading cannot consume part of the inference reserve.
        // Header inspection + estimator gate run first and refuse a too-large
        // model before any tensor bytes are read.
        let available = platform.memory_breakdown().heap_free_bytes.unwrap_or(0);
        let budget = MemoryBudget::new(available, INFERENCE_RESERVE);
        let result = load_verified_file_with_policy_estimated(
            store as &mut dyn FileStore,
            path,
            budget,
            KERNEL_ESTIMATE_CONTEXT_CAP,
            policy,
        );
        timing.read_verify_ns = clock.now_ns().saturating_sub(t_mounted);
        result.map(|(model, integrity, estimate)| {
            let workers = platform_api::WorkerPool::workers(&platform.workers);
            let estimate = session_estimate(store, path, workers, estimate);
            (model, integrity, estimate)
        })
    }) {
        Ok(Ok((model, integrity, estimate))) => Ok((model, integrity, estimate, timing)),
        Ok(Err(err)) => Err(err.to_string()),
        Err(reason) => Err(reason.to_string()),
    }
}

/// alioth: the read-only FAT32/exFAT model image stored as the phone's DSU
/// `system_gsi` (see `platform_alioth::ufs_dsu`).
#[cfg(feature = "alioth")]
fn load_from_disk(
    platform: &KernelPlatform,
    path: &str,
    policy: IntegrityPolicy,
) -> Result<
    (
        LoadedModel,
        model_store::Integrity,
        MemoryEstimate,
        FileLoadTiming,
    ),
    String,
> {
    let clock: &dyn platform_api::Clock = &platform.clock;
    let t_call = clock.now_ns();
    let mut timing = FileLoadTiming::default();
    match platform_alioth::ufs_dsu::with_store(|store| {
        let t_mounted = clock.now_ns();
        timing.mount_ns = t_mounted.saturating_sub(t_call);
        let available = platform.memory_breakdown().heap_free_bytes.unwrap_or(0);
        let budget = MemoryBudget::new(available, INFERENCE_RESERVE);
        let result = load_verified_file_with_policy_estimated(
            store as &mut dyn FileStore,
            path,
            budget,
            KERNEL_ESTIMATE_CONTEXT_CAP,
            policy,
        );
        timing.read_verify_ns = clock.now_ns().saturating_sub(t_mounted);
        result.map(|(model, integrity, estimate)| {
            let workers = platform_api::WorkerPool::workers(&platform.workers);
            let estimate = session_estimate(store, path, workers, estimate);
            (model, integrity, estimate)
        })
    }) {
        Ok(Ok((model, integrity, estimate))) => Ok((model, integrity, estimate, timing)),
        Ok(Err(err)) => Err(err.to_string()),
        Err(reason) => Err(reason.to_string()),
    }
}

/// Why the model just loaded from a saved choice's path is not the one that
/// was chosen. Every load path hashes what it read; should one not, only the
/// size can be compared, and that is said.
pub fn changed_since_saved(
    store_host: &mut dyn tui::storage::StoreHost,
    selection: &persist::ModelSelection,
    loaded_sha256: &str,
) -> Option<String> {
    let path = &selection.model_id;
    let changed = || format!("model file changed since it was last used: {path}");
    if !loaded_sha256.is_empty() {
        return (!persist::same_content(&selection.sha256_hex, loaded_sha256)).then(changed);
    }
    let mut size_changed = false;
    store_host.with_store(&mut |files| {
        let mut store = persist::Store::open(files, persist::Quotas::default());
        size_changed = store.catalogue().is_ok_and(|list| {
            list.iter().any(|(entry, state)| {
                entry.path == *path && matches!(state, persist::ModelState::SizeChanged(_))
            })
        });
    });
    println!("BMLLM: MODEL restored={} content not verified", path);
    size_changed.then(changed)
}

/// Says, for every model that has loaded before, whether it is still there.
pub fn report_catalogue(store_host: &mut dyn tui::storage::StoreHost) {
    store_host.with_store(&mut |files| {
        let mut store = persist::Store::open(files, persist::Quotas::default());
        for (entry, state) in store.catalogue().unwrap_or_default() {
            println!(
                "BMLLM: MODEL CATALOGUE path={} state={:?} size={} checksum={:?} loads={}",
                entry.path, state, entry.size, entry.checksum, entry.loads
            );
        }
    });
}

pub fn select(platform: &KernelPlatform) -> Option<BootModel> {
    if let Some(path) = platform
        .bootargs()
        .and_then(|args| {
            args.split_whitespace()
                .find_map(|arg| arg.strip_prefix("bmllm.model="))
        })
        .map(String::from)
    {
        #[cfg(feature = "alioth")]
        if path == "usb" {
            return Some(BootModel::File {
                path,
                model: crate::work_mode::receive_model(platform)?,
                timing: FileLoadTiming::default(),
            });
        }
        match from_file(platform, &path) {
            Ok((model, timing)) => {
                return Some(BootModel::File {
                    path,
                    model,
                    timing,
                })
            }
            Err(reason) => {
                // A requested disk model that cannot be loaded is refused;
                // there is no silent fallback to the embedded model.
                println!(
                    "BMLLM: MODEL_SOURCE refused path={} reason={}",
                    path, reason
                );
                return None;
            }
        }
    }
    // Fallback to embedded is only for boots with no `bmllm.model=` at all.
    let (name, bytes) = embedded(platform)?.entry(0)?;
    println!(
        "BMLLM: MODEL_SOURCE embedded name={} bytes={}",
        name,
        bytes.len()
    );
    Some(BootModel::Embedded { name, bytes })
}
