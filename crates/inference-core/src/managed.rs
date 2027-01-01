//! Sessions on bounded context memory instead of a full KV cache.
//!
//! The managed context takes the place of the cache in [`KvStorage`], so
//! every architecture reaches it at its own store and attention steps. The
//! full cache's code does not change.

use alloc::boxed::Box;
use alloc::vec::Vec;

use compute::Backend;
use context_memory::build::build;
use context_memory::caps::{validate, HostFacts, Refusal};
use context_memory::config::{ArchKind, ContextConfig, KvPrecision, ModelGeometry};
use context_memory::estimate::Fit;
use context_memory::manager::{exact_table, Hot, ManagedContext, ManagerSpec, SlotSpec};
use context_memory::metrics::ContextMetrics;
use context_memory::page::{PageIdentity, PageStore};
use context_memory::rope::{PairLayout, RopeSpec};
use context_memory::ContextError;
use exec_graph::ExecError;
use platform_api::WorkerPool;

use crate::checkpoint;
use crate::{
    Arch, InferenceError, KvStorage, KvType, MemoryUsage, Model, Session, SessionOptions,
    SessionState,
};

/// Context of the state built around a managed context: its cache is thrown
/// away, only the scratch stays.
const INNER_CONTEXT: usize = 32;
/// Positions stay far below what products of offsets could overflow with.
const MAX_LOGICAL: usize = 1 << 40;

fn failed(m: &mut ManagedContext, r: Result<(), ContextError>) -> Result<(), ExecError> {
    r.map_err(|e| {
        m.fail(e);
        ExecError::InvalidBinding
    })
}

pub(crate) fn store(
    m: &mut ManagedContext,
    slot: usize,
    base: usize,
    count: usize,
    keys: &[f32],
    values: &[f32],
) -> Result<(), ExecError> {
    let r = m.store(slot, base, count, keys, values);
    failed(m, r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    m: &mut ManagedContext,
    slot: usize,
    base: usize,
    count: usize,
    scale: f32,
    rows: &mut [f32],
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
) -> Result<(), ExecError> {
    let r = m.attend(slot, base, count, scale, rows, backend, pool);
    failed(m, r)
}

/// The rotation of a layer of a managed session.
pub(crate) fn rope(kv: &KvStorage, slot: usize) -> Option<&RopeSpec> {
    match kv {
        KvStorage::Managed(m) => Some(m.rope(slot)),
        _ => None,
    }
}

/// The table of one position: the session's own, or an exact one where that
/// is no longer good enough.
pub(crate) fn rope_table(exact: Option<&RopeSpec>, pos: usize, step: f32, rope: &mut [f32]) {
    if !exact.is_some_and(|r| exact_table(r, pos, rope)) {
        crate::rope_table(pos, rope.len(), step, rope);
    }
}

fn step(theta: f32, dims: usize) -> f64 {
    // The same rounding as the session's own step: keys of both kinds of
    // table meet in one softmax.
    let e = (-2.0 / dims as f64) * crate::math::ln_f64(f64::from(theta));
    f64::from(compute::math::expf(e as f32))
}

fn codec(ty: KvType) -> compute::kv::KvCodec {
    use compute::kv::KvCodec;
    match ty {
        KvType::F32 => KvCodec::F32,
        KvType::F16 => KvCodec::F16,
        KvType::Q8_0 => KvCodec::Q8 { group: 32 },
    }
}

impl Model<'_> {
    /// What decides which context memory fits this model. `weights_bytes` is
    /// what the caller knows of the file.
    pub fn context_geometry(&self, weights_bytes: u64) -> ModelGeometry {
        let c = &self.config;
        let u = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let state = checkpoint::plan(self);
        let (arch, attn_layers, rope_dims, sliding_window) = match &self.arch {
            Arch::Llama(_) => (ArchKind::Llama, c.n_layers, c.head_dim, None),
            Arch::GraniteMoe(_) => (ArchKind::GraniteMoe, c.n_layers, c.head_dim, None),
            Arch::Qwen35(w) => {
                let layers = w.manager_geometry().map_or(0, |(_, n)| n);
                (ArchKind::Qwen35, layers, w.cfg.rope_dims, None)
            }
            Arch::Lfm3(w) => {
                let slots = w.manager_slots();
                let window = slots.iter().find_map(|s| s.window);
                (ArchKind::Lfm3, slots.len(), w.cfg.head_dim, window)
            }
        };
        ModelGeometry {
            arch,
            attn_layers: u(attn_layers),
            heads: u(c.n_heads),
            kv_heads: u(c.n_kv_heads),
            head_dim: u(c.head_dim),
            rope_dims: u(rope_dims),
            native_context: u(c.max_seq_len),
            recurrent_bytes: state.recurrent_bytes.saturating_add(state.conv_bytes),
            sliding_window,
            weights_bytes,
            paged_weights: self.paged_frame_bytes.is_some(),
        }
    }

    /// The attention geometry a managed context needs.
    pub fn manager_spec(&self, kv_type: KvType) -> Result<ManagerSpec, ContextError> {
        if self.paged_frame_bytes.is_some() {
            return Err(ContextError::Unsupported(
                "weights read from storage work with the full cache only",
            ));
        }
        let c = &self.config;
        let plain = |layers: usize| -> Vec<SlotSpec> {
            (0..layers)
                .map(|_| SlotSpec {
                    window: None,
                    rope: 0,
                })
                .collect()
        };
        let mut ropes = Vec::new();
        let (heads, kv_heads, head_dim, slots) = match &self.arch {
            Arch::Llama(_) | Arch::GraniteMoe(_) => {
                ropes.push(RopeSpec::geometric(
                    PairLayout::Interleaved,
                    c.head_dim,
                    step(c.rope_theta, c.head_dim),
                    &[],
                )?);
                (c.n_heads, c.n_kv_heads, c.head_dim, plain(c.n_layers))
            }
            Arch::Qwen35(w) => {
                let (geometry, slots) = w.manager_geometry()?;
                ropes.push(geometry);
                (
                    w.cfg.n_heads,
                    w.cfg.n_kv_heads,
                    w.cfg.head_dim,
                    plain(slots),
                )
            }
            Arch::Lfm3(w) => {
                let head = w.cfg.head_dim;
                for (theta, div) in [
                    (w.cfg.rope_theta, &w.rope_freqs[..]),
                    (w.cfg.rope_theta_sliding, &[][..]),
                ] {
                    ropes.push(RopeSpec::geometric(
                        PairLayout::Halves,
                        head,
                        step(theta, head),
                        div,
                    )?);
                }
                (w.cfg.n_heads, w.cfg.n_kv_heads, head, w.manager_slots())
            }
        };
        let window = codec(kv_type);
        Ok(ManagerSpec {
            heads,
            kv_heads,
            head_dim,
            slots,
            ropes,
            native_context: u32::try_from(c.max_seq_len).unwrap_or(u32::MAX),
            window_key: window,
            window_value: window,
        })
    }
}

/// Why [`Session::open_context`] did not open one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenError {
    /// The configuration cannot run here.
    Refused(Refusal),
    /// It could, but not within its budget, or memory ran out.
    Context(ContextError),
    Session(InferenceError),
}

impl core::fmt::Display for OpenError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Refused(r) => write!(f, "{}: {}; {}", r.axis, r.reason, r.remedy),
            Self::Context(e) => write!(f, "{e}"),
            Self::Session(e) => write!(f, "{e:?}"),
        }
    }
}

/// What a session needs besides its configuration.
#[derive(Debug)]
pub struct ContextHost {
    pub facts: HostFacts,
    pub identity: PageIdentity,
    /// Where cold pages go; `None` keeps them in memory.
    pub store: Option<Box<dyn PageStore>>,
    pub weights_bytes: u64,
}

impl<'m, 'a> Session<'m, 'a> {
    /// Opens a session as `config` asks, or says why not. The full cache and a
    /// uniformly quantized one are the sessions that existed before; the `Fit`
    /// of any other says what was allocated. `opts.context_len` is not used:
    /// the configuration has the length. `opts.kv_type` is its native type.
    pub fn open_context(
        model: &'m Model<'a>,
        opts: SessionOptions,
        prefill_batch: usize,
        config: &ContextConfig,
        host: ContextHost,
    ) -> Result<(Self, Option<Fit>), OpenError> {
        let geometry = model.context_geometry(host.weights_bytes);
        validate(config, &geometry, &host.facts).map_err(OpenError::Refused)?;
        let context_len = usize::try_from(config.params.requested_tokens)
            .map_err(|_| OpenError::Context(ContextError::Invalid("context length")))?;
        let mut opts = SessionOptions {
            context_len,
            ..opts
        };
        if config.is_native() {
            opts.kv_type = match config.key {
                KvPrecision::F32 => KvType::F32,
                KvPrecision::F16 => KvType::F16,
                KvPrecision::Q8 => KvType::Q8_0,
                KvPrecision::Native | KvPrecision::Q4 => opts.kv_type,
            };
            return Self::new_with_prefill_batch(model, opts, prefill_batch)
                .map(|s| (s, None))
                .map_err(OpenError::Session);
        }
        let spec = model
            .manager_spec(opts.kv_type)
            .map_err(OpenError::Context)?;
        let (context, fit) = build(config, &geometry, spec, host.identity, host.store)
            .map_err(OpenError::Context)?;
        Self::new_managed(model, opts, prefill_batch, context)
            .map(|s| (s, Some(fit)))
            .map_err(OpenError::Session)
    }

    /// A session whose history lives in `context`. `opts.context_len` limits
    /// how long the conversation may get, not what is allocated.
    pub fn new_managed(
        model: &'m Model<'a>,
        opts: SessionOptions,
        prefill_batch: usize,
        context: ManagedContext,
    ) -> Result<Self, InferenceError> {
        if model.paged_frame_bytes.is_some() || !(1..=MAX_LOGICAL).contains(&opts.context_len) {
            return Err(InferenceError::ContextMemory);
        }
        let inner = SessionOptions {
            context_len: INNER_CONTEXT.min(model.config.max_seq_len),
            kv_type: KvType::F32,
            max_bytes: opts.max_bytes,
        };
        let mut s = Self::new_with_prefill_batch(model, inner, prefill_batch)?;
        *s.kv_mut() = KvStorage::Managed(Box::new(context));
        s.context_len = opts.context_len;
        if let SessionState::Qwen35(q) = &mut s.state {
            q.set_logical_context(opts.context_len);
        }
        // The window grows with the history: hold its whole size to the limit.
        let to_come = s.managed().map_or(0, |m| m.bytes_to_come(opts.context_len));
        let requested = s.memory_total().saturating_add(to_come);
        if requested > opts.max_bytes {
            return Err(InferenceError::OutOfMemoryBudget { requested });
        }
        Ok(s)
    }

    fn memory_total(&self) -> u64 {
        let m = self.memory();
        m.kv_cache_bytes.saturating_add(m.scratch_bytes)
    }

    fn kv_mut(&mut self) -> &mut KvStorage {
        match &mut self.state {
            SessionState::Llama(s) => &mut s.kv,
            SessionState::Qwen35(s) => s.kv_mut(),
            SessionState::Lfm3(s) => s.kv_mut(),
        }
    }

    /// The managed context, if this session has one.
    pub fn managed(&self) -> Option<&ManagedContext> {
        let kv = match &self.state {
            SessionState::Llama(s) => &s.kv,
            SessionState::Qwen35(s) => s.kv(),
            SessionState::Lfm3(s) => s.kv(),
        };
        match kv {
            KvStorage::Managed(m) => Some(m),
            _ => None,
        }
    }

    pub fn managed_mut(&mut self) -> Option<&mut ManagedContext> {
        match self.kv_mut() {
            KvStorage::Managed(m) => Some(m),
            _ => None,
        }
    }

    pub fn context_metrics(&self) -> Option<ContextMetrics> {
        self.managed().map(ManagedContext::metrics)
    }

    /// Why the last step returned [`InferenceError::ContextMemory`].
    pub fn take_context_error(&mut self) -> Option<ContextError> {
        self.managed_mut().and_then(ManagedContext::take_failure)
    }

    /// What a managed session holds; `None` with a full cache.
    pub(crate) fn managed_memory(&self) -> Option<MemoryUsage> {
        let held = self.managed()?.metrics().resident_bytes();
        let (other, scratch) = match &self.state {
            SessionState::Llama(s) => (0, s.scratch_bytes),
            SessionState::Qwen35(s) => (s.recurrent_bytes(), s.memory().scratch_bytes),
            SessionState::Lfm3(s) => (s.state_bytes().1, s.memory().scratch_bytes),
        };
        Some(MemoryUsage {
            kv_cache_bytes: held + other,
            scratch_bytes: scratch,
        })
    }

    /// A failure inside a graph node reaches here without its reason.
    pub(crate) fn name_context_failure(
        &mut self,
        r: Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        let Some(failure) = r.err().and_then(|_| self.managed_mut()?.take_failure()) else {
            return r;
        };
        if matches!(self.state, SessionState::Qwen35(_)) {
            // Its recurrent state already took in part of the chunk.
            self.reset();
        }
        if let Some(m) = self.managed_mut() {
            m.fail(failure);
        }
        Err(InferenceError::ContextMemory)
    }

    pub(crate) fn begin_chunk(&mut self, tokens: &[u32]) -> Result<(), InferenceError> {
        let pos = self.pos;
        let Some(m) = self.managed_mut() else {
            return Ok(());
        };
        m.begin(pos, tokens).map_err(|e| {
            m.fail(e);
            InferenceError::ContextMemory
        })
    }

    pub(crate) fn commit_chunk(&mut self) {
        if let Some(m) = self.managed_mut() {
            m.commit();
        }
    }
}

/// A window that slides token by token, for callers without a configuration.
pub fn sliding(sinks: usize, window: usize) -> Hot {
    Hot {
        sinks,
        window,
        step: 1,
        dense: false,
    }
}
