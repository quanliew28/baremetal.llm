//! Bounded row-range frame cache with pinning, prefetch, invalidation and
//! cancellation.

use crate::header::{HeaderLimits, HeaderModel, MatrixDesc, ShardStore, TensorId};
use crate::sha256::{hex, Sha256};
use crate::{map_read_error, Integrity, IntegrityPolicy, PagedError, DEFAULT_FRAME_BYTES};
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use compute::{GgmlType, WeightMatrix};
use core::cell::Cell;
use core::fmt;

const READ_CHUNK: usize = 64 * 1024;

/// Cooperative cancellation token checked before every store read and between
/// spans in `pin_rows`/`prefetch`.
pub trait CancelToken {
    fn is_cancelled(&self) -> bool;
}

impl CancelToken for () {
    fn is_cancelled(&self) -> bool {
        false
    }
}

impl<T: CancelToken + ?Sized> CancelToken for &T {
    fn is_cancelled(&self) -> bool {
        (**self).is_cancelled()
    }
}

/// A half-open row range `[start_row, end_row)` of a 2-D tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSpan {
    pub tensor: TensorId,
    /// Half-open row range, `0 <= start < end <= rows`.
    pub start_row: u32,
    pub end_row: u32,
}

/// A half-open row range `[start_row, end_row)` inside one expert slice of a
/// 3-D expert stack (`dims = [cols, rows, n_expert]`). `start_row`/`end_row`
/// are relative to `expert`, never the flattened stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertRowSpan {
    pub tensor: TensorId,
    /// Expert slice index; must be `< ExpertMatrixDesc::n_expert`.
    pub expert: u32,
    /// Half-open row range within the expert slice, `0 <= start < end <= rows`.
    pub start_row: u32,
    pub end_row: u32,
}

/// Frame cache geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    /// Maximum cache bytes (frame payload + pinned frames). Must be > 0 and
    /// >= the effective `max_frame_bytes`.
    pub budget_bytes: u64,
    /// Target tile/frame byte cap; `0` selects [`DEFAULT_FRAME_BYTES`].
    pub max_frame_bytes: u32,
}

/// Which unpinned frame a full cache gives up for a new one.
///
/// Dense decoding reads every weight row range once per token in the same
/// order, so when the weights do not fit the budget, least-recently-used
/// eviction always throws out the frame needed soonest and never hits.
/// Most-recently-used eviction keeps the frames admitted first resident
/// across tokens (hit rate ~ budget / weight bytes for a cyclic scan) and is
/// the better choice for that access pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Evict the frame used longest ago (default; best for reuse locality).
    #[default]
    Lru,
    /// Evict the frame used most recently (best for repeated cyclic scans).
    Mru,
}

/// Live cache/provider statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagedStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_requested: u64,
    pub bytes_read: u64,
    pub reads: u64,
    pub max_read_bytes: u64,
    pub cache_live_bytes: u64,
    pub pinned_bytes: u64,
    pub pinned_peak_bytes: u64,
    pub frames: usize,
    pub metadata_bytes: u64,
    pub small_weight_bytes: u64,
}

/// Resident bytes breakdown (`resident_bytes()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentBytes {
    pub metadata_bytes: u64,
    pub small_weight_bytes: u64,
    pub cache_unpinned_bytes: u64,
    pub cache_pinned_bytes: u64,
    pub cache_live_bytes: u64,
    pub pinned_peak_bytes: u64,
    pub peak_resident_bytes: u64,
}

impl ResidentBytes {
    /// Current resident total: metadata + small weights + live cache.
    pub fn current_resident_bytes(&self) -> u64 {
        self.metadata_bytes
            .saturating_add(self.small_weight_bytes)
            .saturating_add(self.cache_live_bytes)
    }
}

const NO_EXPERT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameKey {
    shard: u32,
    start: u64,
    len: u64,
    /// Tensor id and expert slice are part of the key so per-(tensor, expert)
    /// row spans can never alias another tensor or expert even if a future
    /// layout gives them identical byte ranges.
    tensor: u32,
    expert: u32,
}

#[derive(Debug)]
struct Frame {
    key: FrameKey,
    data: Vec<u8>,
    pin: Rc<Cell<u32>>,
    tick: u64,
}

#[derive(Clone, Copy, Debug)]
struct ValidatedSpan {
    tensor: u32,
    expert: u32,
    key: FrameKey,
    matrix: MatrixDesc,
    start_row: u32,
    end_row: u32,
}

#[derive(Clone, Debug)]
struct PinEntry {
    key: FrameKey,
    tensor: u32,
    expert: u32,
    start_row: u32,
    end_row: u32,
    cols: u32,
    ty: GgmlType,
    len: u64,
    pin: Rc<Cell<u32>>,
}

/// Header-only model + owned shard store + bounded row-range frame cache.
pub struct PagedWeights<'a> {
    header: HeaderModel,
    store: Box<dyn ShardStore + 'a>,
    budget_bytes: u64,
    max_frame_bytes: u32,
    frames: Vec<Frame>,
    tick: u64,
    policy: EvictionPolicy,
    stats: PagedStats,
    peak_resident_bytes: u64,
    /// Reused pin-entry storage so repeated hit-path leases do not allocate.
    lease_pool: Vec<PinEntry>,
    /// Shared live pinned byte count so an owned token can release its pins
    /// safely on drop even without a mutable provider borrow.
    pinned_bytes: Rc<Cell<u64>>,
}

impl fmt::Debug for PagedWeights<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedWeights")
            .field("header", &self.header)
            .field("budget_bytes", &self.budget_bytes)
            .field("max_frame_bytes", &self.max_frame_bytes)
            .field("frames", &self.frames.len())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl<'a> PagedWeights<'a> {
    /// Parse only the header(s) and create an empty bounded frame cache.
    pub fn open(
        mut store: Box<dyn ShardStore + 'a>,
        config: CacheConfig,
        limits: &HeaderLimits,
    ) -> Result<Self, PagedError> {
        let max_frame_bytes = if config.max_frame_bytes == 0 {
            u32::try_from(DEFAULT_FRAME_BYTES).unwrap_or(u32::MAX)
        } else {
            config.max_frame_bytes
        };
        if config.budget_bytes == 0 || config.budget_bytes < u64::from(max_frame_bytes) {
            return Err(PagedError::BudgetTooSmall {
                needed: u64::from(max_frame_bytes),
                budget: config.budget_bytes,
            });
        }
        let header = HeaderModel::open(&mut *store, limits)?;
        let mut stats = PagedStats {
            metadata_bytes: header.metadata_bytes(),
            ..PagedStats::default()
        };
        stats.frames = 0;
        let peak_resident_bytes = stats.metadata_bytes;
        Ok(Self {
            header,
            store,
            budget_bytes: config.budget_bytes,
            max_frame_bytes,
            frames: Vec::new(),
            tick: 0,
            policy: EvictionPolicy::Lru,
            stats,
            peak_resident_bytes,
            lease_pool: Vec::new(),
            pinned_bytes: Rc::new(Cell::new(0)),
        })
    }

    /// Like [`PagedWeights::open`], then stream every shard through SHA-256 in
    /// a 64 KiB buffer (never holding a shard resident) and compare against
    /// optional lowercase hex digests (one per shard, in index order). On
    /// mismatch returns [`PagedError::ChecksumMismatch`].
    pub fn open_verified(
        store: Box<dyn ShardStore + 'a>,
        config: CacheConfig,
        limits: &HeaderLimits,
        expected: &[Option<&str>],
        policy: IntegrityPolicy,
    ) -> Result<(Self, Vec<Integrity>), PagedError> {
        let mut provider = Self::open(store, config, limits)?;
        let shards = provider.header.shard_count();
        let mut results: Vec<Integrity> = Vec::new();
        results
            .try_reserve_exact(shards as usize)
            .map_err(|_| PagedError::AllocFailed {
                needed: u64::from(shards).saturating_mul(32),
            })?;
        for shard in 0..shards {
            let size = provider
                .header
                .shard_size(shard)
                .ok_or(PagedError::OutOfBounds {
                    shard,
                    offset: 0,
                    len: 0,
                })?;
            let digest = sha256_shard(&mut *provider.store, shard, size)?;
            match expected.get(shard as usize).and_then(|v| *v) {
                Some(want) => {
                    if !want.eq_ignore_ascii_case(&digest) {
                        return Err(PagedError::ChecksumMismatch { shard, offset: 0 });
                    }
                    results.push(Integrity::Verified { sha256: digest });
                }
                None => {
                    if policy == IntegrityPolicy::RequireSidecar {
                        return Err(PagedError::BadHeader("missing sha256 sidecar"));
                    }
                    results.push(Integrity::Unverified { sha256: digest });
                }
            }
        }
        Ok((provider, results))
    }

    pub fn header(&self) -> &HeaderModel {
        &self.header
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Selects the eviction policy for later misses (frames already cached
    /// stay; nothing is evicted by this call).
    pub fn set_eviction_policy(&mut self, policy: EvictionPolicy) {
        self.policy = policy;
    }

    pub fn eviction_policy(&self) -> EvictionPolicy {
        self.policy
    }

    pub fn max_frame_bytes(&self) -> u32 {
        self.max_frame_bytes
    }

    pub fn stats(&self) -> PagedStats {
        let mut stats = self.stats;
        let pinned = self.pinned_bytes.get();
        stats.pinned_bytes = pinned;
        if stats.pinned_peak_bytes < pinned {
            stats.pinned_peak_bytes = pinned;
        }
        stats
    }

    /// Zero cumulative counters; live/tracked resident fields are kept and
    /// `pinned_peak_bytes` restarts at the current pinned bytes.
    pub fn reset_stats(&mut self) {
        let pinned = self.pinned_bytes.get();
        self.stats.pinned_bytes = pinned;
        let pinned_peak = pinned;
        let metadata = self.stats.metadata_bytes;
        let small = self.stats.small_weight_bytes;
        let live = self.stats.cache_live_bytes;
        let frames = self.frames.len();
        self.stats = PagedStats {
            cache_live_bytes: live,
            pinned_bytes: pinned,
            pinned_peak_bytes: pinned_peak,
            frames,
            metadata_bytes: metadata,
            small_weight_bytes: small,
            ..PagedStats::default()
        };
    }

    pub fn resident_bytes(&self) -> ResidentBytes {
        let live = self.stats.cache_live_bytes;
        let pinned = self.pinned_bytes.get();
        ResidentBytes {
            metadata_bytes: self.stats.metadata_bytes,
            small_weight_bytes: self.stats.small_weight_bytes,
            cache_unpinned_bytes: live.saturating_sub(pinned),
            cache_pinned_bytes: pinned,
            cache_live_bytes: live,
            pinned_peak_bytes: self.stats.pinned_peak_bytes,
            peak_resident_bytes: self.peak_resident_bytes,
        }
    }

    fn update_peak_resident(&mut self) {
        let cur = self
            .stats
            .metadata_bytes
            .saturating_add(self.stats.small_weight_bytes)
            .saturating_add(self.stats.cache_live_bytes);
        if cur > self.peak_resident_bytes {
            self.peak_resident_bytes = cur;
        }
    }

    /// Read a small F32/F16 tensor (norms, conv kernels) of any rank up to
    /// `CacheConfig::budget_bytes` once as resident `Vec<f32>`; quantized
    /// matrices and anything larger than the cap are refused before any
    /// allocation. The byte size is the overflow-checked product of the
    /// descriptor dims and the element size. Allocation is fallible
    /// (`try_reserve_exact`). Bytes are reported as `small_weight_bytes`.
    pub fn read_small_f32(&mut self, id: TensorId) -> Result<Vec<f32>, PagedError> {
        let desc = self.header.try_desc(id)?;
        let elem_bytes = match desc.ty {
            GgmlType::F32 => 4usize,
            GgmlType::F16 => 2usize,
            other => return Err(PagedError::UnsupportedTensorType(other.id())),
        };
        let n_dims = desc.n_dims as usize;
        if n_dims == 0 || n_dims > desc.dims.len() {
            return Err(PagedError::BadHeader("tensor shape"));
        }
        let mut elems = 1u64;
        for &d in &desc.dims[..n_dims] {
            elems = elems
                .checked_mul(d)
                .ok_or(PagedError::AllocFailed { needed: u64::MAX })?;
        }
        let total_bytes = elems
            .checked_mul(elem_bytes as u64)
            .ok_or(PagedError::AllocFailed { needed: u64::MAX })?;
        if total_bytes != desc.len {
            return Err(PagedError::BadHeader("tensor shape"));
        }
        let out_bytes = elems
            .checked_mul(4)
            .ok_or(PagedError::AllocFailed { needed: u64::MAX })?;
        if desc.len > self.budget_bytes {
            return Err(PagedError::BudgetTooSmall {
                needed: desc.len,
                budget: self.budget_bytes,
            });
        }
        let len =
            usize::try_from(desc.len).map_err(|_| PagedError::AllocFailed { needed: desc.len })?;
        if len % elem_bytes != 0 {
            return Err(PagedError::BadHeader("tensor shape"));
        }
        let n_elems = len / elem_bytes;
        let mut raw = Vec::new();
        raw.try_reserve_exact(len)
            .map_err(|_| PagedError::AllocFailed { needed: desc.len })?;
        raw.resize(len, 0);
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(READ_CHUNK);
            let off = desc
                .offset
                .checked_add(done as u64)
                .ok_or(PagedError::OutOfBounds {
                    shard: desc.shard,
                    offset: desc.offset,
                    len: desc.len,
                })?;
            self.store
                .read_exact_at(desc.shard, off, &mut raw[done..done + n])
                .map_err(|e| map_read_error(desc.shard, off, n, e))?;
            done += n;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(n_elems)
            .map_err(|_| PagedError::AllocFailed { needed: out_bytes })?;
        out.resize(n_elems, 0.0);
        match desc.ty {
            GgmlType::F32 => compute::copy_f32_le(&raw, &mut out),
            GgmlType::F16 => {
                for (chunk, slot) in raw.chunks_exact(2).zip(out.iter_mut()) {
                    *slot = compute::f16::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            _ => unreachable!(),
        }
        self.stats.small_weight_bytes = self.stats.small_weight_bytes.saturating_add(out_bytes);
        self.update_peak_resident();
        Ok(out)
    }

    fn validate_span(&self, span: RowSpan) -> Result<ValidatedSpan, PagedError> {
        let desc = self.header.try_desc(span.tensor)?;
        if matches!(
            desc.ty,
            GgmlType::Q4_0x4 | GgmlType::Q4_0r4 | GgmlType::Q8_0x4
        ) {
            return Err(PagedError::UnsupportedTensorType(desc.ty.id()));
        }
        let Some(matrix) = desc.matrix else {
            return Err(PagedError::InvalidRows {
                tensor: span.tensor.0,
                start: span.start_row,
                end: span.end_row,
                rows: 0,
            });
        };
        if span.start_row >= span.end_row || span.end_row > matrix.rows {
            return Err(PagedError::InvalidRows {
                tensor: span.tensor.0,
                start: span.start_row,
                end: span.end_row,
                rows: matrix.rows,
            });
        }
        let rows = u64::from(span.end_row - span.start_row);
        let rel = u64::from(span.start_row)
            .checked_mul(u64::from(matrix.row_bytes))
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len: 0,
            })?;
        let len = rows
            .checked_mul(u64::from(matrix.row_bytes))
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len: 0,
            })?;
        let start = desc
            .offset
            .checked_add(rel)
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len,
            })?;
        let shard_size = self
            .header
            .shard_size(desc.shard)
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: start,
                len,
            })?;
        if start.checked_add(len).is_none_or(|end| end > shard_size) {
            return Err(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: start,
                len,
            });
        }
        if len > u64::from(self.max_frame_bytes) {
            return Err(PagedError::BudgetTooSmall {
                needed: len,
                budget: u64::from(self.max_frame_bytes),
            });
        }
        if len > self.budget_bytes {
            return Err(PagedError::BudgetTooSmall {
                needed: len,
                budget: self.budget_bytes,
            });
        }
        Ok(ValidatedSpan {
            tensor: span.tensor.0,
            expert: NO_EXPERT,
            key: FrameKey {
                shard: desc.shard,
                start,
                len,
                tensor: span.tensor.0,
                expert: NO_EXPERT,
            },
            matrix,
            start_row: span.start_row,
            end_row: span.end_row,
        })
    }

    fn validate_expert_span(&self, span: ExpertRowSpan) -> Result<ValidatedSpan, PagedError> {
        let desc = self.header.try_desc(span.tensor)?;
        if matches!(
            desc.ty,
            GgmlType::Q4_0x4 | GgmlType::Q4_0r4 | GgmlType::Q8_0x4
        ) {
            return Err(PagedError::UnsupportedTensorType(desc.ty.id()));
        }
        let Some(expert) = self.header.expert_desc(span.tensor) else {
            return Err(PagedError::InvalidRows {
                tensor: span.tensor.0,
                start: span.start_row,
                end: span.end_row,
                rows: 0,
            });
        };
        if span.expert >= expert.n_expert {
            return Err(PagedError::InvalidRows {
                tensor: span.tensor.0,
                start: span.expert,
                end: span.expert.saturating_add(1),
                rows: expert.n_expert,
            });
        }
        if span.start_row >= span.end_row || span.end_row > expert.rows {
            return Err(PagedError::InvalidRows {
                tensor: span.tensor.0,
                start: span.start_row,
                end: span.end_row,
                rows: expert.rows,
            });
        }
        let expert_base = u64::from(span.expert)
            .checked_mul(expert.slice_bytes)
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len: 0,
            })?;
        let rows = u64::from(span.end_row - span.start_row);
        let rel = u64::from(span.start_row)
            .checked_mul(u64::from(expert.row_bytes))
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len: 0,
            })?;
        let len = rows
            .checked_mul(u64::from(expert.row_bytes))
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len: 0,
            })
            .and_then(|rows_bytes| {
                if rel
                    .checked_add(rows_bytes)
                    .is_some_and(|end| end > expert.slice_bytes)
                {
                    Err(PagedError::OutOfBounds {
                        shard: desc.shard,
                        offset: desc.offset,
                        len: rows_bytes,
                    })
                } else {
                    Ok(rows_bytes)
                }
            })?;
        let start = desc
            .offset
            .checked_add(expert_base)
            .and_then(|v| v.checked_add(rel))
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: desc.offset,
                len,
            })?;
        let shard_size = self
            .header
            .shard_size(desc.shard)
            .ok_or(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: start,
                len,
            })?;
        if start.checked_add(len).is_none_or(|end| end > shard_size) {
            return Err(PagedError::OutOfBounds {
                shard: desc.shard,
                offset: start,
                len,
            });
        }
        if len > u64::from(self.max_frame_bytes) {
            return Err(PagedError::BudgetTooSmall {
                needed: len,
                budget: u64::from(self.max_frame_bytes),
            });
        }
        if len > self.budget_bytes {
            return Err(PagedError::BudgetTooSmall {
                needed: len,
                budget: self.budget_bytes,
            });
        }
        Ok(ValidatedSpan {
            tensor: span.tensor.0,
            expert: span.expert,
            key: FrameKey {
                shard: desc.shard,
                start,
                len,
                tensor: span.tensor.0,
                expert: span.expert,
            },
            matrix: MatrixDesc {
                rows: expert.rows,
                cols: expert.cols,
                ty: expert.ty,
                row_bytes: expert.row_bytes,
            },
            start_row: span.start_row,
            end_row: span.end_row,
        })
    }

    fn find_frame(&self, key: FrameKey) -> Option<usize> {
        self.frames.iter().position(|f| f.key == key)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn touch_frame(&mut self, pos: usize) {
        let tick = self.next_tick();
        self.frames[pos].tick = tick;
    }

    fn release_pin(&mut self, key: FrameKey) {
        let Some(pos) = self.find_frame(key) else {
            return;
        };
        let prev = self.frames[pos].pin.get();
        if prev == 0 {
            return;
        }
        self.frames[pos].pin.set(prev - 1);
        if prev == 1 {
            let len = self.frames[pos].data.len() as u64;
            let next = self.pinned_bytes.get().saturating_sub(len);
            self.pinned_bytes.set(next);
            self.stats.pinned_bytes = next;
            let tick = self.next_tick();
            self.frames[pos].tick = tick;
        }
    }

    fn release_entries(&mut self, entries: &mut Vec<PinEntry>) {
        for entry in entries.drain(..).rev() {
            self.release_pin(entry.key);
        }
    }

    fn pin_existing(&mut self, pos: usize, v: ValidatedSpan) -> PinEntry {
        let len = v.key.len;
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.bytes_requested = self.stats.bytes_requested.saturating_add(len);
        let tick = self.next_tick();
        let prev = self.frames[pos].pin.get();
        let was_unpinned = prev == 0;
        self.frames[pos].pin.set(prev.saturating_add(1));
        self.frames[pos].tick = tick;
        let pin = self.frames[pos].pin.clone();
        if was_unpinned {
            let next = self.pinned_bytes.get().saturating_add(len);
            self.pinned_bytes.set(next);
            self.stats.pinned_bytes = next;
            if next > self.stats.pinned_peak_bytes {
                self.stats.pinned_peak_bytes = next;
            }
        }
        PinEntry {
            key: v.key,
            tensor: v.tensor,
            expert: v.expert,
            start_row: v.start_row,
            end_row: v.end_row,
            cols: v.matrix.cols,
            ty: v.matrix.ty,
            len,
            pin,
        }
    }

    fn fetch_miss(
        &mut self,
        v: &ValidatedSpan,
        cancel: &dyn CancelToken,
        pin: bool,
    ) -> Result<(), PagedError> {
        let len = v.key.len;
        self.stats.misses = self.stats.misses.saturating_add(1);
        self.stats.bytes_requested = self.stats.bytes_requested.saturating_add(len);
        if self.frames.len() == self.frames.capacity() {
            self.frames
                .try_reserve(1)
                .map_err(|_| PagedError::AllocFailed {
                    needed: core::mem::size_of::<Frame>() as u64,
                })?;
        }
        // Evict unpinned frames (per `self.policy`) until the new frame fits.
        let mru = self.policy == EvictionPolicy::Mru;
        while self.stats.cache_live_bytes.saturating_add(len) > self.budget_bytes {
            let mut victim: Option<(usize, u64)> = None;
            for (i, frame) in self.frames.iter().enumerate() {
                if frame.pin.get() != 0 {
                    continue;
                }
                let better = match victim {
                    None => true,
                    Some((_, tick)) if mru => frame.tick > tick,
                    Some((_, tick)) => frame.tick < tick,
                };
                if better {
                    victim = Some((i, frame.tick));
                }
            }
            let Some((idx, _)) = victim else {
                break;
            };
            let removed = self.frames.swap_remove(idx);
            self.stats.cache_live_bytes = self
                .stats
                .cache_live_bytes
                .saturating_sub(removed.data.len() as u64);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        self.stats.frames = self.frames.len();
        if self.stats.cache_live_bytes.saturating_add(len) > self.budget_bytes {
            let pinned = self.pinned_bytes.get();
            self.stats.pinned_bytes = pinned;
            return if pinned > 0 {
                Err(PagedError::Pinned {
                    needed: pinned.saturating_add(len),
                    pinned,
                    budget: self.budget_bytes,
                })
            } else {
                Err(PagedError::BudgetTooSmall {
                    needed: len,
                    budget: self.budget_bytes,
                })
            };
        }
        if cancel.is_cancelled() {
            return Err(PagedError::Cancelled);
        }
        let len_usize =
            usize::try_from(len).map_err(|_| PagedError::AllocFailed { needed: len })?;
        let mut data = Vec::new();
        data.try_reserve_exact(len_usize)
            .map_err(|_| PagedError::AllocFailed { needed: len })?;
        data.resize(len_usize, 0);
        if cancel.is_cancelled() {
            return Err(PagedError::Cancelled);
        }
        self.stats.reads = self.stats.reads.saturating_add(1);
        self.store
            .read_exact_at(v.key.shard, v.key.start, &mut data)
            .map_err(|e| map_read_error(v.key.shard, v.key.start, len_usize, e))?;
        self.stats.bytes_read = self.stats.bytes_read.saturating_add(len);
        if len > self.stats.max_read_bytes {
            self.stats.max_read_bytes = len;
        }
        if cancel.is_cancelled() {
            return Err(PagedError::Cancelled);
        }
        let tick = self.next_tick();
        self.frames.push(Frame {
            key: v.key,
            data,
            pin: Rc::new(Cell::new(0)),
            tick,
        });
        self.stats.cache_live_bytes = self.stats.cache_live_bytes.saturating_add(len);
        self.stats.frames = self.frames.len();
        if pin {
            let pos = self.frames.len() - 1;
            self.frames[pos].pin.set(1);
            let next = self.pinned_bytes.get().saturating_add(len);
            self.pinned_bytes.set(next);
            self.stats.pinned_bytes = next;
            if next > self.stats.pinned_peak_bytes {
                self.stats.pinned_peak_bytes = next;
            }
        }
        self.update_peak_resident();
        Ok(())
    }

    fn acquire_pin_validated(
        &mut self,
        v: ValidatedSpan,
        cancel: &dyn CancelToken,
    ) -> Result<PinEntry, PagedError> {
        if cancel.is_cancelled() {
            return Err(PagedError::Cancelled);
        }
        if let Some(pos) = self.find_frame(v.key) {
            return Ok(self.pin_existing(pos, v));
        }
        self.fetch_miss(&v, cancel, true)?;
        let pin = self
            .frames
            .last()
            .map(|frame| frame.pin.clone())
            .unwrap_or_else(|| Rc::new(Cell::new(0)));
        Ok(PinEntry {
            key: v.key,
            tensor: v.tensor,
            expert: v.expert,
            start_row: v.start_row,
            end_row: v.end_row,
            cols: v.matrix.cols,
            ty: v.matrix.ty,
            len: v.key.len,
            pin,
        })
    }

    /// Validate, fetch, and pin all spans in order. Earlier spans in the same
    /// call stay pinned while later spans are fetched, so eviction triggered
    /// by a later span cannot evict an earlier one. On error/cancel every pin
    /// acquired by this call is released before returning.
    pub fn pin_rows<'p>(
        &'p mut self,
        spans: &[RowSpan],
        cancel: &dyn CancelToken,
    ) -> Result<PinnedRows<'p, 'a>, PagedError> {
        for &span in spans {
            self.validate_span(span)?;
        }
        let mut entries = core::mem::take(&mut self.lease_pool);
        entries.clear();
        if entries.try_reserve(spans.len()).is_err() {
            let needed =
                (spans.len() as u64).saturating_mul(core::mem::size_of::<PinEntry>() as u64);
            self.lease_pool = entries;
            return Err(PagedError::AllocFailed { needed });
        }
        for &span in spans {
            let v = match self.validate_span(span) {
                Ok(v) => v,
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            };
            match self.acquire_pin_validated(v, cancel) {
                Ok(entry) => entries.push(entry),
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            }
        }
        Ok(PinnedRows {
            weights: self,
            entries,
        })
    }

    /// Validate, fetch, and pin expert row spans in order. Same pin/rollback
    /// and eviction semantics as [`PagedWeights::pin_rows`]; frames are keyed
    /// by `(tensor, expert, row range)` inside the 3-D stack.
    pub fn pin_expert_rows<'p>(
        &'p mut self,
        spans: &[ExpertRowSpan],
        cancel: &dyn CancelToken,
    ) -> Result<PinnedRows<'p, 'a>, PagedError> {
        for &span in spans {
            self.validate_expert_span(span)?;
        }
        let mut entries = core::mem::take(&mut self.lease_pool);
        entries.clear();
        if entries.try_reserve(spans.len()).is_err() {
            let needed =
                (spans.len() as u64).saturating_mul(core::mem::size_of::<PinEntry>() as u64);
            self.lease_pool = entries;
            return Err(PagedError::AllocFailed { needed });
        }
        for &span in spans {
            let v = match self.validate_expert_span(span) {
                Ok(v) => v,
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            };
            match self.acquire_pin_validated(v, cancel) {
                Ok(entry) => entries.push(entry),
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            }
        }
        Ok(PinnedRows {
            weights: self,
            entries,
        })
    }

    /// Owned counterpart of [`PagedWeights::pin_rows`]: pins the spans and
    /// returns an [`OwnedPinToken`] that does not borrow the provider, so the
    /// pin can be retained across calls, timeouts and poisoned-device holds.
    /// The caller must release it with [`PagedWeights::release_owned_pins`]
    /// after confirmed completion/failure. Pinned frames cannot be evicted
    /// while the token lives.
    pub fn pin_rows_owned(
        &mut self,
        spans: &[RowSpan],
        cancel: &dyn CancelToken,
    ) -> Result<OwnedPinToken, PagedError> {
        for &span in spans {
            self.validate_span(span)?;
        }
        let mut entries = core::mem::take(&mut self.lease_pool);
        entries.clear();
        if entries.try_reserve(spans.len()).is_err() {
            let needed =
                (spans.len() as u64).saturating_mul(core::mem::size_of::<PinEntry>() as u64);
            self.lease_pool = entries;
            return Err(PagedError::AllocFailed { needed });
        }
        for &span in spans {
            let v = match self.validate_span(span) {
                Ok(v) => v,
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            };
            match self.acquire_pin_validated(v, cancel) {
                Ok(entry) => entries.push(entry),
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            }
        }
        Ok(OwnedPinToken {
            entries,
            pinned_bytes: self.pinned_bytes.clone(),
        })
    }

    /// Owned counterpart of [`PagedWeights::pin_expert_rows`] for 3-D expert
    /// row spans.
    pub fn pin_expert_rows_owned(
        &mut self,
        spans: &[ExpertRowSpan],
        cancel: &dyn CancelToken,
    ) -> Result<OwnedPinToken, PagedError> {
        for &span in spans {
            self.validate_expert_span(span)?;
        }
        let mut entries = core::mem::take(&mut self.lease_pool);
        entries.clear();
        if entries.try_reserve(spans.len()).is_err() {
            let needed =
                (spans.len() as u64).saturating_mul(core::mem::size_of::<PinEntry>() as u64);
            self.lease_pool = entries;
            return Err(PagedError::AllocFailed { needed });
        }
        for &span in spans {
            let v = match self.validate_expert_span(span) {
                Ok(v) => v,
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            };
            match self.acquire_pin_validated(v, cancel) {
                Ok(entry) => entries.push(entry),
                Err(err) => {
                    self.release_entries(&mut entries);
                    entries.clear();
                    self.lease_pool = entries;
                    return Err(err);
                }
            }
        }
        Ok(OwnedPinToken {
            entries,
            pinned_bytes: self.pinned_bytes.clone(),
        })
    }

    /// Read-only matrix view for entry `i` of an owned pin token. Returns
    /// `None` for an out-of-range/empty token. The frame remains pinned by the
    /// token and cannot be evicted while the token lives.
    pub fn token_matrix<'s>(&'s self, token: &OwnedPinToken, i: usize) -> Option<WeightMatrix<'s>> {
        let entry = token.entries.get(i)?;
        let frame = self.frames.iter().find(|frame| frame.key == entry.key)?;
        let rows = (entry.end_row - entry.start_row) as usize;
        WeightMatrix::new(entry.ty, rows, entry.cols as usize, &frame.data)
    }

    /// Releases all pins owned by `token` and returns its vector allocation to
    /// the provider's reusable lease pool. Idempotent for an already-released
    /// token.
    pub fn release_owned_pins(&mut self, token: &mut OwnedPinToken) {
        if token.entries.is_empty() {
            return;
        }
        let mut entries = core::mem::take(&mut token.entries);
        self.release_entries(&mut entries);
        entries.clear();
        self.lease_pool = entries;
    }

    /// Fetch `span` into the cache without pinning it. Checks cancellation
    /// before reading; errors never leave a partial frame in the cache.
    pub fn prefetch(&mut self, span: RowSpan, cancel: &dyn CancelToken) -> Result<(), PagedError> {
        let v = self.validate_span(span)?;
        if cancel.is_cancelled() {
            return Err(PagedError::Cancelled);
        }
        if let Some(pos) = self.find_frame(v.key) {
            self.stats.hits = self.stats.hits.saturating_add(1);
            self.stats.bytes_requested = self.stats.bytes_requested.saturating_add(v.key.len);
            self.touch_frame(pos);
            return Ok(());
        }
        self.fetch_miss(&v, cancel, false)
    }

    /// Fetch the given expert row spans into the cache without pinning them.
    /// All spans are validated before any I/O; each fetch checks cancellation
    /// and honours the configured [`EvictionPolicy`] (MoE should keep the
    /// default `Lru`). Errors never leave a partial frame in the cache.
    pub fn prefetch_expert_rows(
        &mut self,
        spans: &[ExpertRowSpan],
        cancel: &dyn CancelToken,
    ) -> Result<(), PagedError> {
        for &span in spans {
            self.validate_expert_span(span)?;
        }
        for &span in spans {
            let v = self.validate_expert_span(span)?;
            if cancel.is_cancelled() {
                return Err(PagedError::Cancelled);
            }
            if let Some(pos) = self.find_frame(v.key) {
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.bytes_requested = self.stats.bytes_requested.saturating_add(v.key.len);
                self.touch_frame(pos);
                continue;
            }
            self.fetch_miss(&v, cancel, false)?;
        }
        Ok(())
    }

    /// Fetch one expert row span into the cache without pinning it.
    pub fn prefetch_expert(
        &mut self,
        span: ExpertRowSpan,
        cancel: &dyn CancelToken,
    ) -> Result<(), PagedError> {
        self.prefetch_expert_rows(&[span], cancel)
    }

    /// Drop every cached frame. Refuses with [`PagedError::Pinned`] while any
    /// frame is pinned (in safe Rust no lease can coexist with `&mut self`).
    pub fn invalidate(&mut self) -> Result<(), PagedError> {
        let pinned = self.pinned_bytes.get();
        self.stats.pinned_bytes = pinned;
        if pinned > 0 || self.frames.iter().any(|f| f.pin.get() > 0) {
            return Err(PagedError::Pinned {
                needed: 0,
                pinned,
                budget: self.budget_bytes,
            });
        }
        self.frames.clear();
        self.stats.cache_live_bytes = 0;
        self.pinned_bytes.set(0);
        self.stats.pinned_bytes = 0;
        self.stats.frames = 0;
        Ok(())
    }
}

/// Owned pin token returned by [`PagedWeights::pin_rows_owned`] /
/// [`PagedWeights::pin_expert_rows_owned`]. The token does not borrow the
/// provider, so the pin can survive across calls and timeout/poison holds;
/// release it explicitly with [`PagedWeights::release_owned_pins`]. While the
/// token lives, the provider's eviction skips every pinned frame and
/// `invalidate` refuses with `PagedError::Pinned`.
#[derive(Debug, Default)]
pub struct OwnedPinToken {
    entries: Vec<PinEntry>,
    pinned_bytes: Rc<Cell<u64>>,
}

impl Drop for OwnedPinToken {
    fn drop(&mut self) {
        for entry in self.entries.drain(..).rev() {
            let prev = entry.pin.get();
            if prev == 0 {
                continue;
            }
            entry.pin.set(prev - 1);
            if prev == 1 {
                let next = self.pinned_bytes.get().saturating_sub(entry.len);
                self.pinned_bytes.set(next);
            }
        }
    }
}

impl OwnedPinToken {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact 2-D row span requested for entry `i`; panics if out of range.
    pub fn span(&self, i: usize) -> RowSpan {
        let e = &self.entries[i];
        RowSpan {
            tensor: TensorId(e.tensor),
            start_row: e.start_row,
            end_row: e.end_row,
        }
    }

    /// Original row number of local row 0 for entry `i`; panics if out of
    /// range.
    pub fn row_offset(&self, i: usize) -> u32 {
        self.entries[i].start_row
    }

    /// Exact expert span requested for entry `i`, or `None` for a 2-D lease.
    pub fn expert_span(&self, i: usize) -> Option<ExpertRowSpan> {
        let e = &self.entries[i];
        (e.expert != NO_EXPERT).then_some(ExpertRowSpan {
            tensor: TensorId(e.tensor),
            expert: e.expert,
            start_row: e.start_row,
            end_row: e.end_row,
        })
    }
}

/// A pinned row-range lease. The mutable borrow of the provider prevents any
/// other provider call while the lease is alive; dropping releases all pins
/// and refreshes each frame's LRU tick.
pub struct PinnedRows<'p, 'a> {
    weights: &'p mut PagedWeights<'a>,
    entries: Vec<PinEntry>,
}

impl fmt::Debug for PinnedRows<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedRows")
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl<'p, 'a> PinnedRows<'p, 'a> {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Row-tile view for span `i`: `WeightMatrix` with `rows = end-start` and
    /// the original `cols`/`ty`, backed directly by the pinned frame.
    /// Returns by value (`WeightMatrix` is a Copy view) so no unsafe or
    /// self-referential storage is needed; lifetime is tied to `&self`.
    pub fn matrix(&self, i: usize) -> WeightMatrix<'_> {
        let e = &self.entries[i];
        let frame = self
            .weights
            .frames
            .iter()
            .find(|f| f.key == e.key)
            .expect("pinned frame must remain in cache while lease is alive");
        let rows = (e.end_row - e.start_row) as usize;
        WeightMatrix::new(e.ty, rows, e.cols as usize, &frame.data)
            .expect("pinned frame shape invariant")
    }

    /// Original row number of local row 0.
    pub fn row_offset(&self, i: usize) -> u32 {
        self.entries[i].start_row
    }

    /// The exact span requested for entry `i`.
    pub fn span(&self, i: usize) -> RowSpan {
        let e = &self.entries[i];
        RowSpan {
            tensor: TensorId(e.tensor),
            start_row: e.start_row,
            end_row: e.end_row,
        }
    }

    /// The exact expert span requested for entry `i`, or `None` for a 2-D
    /// [`RowSpan`] lease.
    pub fn expert_span(&self, i: usize) -> Option<ExpertRowSpan> {
        let e = &self.entries[i];
        (e.expert != NO_EXPERT).then_some(ExpertRowSpan {
            tensor: TensorId(e.tensor),
            expert: e.expert,
            start_row: e.start_row,
            end_row: e.end_row,
        })
    }
}

impl Drop for PinnedRows<'_, '_> {
    fn drop(&mut self) {
        let mut entries = core::mem::take(&mut self.entries);
        self.weights.release_entries(&mut entries);
        entries.clear();
        self.weights.lease_pool = entries;
    }
}

fn sha256_shard(
    store: &mut dyn ShardStore,
    shard: u32,
    size: u64,
) -> Result<alloc::string::String, PagedError> {
    let buf_len = usize::try_from(size.min(READ_CHUNK as u64)).unwrap_or(READ_CHUNK);
    let mut buf = Vec::new();
    if buf_len > 0 {
        buf.try_reserve_exact(buf_len)
            .map_err(|_| PagedError::AllocFailed {
                needed: buf_len as u64,
            })?;
        buf.resize(buf_len, 0);
    }
    let mut hasher = Sha256::new();
    let mut off = 0u64;
    while off < size {
        let len = (size - off).min(READ_CHUNK as u64) as usize;
        let n = len.min(buf.len());
        store
            .read_exact_at(shard, off, &mut buf[..n])
            .map_err(|e| map_read_error(shard, off, n, e))?;
        hasher.update(&buf[..n]);
        off += n as u64;
    }
    Ok(hex(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidate_refuses_while_a_frame_is_pinned() {
        let mut provider = test_provider();
        let id = provider.header().tensor_id("m").unwrap();
        provider
            .prefetch(
                RowSpan {
                    tensor: id,
                    start_row: 0,
                    end_row: 1,
                },
                &(),
            )
            .unwrap();
        assert_eq!(provider.frames.len(), 1);
        // Simulate an active pin at the internal cache level (not reachable
        // through safe `PinnedRows` + `invalidate` together).
        provider.frames[0].pin.set(1);
        let len = provider.frames[0].data.len() as u64;
        provider.pinned_bytes.set(len);
        provider.stats.pinned_bytes = len;
        let err = provider.invalidate().unwrap_err();
        assert!(matches!(err, PagedError::Pinned { .. }));
        assert_eq!(provider.frames.len(), 1, "pinned frame must not be dropped");
        assert!(provider.stats.cache_live_bytes > 0);
        provider.frames[0].pin.set(0);
        provider.pinned_bytes.set(0);
        provider.stats.pinned_bytes = 0;
        provider.invalidate().unwrap();
        assert!(provider.frames.is_empty());
        assert_eq!(provider.stats.cache_live_bytes, 0);
    }

    fn test_provider() -> PagedWeights<'static> {
        // Minimal single-tensor F32 matrix [2 cols, 4 rows] fixture.
        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "llama");
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&kv);
        // tensor info: name "m", 2 dims, dims [2,4], F32(0), offset 0
        out.extend_from_slice(&(1u64).to_le_bytes());
        out.extend_from_slice(b"m");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for i in 0..8u32 {
            out.extend_from_slice(&((i as f32) + 0.5).to_le_bytes());
        }
        let store = MemStore {
            shards: alloc::vec![out],
        };
        PagedWeights::open(
            Box::new(store),
            CacheConfig {
                budget_bytes: 1024,
                max_frame_bytes: 1024,
            },
            &HeaderLimits::default(),
        )
        .unwrap()
    }

    fn push_kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    }

    struct MemStore {
        shards: Vec<Vec<u8>>,
    }

    impl ShardStore for MemStore {
        fn shard_count(&self) -> u32 {
            self.shards.len() as u32
        }
        fn size(&mut self, shard: u32) -> Result<u64, storage_api::StorageError> {
            self.shards
                .get(shard as usize)
                .map(|s| s.len() as u64)
                .ok_or(storage_api::StorageError::BadPath)
        }
        fn read_exact_at(
            &mut self,
            shard: u32,
            offset: u64,
            buf: &mut [u8],
        ) -> Result<(), storage_api::StorageError> {
            let data = self
                .shards
                .get(shard as usize)
                .ok_or(storage_api::StorageError::BadPath)?;
            let start = usize::try_from(offset)
                .map_err(|_| storage_api::StorageError::Corrupt(crate::SHORT_READ))?;
            let end = start
                .checked_add(buf.len())
                .ok_or(storage_api::StorageError::Corrupt(crate::SHORT_READ))?;
            if end > data.len() {
                return Err(storage_api::StorageError::Corrupt(crate::SHORT_READ));
            }
            buf.copy_from_slice(&data[start..end]);
            Ok(())
        }
    }
}
