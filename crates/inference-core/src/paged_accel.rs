//! Paged-weight accelerator execution (Phase 21 M4).
//!
//! Paged projections are prepared region by region into backend-owned memory:
//! source pages are pinned with owned tokens, only the required row tile is
//! uploaded through the additive region-prepared contract, destination and
//! host staging reservations are admitted before allocation, and execution
//! uses the same bounded-wait / M2c hold rule as resident prepared matmuls.
//! A bounded, reusable prepared-region cache may retain successful region
//! handles only when a caller-supplied measured cost table predicts reuse;
//! eviction never runs while a fence is held.

use alloc::vec::Vec;

use backend_api::{
    BackendError, Capabilities, DType, FallbackMode, FallbackPolicy, FallbackReason, GraphOp,
    MatMulActivation, OpDisposition, OpKind, PreparedRegionRequest, TensorHandle, Timeout,
};
use compute::{Backend, GgmlType};
use core::sync::atomic::AtomicU32;
use paged_weights::{
    ExpertMatrixDesc, ExpertRowSpan, MatrixDesc, OwnedPinToken, PagedError, PagedWeights, RowSpan,
    TensorId,
};
use platform_api::WorkerPool;

use crate::memory::BackendBufferClass;
use crate::weights::WeightRef;
use crate::{
    accelerator_execution_failure, backend_error_to_run_error, numerical_refusal_error, weights,
    AcceleratorConfig, AcceleratorState, BackendRunError, CpuExecutor, EmptyGraphIo,
    InferenceError, PlacementPhase, MAX_BACKENDS, PREFILL_BATCH,
};

/// Maximum number of prepared regions retained by the bounded paged cache.
pub(crate) const PAGED_RETENTION_MAX_REGIONS: usize = 64;
/// Maximum total bytes retained by the bounded paged prepared-region cache.
pub(crate) const PAGED_RETENTION_MAX_BYTES: u64 = 1024 * 1024;

/// Shared row-tile size for paged region upload/execution and planning.
/// Tiles fit `max_frame_bytes` (rounded down to a multiple of four rows when
/// possible) and never exceed the matrix rows. `None` means the provider
/// frame limit is unknown, so the whole matrix is one region.
pub(crate) fn paged_tile_rows(rows: u32, row_bytes: u32, max_frame_bytes: Option<u32>) -> u32 {
    if rows == 0 {
        return 0;
    }
    let Some(max_frame) = max_frame_bytes else {
        return rows;
    };
    let row_bytes = row_bytes.max(1) as usize;
    let max_frame = max_frame as usize;
    let mut tile = (max_frame / row_bytes).max(1);
    if tile >= 4 {
        tile = tile / 4 * 4;
    }
    u32::try_from(tile.min(rows as usize).max(1)).unwrap_or(rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegionKey {
    pub tensor: TensorId,
    /// `Some(expert)` for a 3-D expert-stack region; `None` for a 2-D matrix.
    pub expert: Option<u32>,
    pub row_start: u32,
    pub row_end: u32,
    pub rows: u32,
    pub cols: u32,
    pub weight_ty: DType,
    pub activation: MatMulActivation,
    pub class: BackendBufferClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegionSource {
    Dense(MatrixDesc),
    Expert { desc: ExpertMatrixDesc, expert: u32 },
}

impl RegionSource {
    fn rows(self) -> u32 {
        match self {
            Self::Dense(d) => d.rows,
            Self::Expert { desc, .. } => desc.rows,
        }
    }

    fn cols(self) -> u32 {
        match self {
            Self::Dense(d) => d.cols,
            Self::Expert { desc, .. } => desc.cols,
        }
    }

    fn ty(self) -> GgmlType {
        match self {
            Self::Dense(d) => d.ty,
            Self::Expert { desc, .. } => desc.ty,
        }
    }

    fn row_bytes(self) -> u32 {
        match self {
            Self::Dense(d) => d.row_bytes,
            Self::Expert { desc, .. } => desc.row_bytes,
        }
    }

    fn expert(self) -> Option<u32> {
        match self {
            Self::Dense(_) => None,
            Self::Expert { expert, .. } => Some(expert),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RetainedRegion {
    pub key: RegionKey,
    pub handle: TensorHandle,
    pub bound_bytes: u64,
    pub last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeldRegion {
    pub handle: TensorHandle,
    pub bound_bytes: u64,
    pub class: BackendBufferClass,
}

#[derive(Debug, Default)]
pub(crate) struct PagedAccelState {
    /// Phase enable flags derived from attach policy/contract eligibility.
    pub enabled_prefill: bool,
    pub enabled_decode: bool,
    /// True only when a caller-supplied measured cost table predicts reuse.
    pub retain_enabled: bool,
    pub retained: Vec<RetainedRegion>,
    pub retained_bytes: u64,
    pub tick: u64,
    /// Newly prepared destinations retained on unresolved timeout/poison
    /// holds or after a failed `free` (never overwritten/dropped; cached hits
    /// remain in `retained`).
    pub held_destinations: Vec<HeldRegion>,
    /// True after a late-completed paged hold was explicitly resolved; the
    /// backend remains poisoned for execution until detach still releases it.
    pub confirmed_released: bool,
}

impl PagedAccelState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn enabled(&self, phase: PlacementPhase) -> bool {
        match phase {
            PlacementPhase::Prefill => self.enabled_prefill,
            PlacementPhase::Decode => self.enabled_decode,
        }
    }

    /// Local paged holds outside the in-flight table (failed-free retained
    /// destinations). Active table submissions are counted by the owning
    /// `AcceleratorState::has_pending_paged_hold`.
    pub(crate) fn has_pending_hold(&self) -> bool {
        !self.held_destinations.is_empty()
    }

    pub(crate) fn prepare_retention_capacity(&mut self) -> Result<(), InferenceError> {
        if self.retained.capacity() >= PAGED_RETENTION_MAX_REGIONS {
            return Ok(());
        }
        let additional = PAGED_RETENTION_MAX_REGIONS - self.retained.len();
        if self.retained.try_reserve_exact(additional).is_err() {
            return Err(InferenceError::AllocFailed);
        }
        Ok(())
    }

    /// Pre-reserve the bounded failure/hold destination list at attach so a
    /// failed `free` never needs an infallible allocation in the hot path.
    pub(crate) fn prepare_held_capacity(&mut self) -> Result<(), InferenceError> {
        const HELD_DESTINATION_MIN_CAPACITY: usize = 8;
        if self.held_destinations.capacity() >= HELD_DESTINATION_MIN_CAPACITY {
            return Ok(());
        }
        let additional = HELD_DESTINATION_MIN_CAPACITY - self.held_destinations.len();
        if self
            .held_destinations
            .try_reserve_exact(additional)
            .is_err()
        {
            return Err(InferenceError::AllocFailed);
        }
        Ok(())
    }

    pub(crate) fn retained_regions(&self) -> usize {
        self.retained.len()
    }

    pub(crate) fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }
}

/// Contract/dtype eligibility for a paged matrix, matching the resident
/// `weight_contract_reason` rules.
pub(crate) fn paged_contract(
    caps: &Capabilities,
    config: &AcceleratorConfig,
    ty: GgmlType,
) -> Option<(DType, MatMulActivation)> {
    if !caps.supports_op(OpKind::MatMul) || !caps.supports_device_buffers {
        return None;
    }
    let (weight_ty, activation) = match ty {
        GgmlType::F32 => {
            if !(config.allow_f32_matmul && config.allow_numeric_change) {
                return None;
            }
            (DType::F32, MatMulActivation::F32)
        }
        GgmlType::Q8_0 => {
            if !(caps.q8_0_f32_activation
                && config.allow_q8_0_f32_matmul
                && config.allow_numeric_change)
            {
                return None;
            }
            (DType::Q8_0, MatMulActivation::F32)
        }
        GgmlType::F16
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0 => return None,
    };
    if !caps.supports_weight(weight_ty)
        || !caps.supports_activation(DType::F32)
        || !caps.supports_matmul_contract(weight_ty, activation)
    {
        return None;
    }
    Some((weight_ty, activation))
}

fn pin_run_error(err: PagedError) -> BackendRunError {
    match err {
        PagedError::Cancelled => BackendRunError::SubmissionRejected,
        PagedError::Pinned { .. } | PagedError::BudgetTooSmall { .. } => {
            BackendRunError::AdmissionRefused
        }
        _ => BackendRunError::SubmissionRejected,
    }
}

fn release_optional_pin(provider: &mut PagedWeights<'_>, token: &mut Option<OwnedPinToken>) {
    if let Some(mut token) = token.take() {
        provider.release_owned_pins(&mut token);
    }
}

fn fail_reason(err: BackendRunError) -> InferenceError {
    accelerator_execution_failure(err.reason())
}

impl AcceleratorState {
    fn release_paged_inflight_slot(&mut self, slot: usize, provider: &mut PagedWeights<'_>) {
        if let Some(mut token) = self.complete_inflight_slot(slot) {
            provider.release_owned_pins(&mut token);
        }
    }

    fn note_poison(&mut self, err: BackendError) {
        if matches!(err, BackendError::Poisoned | BackendError::Timeout { .. }) {
            self.poisoned = true;
        }
    }

    fn track_held_destination(&mut self, region: HeldRegion) {
        self.poisoned = true;
        if self.paged.held_destinations.try_reserve(1).is_err() {
            // The handle cannot be dropped safely; retain it in the list when
            // possible. Capacity is pre-reserved at attach for normal failures.
            return;
        }
        self.paged.held_destinations.push(region);
    }

    fn free_new_region(
        &mut self,
        handle: TensorHandle,
        bound: u64,
        class: BackendBufferClass,
    ) -> Result<(), BackendError> {
        match self.backend.free(handle) {
            Ok(()) => {
                self.release_charge(class, bound);
                Ok(())
            }
            Err(err) => {
                self.poisoned = true;
                self.track_held_destination(HeldRegion {
                    handle,
                    bound_bytes: bound,
                    class,
                });
                Err(err)
            }
        }
    }

    fn retain_region(&mut self, key: RegionKey, handle: TensorHandle, bound: u64) {
        let class = self.prepared_class;
        if !self.paged.retain_enabled {
            if let Err(err) = self.free_new_region(handle, bound, class) {
                let _ = err;
            }
            return;
        }
        while self.paged.retained.len() >= PAGED_RETENTION_MAX_REGIONS
            || self.paged.retained_bytes.saturating_add(bound) > PAGED_RETENTION_MAX_BYTES
        {
            if self.paged.retained.is_empty() {
                break;
            }
            let mut victim = 0usize;
            for (i, region) in self.paged.retained.iter().enumerate().skip(1) {
                if region.last_used < self.paged.retained[victim].last_used {
                    victim = i;
                }
            }
            let removed = self.paged.retained.remove(victim);
            match self.backend.free(removed.handle) {
                Ok(()) => {
                    self.paged.retained_bytes = self
                        .paged
                        .retained_bytes
                        .saturating_sub(removed.bound_bytes);
                    self.release_charge(removed.key.class, removed.bound_bytes);
                }
                Err(_) => {
                    self.poisoned = true;
                    let at = victim.min(self.paged.retained.len());
                    self.paged.retained.insert(at, removed);
                    self.track_held_destination(HeldRegion {
                        handle,
                        bound_bytes: bound,
                        class,
                    });
                    return;
                }
            }
        }
        if self.paged.retained.len() >= PAGED_RETENTION_MAX_REGIONS
            || self.paged.retained_bytes.saturating_add(bound) > PAGED_RETENTION_MAX_BYTES
            || self.paged.retained.try_reserve(1).is_err()
        {
            let _ = self.free_new_region(handle, bound, class);
            return;
        }
        let last_used = self.paged.next_tick();
        self.paged.retained.push(RetainedRegion {
            key,
            handle,
            bound_bytes: bound,
            last_used,
        });
        self.paged.retained_bytes = self.paged.retained_bytes.saturating_add(bound);
    }

    /// Frees cached/held paged destination handles. Charge release happens
    /// only after the backend confirms `free`.
    pub(crate) fn release_paged_handles(&mut self) -> Result<(u32, u64), BackendError> {
        let mut freed = 0u32;
        let mut released = 0u64;
        let mut first_err: Option<BackendError> = None;
        let mut i = 0usize;
        while i < self.paged.retained.len() {
            let region = self.paged.retained[i];
            match self.backend.free(region.handle) {
                Ok(()) => {
                    freed = freed.saturating_add(1);
                    self.paged.retained.remove(i);
                    self.paged.retained_bytes =
                        self.paged.retained_bytes.saturating_sub(region.bound_bytes);
                    self.release_charge(region.key.class, region.bound_bytes);
                    released = released.saturating_add(region.bound_bytes);
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    i += 1;
                }
            }
        }
        let mut i = 0usize;
        while i < self.paged.held_destinations.len() {
            let held = self.paged.held_destinations[i];
            match self.backend.free(held.handle) {
                Ok(()) => {
                    freed = freed.saturating_add(1);
                    self.paged.held_destinations.remove(i);
                    self.release_charge(held.class, held.bound_bytes);
                    released = released.saturating_add(held.bound_bytes);
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    i += 1;
                }
            }
        }
        if let Some(err) = first_err {
            self.poisoned = true;
            return Err(err);
        }
        Ok((freed, released))
    }

    /// Executes one prepared row region `[row_start, row_end)` of `tensor`
    /// for `tokens` activation rows. `input` is token-major `[tokens, cols]`;
    /// `out` is token-major `[tokens, full_rows]` and only the selected row
    /// columns are written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_paged_region(
        &mut self,
        provider: &mut PagedWeights<'_>,
        tensor: TensorId,
        desc: MatrixDesc,
        node: u32,
        row_start: u32,
        row_end: u32,
        tokens: usize,
        input: &[f32],
        out: &mut [f32],
        full_rows: usize,
    ) -> Result<(), BackendRunError> {
        self.execute_paged_region_source(
            provider,
            tensor,
            RegionSource::Dense(desc),
            node,
            row_start,
            row_end,
            tokens,
            input,
            out,
            full_rows,
        )
    }

    /// Executes one prepared row region `[row_start, row_end)` of expert
    /// `expert` inside a 3-D expert stack through the same pin/region/in-flight
    /// path as [`Self::execute_paged_region`]. The expert index is part of the
    /// retained-region key so equal row ranges from different experts never
    /// alias.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_paged_expert_region(
        &mut self,
        provider: &mut PagedWeights<'_>,
        tensor: TensorId,
        desc: ExpertMatrixDesc,
        expert: u32,
        node: u32,
        row_start: u32,
        row_end: u32,
        tokens: usize,
        input: &[f32],
        out: &mut [f32],
        full_rows: usize,
    ) -> Result<(), BackendRunError> {
        if expert >= desc.n_expert {
            return Err(BackendRunError::SubmissionRejected);
        }
        self.execute_paged_region_source(
            provider,
            tensor,
            RegionSource::Expert { desc, expert },
            node,
            row_start,
            row_end,
            tokens,
            input,
            out,
            full_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_paged_region_source(
        &mut self,
        provider: &mut PagedWeights<'_>,
        tensor: TensorId,
        source: RegionSource,
        node: u32,
        row_start: u32,
        row_end: u32,
        tokens: usize,
        input: &[f32],
        out: &mut [f32],
        full_rows: usize,
    ) -> Result<(), BackendRunError> {
        let rows = source.rows();
        let cols_u32 = source.cols();
        let ty = source.ty();
        let row_bytes = source.row_bytes();
        if self.poisoned {
            return Err(BackendRunError::Poisoned);
        }
        if !self.inflight_table.has_free_slot() {
            return Err(BackendRunError::AdmissionRefused);
        }
        if row_start >= row_end || row_end > rows || rows == 0 || cols_u32 == 0 {
            return Err(BackendRunError::SubmissionRejected);
        }
        let caps = self.backend.capabilities();
        let Some((weight_ty, activation)) = paged_contract(&caps, &self.config, ty) else {
            return Err(BackendRunError::UnsupportedDType);
        };
        let cols = cols_u32 as usize;
        let region_rows = (row_end - row_start) as usize;
        if tokens == 0
            || tokens > PREFILL_BATCH
            || tokens > caps.max_batch_tokens as usize
            || cols > caps.max_dim as usize
            || u64::from(rows) > u64::from(caps.max_dim)
        {
            return Err(BackendRunError::ExceedsLimit);
        }
        let Some(expected_input) = tokens.checked_mul(cols) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        if input.len() < expected_input {
            return Err(BackendRunError::SubmissionRejected);
        }
        let Some(expected_output) = tokens.checked_mul(full_rows) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        if out.len() != expected_output || (row_end as usize) > full_rows {
            return Err(BackendRunError::SubmissionRejected);
        }
        let Some(input_bytes) = (tokens as u64)
            .checked_mul(cols as u64)
            .and_then(|v| v.checked_mul(4))
        else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Some(out_bytes) = (tokens as u64)
            .checked_mul(region_rows as u64)
            .and_then(|v| v.checked_mul(4))
        else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Ok(input_len) = usize::try_from(input_bytes) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Ok(output_len) = usize::try_from(out_bytes) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Some(input_handle) = self.activation_input else {
            return Err(BackendRunError::DeviceBufferUnavailable);
        };
        let Some(output_handle) = self.activation_output else {
            return Err(BackendRunError::DeviceBufferUnavailable);
        };
        if input_handle.len_bytes < input_bytes
            || output_handle.len_bytes < out_bytes
            || input_len > self.host_input_staging.len()
            || output_len > self.host_output_staging.len()
        {
            return Err(BackendRunError::DeviceBufferUnavailable);
        }
        let Some(source_len_bytes) =
            u64::from(row_end - row_start).checked_mul(u64::from(row_bytes))
        else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let request = PreparedRegionRequest {
            weight_ty,
            activation,
            rows,
            cols: cols_u32,
            row_start,
            row_end,
            source_len_bytes,
        };
        let key = RegionKey {
            tensor,
            expert: source.expert(),
            row_start,
            row_end,
            rows,
            cols: cols_u32,
            weight_ty,
            activation,
            class: self.prepared_class,
        };

        let mut token: Option<OwnedPinToken> = None;
        let hit_index = self.paged.retained.iter().position(|r| r.key == key);
        let (handle, bound, from_cache) = if let Some(index) = hit_index {
            // Retained hit: region is already in backend memory; do not pin,
            // fetch or read the source rows from storage.
            let region = self.paged.retained[index];
            let tick = self.paged.next_tick();
            self.paged.retained[index].last_used = tick;
            (region.handle, region.bound_bytes, true)
        } else {
            // Miss: pin the source row region for the whole upload/submit/wait
            // lifetime before admitting/preparing the destination region.
            let pinned = match source {
                RegionSource::Dense(_) => provider
                    .pin_rows_owned(
                        &[RowSpan {
                            tensor,
                            start_row: row_start,
                            end_row: row_end,
                        }],
                        &(),
                    )
                    .map_err(pin_run_error)?,
                RegionSource::Expert { expert, .. } => provider
                    .pin_expert_rows_owned(
                        &[ExpertRowSpan {
                            tensor,
                            expert,
                            start_row: row_start,
                            end_row: row_end,
                        }],
                        &(),
                    )
                    .map_err(pin_run_error)?,
            };
            token = Some(pinned);
            let bound = match self.backend.prepared_region_bytes(&request) {
                Ok(bound) if bound > 0 => bound,
                Ok(_) => {
                    release_optional_pin(provider, &mut token);
                    return Err(BackendRunError::SubmissionRejected);
                }
                Err(err) => {
                    release_optional_pin(provider, &mut token);
                    self.note_poison(err);
                    return Err(backend_error_to_run_error(err));
                }
            };
            if !self.reserve_charge(self.prepared_class, bound) {
                release_optional_pin(provider, &mut token);
                return Err(BackendRunError::AdmissionRefused);
            }
            let prepared = match token
                .as_ref()
                .and_then(|pinned| provider.token_matrix(pinned, 0))
            {
                Some(matrix)
                    if matrix.rows() == region_rows
                        && matrix.cols() == cols
                        && matrix.data().len() as u64 == source_len_bytes =>
                {
                    self.backend.prepare_weight_region(&request, matrix.data())
                }
                _ => Err(BackendError::InvalidArgument(
                    "pinned region shape does not match request",
                )),
            };
            match prepared {
                Ok(handle) if handle.len_bytes == bound => (handle, bound, false),
                Ok(handle) => {
                    let _ = self.free_new_region(handle, bound, self.prepared_class);
                    release_optional_pin(provider, &mut token);
                    return Err(BackendRunError::SubmissionRejected);
                }
                Err(err) => {
                    self.release_charge(self.prepared_class, bound);
                    self.note_poison(err);
                    release_optional_pin(provider, &mut token);
                    return Err(backend_error_to_run_error(err));
                }
            }
        };

        // Copy activation input to host staging and upload before submitting.
        for (dst, &value) in self.host_input_staging[..input_len]
            .chunks_exact_mut(4)
            .zip(&input[..expected_input])
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let staging_in = core::mem::take(&mut self.host_input_staging);
        let write_result = self
            .backend
            .write(input_handle, 0, &staging_in[..input_len]);
        self.host_input_staging = staging_in;
        if let Err(err) = write_result {
            if !from_cache {
                let _ = self.free_new_region(handle, bound, self.prepared_class);
            }
            release_optional_pin(provider, &mut token);
            self.note_poison(err);
            return Err(backend_error_to_run_error(err));
        }

        let handles = [Some(handle), Some(input_handle), Some(output_handle), None];
        let Some(inflight_slot) = self.begin_inflight(
            node,
            &handles,
            bound,
            input_bytes,
            out_bytes,
            input_bytes,
            out_bytes,
            &mut token,
        ) else {
            if !from_cache {
                let _ = self.free_new_region(handle, bound, self.prepared_class);
            }
            release_optional_pin(provider, &mut token);
            return Err(BackendRunError::AdmissionRefused);
        };
        let Ok(tokens_u32) = u32::try_from(tokens) else {
            self.release_paged_inflight_slot(inflight_slot, provider);
            if !from_cache {
                let _ = self.free_new_region(handle, bound, self.prepared_class);
            }
            return Err(BackendRunError::ExceedsLimit);
        };
        let region_rows_u32 = row_end - row_start;
        let op = GraphOp::MatMulPrepared {
            weight: handle,
            weight_ty,
            activation,
            rows: region_rows_u32,
            cols: cols_u32,
            row_start: 0,
            row_end: region_rows_u32,
            tokens: tokens_u32,
            x: input_handle,
            q8: None,
            out: output_handle,
        };
        let submission =
            match self
                .backend
                .submit_op(&op, &mut EmptyGraphIo, FallbackPolicy::DISABLED)
            {
                Ok(submission) => submission,
                Err(err) => {
                    self.release_paged_inflight_slot(inflight_slot, provider);
                    if !from_cache {
                        let _ = self.free_new_region(handle, bound, self.prepared_class);
                    }
                    self.note_poison(err);
                    return Err(backend_error_to_run_error(err));
                }
            };
        self.set_inflight_fence(inflight_slot, submission.fence);
        let dispositions_ok = submission.report.dispositions.is_empty()
            || (submission.report.dispositions.len() == 1
                && submission.report.dispositions[0] == OpDisposition::Backend);
        let report_ok = submission.report.backend_ops == 1
            && submission.report.fallback_ops == 0
            && !submission.report.numerical_change
            && dispositions_ok;
        let max_wait_ticks = self.config.max_wait_ticks;
        if !report_ok {
            if let Err(err) = self
                .backend
                .wait(submission.fence, Timeout::ticks(max_wait_ticks))
            {
                return Err(self.finish_wait_error(
                    submission.fence,
                    err,
                    handle,
                    bound,
                    from_cache,
                ));
            }
            self.release_paged_inflight_slot(inflight_slot, provider);
            if !from_cache {
                let _ = self.free_new_region(handle, bound, self.prepared_class);
            }
            return Err(BackendRunError::SubmissionRejected);
        }
        match self
            .backend
            .wait(submission.fence, Timeout::ticks(max_wait_ticks))
        {
            Ok(()) => self.release_paged_inflight_slot(inflight_slot, provider),
            Err(err) => {
                return Err(self.finish_wait_error(
                    submission.fence,
                    err,
                    handle,
                    bound,
                    from_cache,
                ));
            }
        }
        let mut staging_out = core::mem::take(&mut self.host_output_staging);
        let read_result = self
            .backend
            .read(output_handle, 0, &mut staging_out[..output_len]);
        self.host_output_staging = staging_out;
        if let Err(err) = read_result {
            if !from_cache {
                let _ = self.free_new_region(handle, bound, self.prepared_class);
            }
            release_optional_pin(provider, &mut token);
            self.note_poison(err);
            return Err(backend_error_to_run_error(err));
        }
        for t in 0..tokens {
            for r in 0..region_rows {
                let src = (t * region_rows + r) * 4;
                let bytes = &self.host_output_staging[src..src + 4];
                let dst = t * full_rows + row_start as usize + r;
                out[dst] = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
        }
        // Confirmed completion released the source pin in the table slot.
        if !from_cache {
            self.retain_region(key, handle, bound);
        }
        Ok(())
    }

    fn finish_wait_error(
        &mut self,
        fence: backend_api::FenceId,
        err: BackendError,
        handle: TensorHandle,
        bound: u64,
        from_cache: bool,
    ) -> BackendRunError {
        let run_err = self.resolve_wait_error(fence, err);
        if self.has_pending_paged_hold() {
            // Never assume the device stopped: retain source pin, destination
            // handle and charges until confirmed completion/quarantine.
            if !from_cache {
                self.track_held_destination(HeldRegion {
                    handle,
                    bound_bytes: bound,
                    class: self.prepared_class,
                });
            }
        } else if !from_cache {
            let _ = self.free_new_region(handle, bound, self.prepared_class);
        }
        run_err
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_expert_matvec(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    provider: Option<&mut PagedWeights<'_>>,
    tensor: TensorId,
    desc: ExpertMatrixDesc,
    expert: u16,
    node: u32,
    hook: &mut dyn FnMut(usize) -> bool,
    x: &[f32],
    xq: Option<&[u8]>,
    out: &mut [f32],
) -> Result<(), InferenceError> {
    if u32::from(expert) >= desc.n_expert {
        return Err(InferenceError::Model(
            model_format::GgufError::BadTensorShape,
        ));
    }
    if out.len() != desc.rows as usize {
        return Err(InferenceError::Model(
            model_format::GgufError::BadTensorShape,
        ));
    }
    let Some(provider) = provider else {
        return Err(InferenceError::Model(
            model_format::GgufError::InvalidConfig("paged weights require a provider"),
        ));
    };
    let tile = paged_tile_rows(desc.rows, desc.row_bytes, Some(provider.max_frame_bytes()));
    let mut start = 0u32;
    while start < desc.rows {
        if !hook(node as usize) {
            return Err(InferenceError::Cancelled);
        }
        let end = start.saturating_add(tile).min(desc.rows);
        let lease = provider
            .pin_expert_rows(
                &[ExpertRowSpan {
                    tensor,
                    expert: u32::from(expert),
                    start_row: start,
                    end_row: end,
                }],
                &(),
            )
            .map_err(weights::map_paged_error)?;
        let w = lease.matrix(0);
        let rows = (end - start) as usize;
        exec.matmul(
            &w,
            x,
            xq,
            None,
            1,
            0..rows,
            &mut out[start as usize..end as usize],
        );
        start = end;
    }
    Ok(())
}

/// Runs one selected-expert paged matvec through the region-prepared
/// accelerator path when the attached backend/phase/contract is eligible and
/// otherwise uses the unchanged CPU row-tiled expert driver. f32 exact and
/// Q8_0 f32-activation contract/refusal/fallback rules match
/// [`paged_matmul_weight`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_expert_matvec(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    mut provider: Option<&mut PagedWeights<'_>>,
    accelerator: Option<&mut AcceleratorState>,
    phase: PlacementPhase,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
    node: u32,
    hook: &mut dyn FnMut(usize) -> bool,
    tensor: TensorId,
    desc: ExpertMatrixDesc,
    expert: u16,
    x: &[f32],
    xq: Option<&[u8]>,
    out: &mut [f32],
) -> Result<(), InferenceError> {
    if u32::from(expert) >= desc.n_expert {
        return Err(InferenceError::Model(
            model_format::GgufError::BadTensorShape,
        ));
    }
    if out.len() != desc.rows as usize {
        return Err(InferenceError::Model(
            model_format::GgufError::BadTensorShape,
        ));
    }
    if let Some(accel) = accelerator {
        let caps = accel.backend.capabilities();
        let config = accel.config;
        if paged_contract(&caps, &config, desc.ty).is_some() && accel.paged.enabled(phase) {
            let limit_exceeded = desc.rows as usize != out.len()
                || desc.cols as usize > caps.max_dim as usize
                || u64::from(desc.rows) > u64::from(caps.max_dim);
            if limit_exceeded {
                if desc.ty == GgmlType::Q8_0 {
                    return Err(numerical_refusal_error());
                }
                if config.fallback.mode == FallbackMode::PerOp {
                    exec.counters()
                        .record_fallback(OpKind::MatMul, FallbackReason::ExceedsLimit);
                    return cpu_paged_expert_matvec(
                        exec, provider, tensor, desc, expert, node, hook, x, xq, out,
                    );
                }
                return Err(accelerator_execution_failure(FallbackReason::ExceedsLimit));
            }
            if accel.poisoned {
                if desc.ty == GgmlType::Q8_0 {
                    if config.fallback.mode == FallbackMode::PerOp {
                        return Err(numerical_refusal_error());
                    }
                    return Err(fail_reason(BackendRunError::Poisoned));
                }
                if config.fallback.mode == FallbackMode::PerOp {
                    exec.counters()
                        .record_fallback(OpKind::MatMul, FallbackReason::BackendPoisoned);
                    return cpu_paged_expert_matvec(
                        exec, provider, tensor, desc, expert, node, hook, x, xq, out,
                    );
                }
                return Err(fail_reason(BackendRunError::Poisoned));
            }
            let fell_back = {
                let Some(provider_ref) = provider.as_deref_mut() else {
                    return cpu_paged_expert_matvec(
                        exec, None, tensor, desc, expert, node, hook, x, xq, out,
                    );
                };
                let tile = paged_tile_rows(
                    desc.rows,
                    desc.row_bytes,
                    Some(provider_ref.max_frame_bytes()),
                );
                let mut start = 0u32;
                let mut fell_back = false;
                while start < desc.rows {
                    if !hook(node as usize) {
                        return Err(InferenceError::Cancelled);
                    }
                    let end = start.saturating_add(tile).min(desc.rows);
                    let result = accel.execute_paged_expert_region(
                        &mut *provider_ref,
                        tensor,
                        desc,
                        u32::from(expert),
                        node,
                        start,
                        end,
                        1,
                        x,
                        out,
                        desc.rows as usize,
                    );
                    match result {
                        Ok(()) => {
                            exec.record(OpKind::MatMul);
                            if node_ops.len() > 1 {
                                node_ops[1] = node_ops[1].saturating_add(1);
                            }
                            if matmul_ops.len() > 1 {
                                matmul_ops[1] = matmul_ops[1].saturating_add(1);
                            }
                        }
                        Err(err) => {
                            let reason = err.reason();
                            if desc.ty == GgmlType::Q8_0 {
                                if config.fallback.mode == FallbackMode::PerOp {
                                    return Err(numerical_refusal_error());
                                }
                                return Err(accelerator_execution_failure(reason));
                            }
                            if config.fallback.mode == FallbackMode::PerOp {
                                exec.counters().record_fallback(OpKind::MatMul, reason);
                                fell_back = true;
                                break;
                            }
                            return Err(accelerator_execution_failure(reason));
                        }
                    }
                    start = end;
                }
                fell_back
            };
            if !fell_back {
                return Ok(());
            }
        }
    }
    cpu_paged_expert_matvec(exec, provider, tensor, desc, expert, node, hook, x, xq, out)
}

/// Shared direct-dispatch paged matmul: routes an eligible paged projection
/// row-tile-by-row-tile through the region-prepared accelerator contract, or
/// falls back to the unchanged CPU row-tiled driver when the accelerator is
/// absent/disabled/not eligible for this phase.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_matmul_weight(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    provider: Option<&mut PagedWeights<'_>>,
    accelerator: Option<&mut AcceleratorState>,
    phase: PlacementPhase,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
    w: &WeightRef<'_>,
    layer_idx: usize,
    hook: &mut dyn FnMut(usize) -> bool,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: usize,
    out: &mut [f32],
    staging: &[AtomicU32],
) -> Result<(), InferenceError> {
    let WeightRef::Paged { id, desc } = w else {
        return weights::matmul_weight(
            exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
        );
    };
    let Some(accelerator) = accelerator else {
        return weights::matmul_weight(
            exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
        );
    };
    let caps = accelerator.backend.capabilities();
    let Some(_contract) = paged_contract(&caps, &accelerator.config, desc.ty) else {
        return weights::matmul_weight(
            exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
        );
    };
    if !accelerator.paged.enabled(phase) {
        return weights::matmul_weight(
            exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
        );
    }
    let limit_exceeded = tokens == 0
        || tokens > PREFILL_BATCH
        || tokens > caps.max_batch_tokens as usize
        || rows != desc.rows as usize
        || desc.cols as usize > caps.max_dim as usize
        || u64::from(desc.rows) > u64::from(caps.max_dim);
    if limit_exceeded {
        if desc.ty == GgmlType::Q8_0 {
            return Err(numerical_refusal_error());
        }
        if accelerator.config.fallback.mode == FallbackMode::PerOp {
            exec.counters()
                .record_fallback(OpKind::MatMul, FallbackReason::ExceedsLimit);
            return weights::matmul_weight(
                exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
            );
        }
        return Err(accelerator_execution_failure(FallbackReason::ExceedsLimit));
    }
    if accelerator.poisoned {
        if desc.ty == GgmlType::Q8_0 {
            if accelerator.config.fallback.mode == FallbackMode::PerOp {
                return Err(numerical_refusal_error());
            }
            return Err(fail_reason(BackendRunError::Poisoned));
        }
        if accelerator.config.fallback.mode == FallbackMode::PerOp {
            exec.counters()
                .record_fallback(OpKind::MatMul, FallbackReason::BackendPoisoned);
            return weights::matmul_weight(
                exec, pool, provider, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
            );
        }
        return Err(fail_reason(BackendRunError::Poisoned));
    }
    let Some(provider_ref) = provider else {
        return weights::matmul_weight(
            exec, pool, None, w, layer_idx, hook, x, xq, xq_k, tokens, rows, out, staging,
        );
    };
    let tile = paged_tile_rows(
        desc.rows,
        desc.row_bytes,
        Some(provider_ref.max_frame_bytes()),
    );
    let mut start = 0u32;
    while start < desc.rows {
        let end = start.saturating_add(tile).min(desc.rows);
        if !hook(layer_idx) {
            return Err(InferenceError::Cancelled);
        }
        let result = accelerator.execute_paged_region(
            &mut *provider_ref,
            *id,
            *desc,
            layer_idx as u32,
            start,
            end,
            tokens,
            x,
            out,
            rows,
        );
        match result {
            Ok(()) => {
                for _ in 0..tokens {
                    exec.record(OpKind::MatMul);
                }
                if node_ops.len() > 1 {
                    node_ops[1] = node_ops[1].saturating_add(1);
                }
                if matmul_ops.len() > 1 {
                    matmul_ops[1] = matmul_ops[1].saturating_add(tokens as u64);
                }
            }
            Err(err) => {
                let reason = err.reason();
                if desc.ty == GgmlType::Q8_0 {
                    if accelerator.config.fallback.mode == FallbackMode::PerOp {
                        return Err(numerical_refusal_error());
                    }
                    return Err(accelerator_execution_failure(reason));
                }
                if accelerator.config.fallback.mode == FallbackMode::PerOp {
                    exec.counters().record_fallback(OpKind::MatMul, reason);
                    return weights::matmul_weight(
                        exec,
                        pool,
                        Some(&mut *provider_ref),
                        w,
                        layer_idx,
                        hook,
                        x,
                        xq,
                        xq_k,
                        tokens,
                        rows,
                        out,
                        staging,
                    );
                }
                return Err(accelerator_execution_failure(reason));
            }
        }
        start = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_region_key_includes_expert_index_for_same_tensor_rows() {
        let base = RegionKey {
            tensor: TensorId(7),
            expert: None,
            row_start: 0,
            row_end: 4,
            rows: 16,
            cols: 32,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            class: BackendBufferClass::CpuPrepared,
        };
        let expert1 = RegionKey {
            expert: Some(1),
            ..base
        };
        let expert2 = RegionKey {
            expert: Some(2),
            ..base
        };
        assert_ne!(expert1, expert2);
        assert_ne!(expert1, base);
        assert_ne!(expert2, base);
    }
}
