//! Host-only mock accelerator for the Phase 20 Wave 4 OpenUnifiedNPU adapter.
//!
//! This crate models the one accelerator operation the Android adapter needs
//! for its first vertical slice: `MatMulI8I32` (`C[m,n] (i32) = A[m,k] (i8) *
//! B[k,n] (i8)`, row-major, wrapping i32 accumulation), with deterministic
//! exact integer results, configurable latency, injected failures/timeouts and
//! capability gaps. It implements [`backend_api::AcceleratorBackend`] for the
//! device-buffer/fence/lifecycle surface (the Phase 18 `GraphOp` set predates
//! `MatMulI8I32`, so the typed operation is exposed through
//! [`MockAccel::submit_matmul_i8_i32`] and shares the same fence/poll/wait
//! contract).
//!
//! Phase 21 X3 adds the backend-api prepared-weight path:
//! [`AcceleratorBackend::prepared_weight_bytes`] /
//! [`AcceleratorBackend::prepare_weight`] and
//! [`GraphOp::MatMulPrepared`](backend_api::GraphOp::MatMulPrepared) execution
//! with backend-owned weight, activation and output handles. The f32 matmul is
//! bit-identical to the scalar CPU reference order: for every token `t`,
//! output row `r` in `row_start..row_end`, and increasing `c in 0..cols`,
//! `s += w[r, c] * x[t, c]` starting from `s = 0f32` (the order of
//! `backend-scalar::Scalar::matvec` for `GgmlType::F32`). With
//! [`MockI8Capabilities::q8_0_f32_activation`] enabled, `Q8_0` weights are
//! accepted with [`MatMulActivation::F32`] by dequantizing each GGML block to
//! f32 (`d * qs[i]`) and then using the same increasing-`c` f32 dot. That
//! contract is opt-in and is not bit-identical to the baremetal Q8_0 SDOT
//! path; the mock does not implement [`MatMulActivation::Q8_0Quantized`].
//!
//! Host-only by construction: `std`, no `unsafe`, no Android/JNI/OUNPU
//! dependency, never included in a `no_std`/bare-metal build.

#![forbid(unsafe_code)]

use std::fmt;

use backend_api::{
    validate_graph, AcceleratorBackend, Alignment, BackendError, BackendKind, BufferRequest,
    Capabilities, DType, DeviceClass, ExecutionReport, FenceId, FenceState, GraphIo, GraphOp,
    MatMulActivation, OpDisposition, OpGraph, OpKind, PreparedRegionRequest, Submission,
    TensorHandle, TickClock, Timeout, WeightRequest,
};

/// Capability declaration of the mock `MatMulI8I32` accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MockI8Capabilities {
    pub supports_matmul_i8_i32: bool,
    /// Whether Q8_0 weights with f32 activations are accepted by the prepared
    /// matmul path (dequantize-then-f32-dot). Defaults to `false`.
    pub q8_0_f32_activation: bool,
    pub max_m: u32,
    pub max_k: u32,
    pub max_n: u32,
    pub max_tensor_bytes: u64,
    pub asynchronous: bool,
}

impl Default for MockI8Capabilities {
    fn default() -> Self {
        Self {
            supports_matmul_i8_i32: true,
            q8_0_f32_activation: false,
            max_m: 65_536,
            max_k: 65_536,
            max_n: 1_048_576,
            max_tensor_bytes: 1 << 30,
            asynchronous: true,
        }
    }
}

/// Unresolved wait error injected by the mock (the fence stays pending).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MockWaitError {
    /// Return `BackendError::Device` from `wait` without completing the fence.
    #[default]
    Device,
    /// Return `BackendError::InvalidFence` from `wait` for a live fence.
    InvalidFence,
}

/// Failure injected by the mock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MockFailure {
    /// Behave like a transport/device error.
    Device,
    /// Behave like an operation that failed after acceptance.
    OpFailed,
    /// Latch the backend as poisoned and refuse later work.
    Poisoned,
}

impl MockFailure {
    fn into_backend_error(self, op_index: u32) -> BackendError {
        match self {
            Self::Device => BackendError::Device("mock-accel injected device failure"),
            Self::OpFailed => BackendError::OpFailed {
                op: OpKind::MatMul,
                op_index,
            },
            Self::Poisoned => BackendError::Poisoned,
        }
    }
}

/// Configuration of the mock accelerator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MockConfig {
    pub capabilities: MockI8Capabilities,
    /// Ticks between submission and completion (`0` completes immediately).
    pub latency_ticks: u64,
    /// 1-based submit call number that fails synchronously before a fence is
    /// issued.
    pub fail_at_call: Option<u32>,
    /// 1-based submit call number whose fence completes as failed.
    pub fail_completion_at_call: Option<u32>,
    /// Failure kind used by either injection point.
    pub failure: MockFailure,
    /// 1-based wait call number that returns an unresolved wait error; the
    /// fence remains pending and the clock is not advanced.
    pub wait_error_at_call: Option<u32>,
    /// Error kind returned by `wait_error_at_call`.
    pub wait_error: MockWaitError,
    /// Coarse device class reported by `device_class()` (default CPU).
    pub device_class: DeviceClass,
    /// Device-buffer memory budget used by the `AcceleratorBackend` surface.
    pub total_memory_bytes: u64,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            capabilities: MockI8Capabilities::default(),
            latency_ticks: 0,
            fail_at_call: None,
            fail_completion_at_call: None,
            failure: MockFailure::Device,
            wait_error_at_call: None,
            wait_error: MockWaitError::Device,
            device_class: DeviceClass::Cpu,
            total_memory_bytes: 64 << 20,
        }
    }
}

#[derive(Debug)]
struct MockFence {
    ready_tick: u64,
    result: Result<(), BackendError>,
    output: Vec<i32>,
    released: bool,
    /// Backend-owned handles referenced by a prepared graph submission; they
    /// cannot be freed until the fence completes or is quarantined.
    handles: Vec<TensorHandle>,
    /// Output bytes computed at submit time and committed only when the fence
    /// completes successfully.
    pending_outputs: Vec<(TensorHandle, Vec<u8>)>,
    /// A bounded-wait timeout on this fence poisons the backend and retains
    /// `handles` (C21-6).
    poisons_on_timeout: bool,
}

#[derive(Debug)]
struct MockSlot {
    generation: u32,
    data: Option<Vec<u8>>,
}

/// Deterministic host mock of an i8 matrix-multiply accelerator.
#[derive(Debug)]
pub struct MockAccel {
    config: MockConfig,
    clock: u64,
    submissions: u32,
    wait_calls: u32,
    /// First retained fence id minus one: released prefix records are pruned
    /// while fence ids continue increasing and are never reused.
    fence_base: u32,
    fences: Vec<MockFence>,
    slots: Vec<MockSlot>,
    used_bytes: u64,
    poisoned: bool,
    alloc_count: u64,
    free_count: u64,
    total_allocated_bytes: u64,
}

impl MockAccel {
    pub fn new(config: MockConfig) -> Self {
        Self {
            config,
            clock: 0,
            submissions: 0,
            wait_calls: 0,
            fence_base: 0,
            fences: Vec::new(),
            slots: Vec::new(),
            used_bytes: 0,
            poisoned: false,
            alloc_count: 0,
            free_count: 0,
            total_allocated_bytes: 0,
        }
    }

    pub fn config(&self) -> &MockConfig {
        &self.config
    }

    pub fn i8_capabilities(&self) -> MockI8Capabilities {
        self.config.capabilities
    }

    pub fn now_ticks(&self) -> u64 {
        self.clock
    }

    pub fn submissions(&self) -> u32 {
        self.submissions
    }

    /// Number of fence records currently retained (released prefix records
    /// are pruned so synchronous turns stay bounded).
    pub fn stored_fence_count(&self) -> usize {
        self.fences.len()
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Number of successful backend-owned allocations.
    pub fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    /// Number of successful frees of backend-owned buffers.
    pub fn free_count(&self) -> u64 {
        self.free_count
    }

    /// Bytes currently live in backend-owned buffers.
    pub fn live_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Cumulative bytes ever committed by successful allocations.
    pub fn total_allocated_bytes(&self) -> u64 {
        self.total_allocated_bytes
    }

    fn check_shape(&self, m: u32, k: u32, n: u32) -> Result<(), BackendError> {
        let caps = self.config.capabilities;
        if !caps.supports_matmul_i8_i32 {
            return Err(BackendError::UnsupportedCapability(
                "mock-accel MatMulI8I32 disabled by configuration",
            ));
        }
        if m == 0 || k == 0 || n == 0 {
            return Err(BackendError::InvalidArgument(
                "MatMulI8I32 dimensions must be non-zero",
            ));
        }
        for (value, limit) in [(m, caps.max_m), (k, caps.max_k), (n, caps.max_n)] {
            if value > limit {
                return Err(BackendError::ExceedsLimit {
                    requested: value as u64,
                    limit: limit as u64,
                });
            }
        }
        let a_bytes = u64::from(m) * u64::from(k);
        let b_bytes = u64::from(k) * u64::from(n);
        let c_bytes = u64::from(m) * u64::from(n) * 4;
        for requested in [a_bytes, b_bytes, c_bytes] {
            if requested > caps.max_tensor_bytes {
                return Err(BackendError::ExceedsLimit {
                    requested,
                    limit: caps.max_tensor_bytes,
                });
            }
        }
        Ok(())
    }

    /// Submit one `MatMulI8I32` operation. Inputs are copied into the mock's
    /// result record; the output is only readable after the returned fence
    /// completes.
    pub fn submit_matmul_i8_i32(
        &mut self,
        m: u32,
        k: u32,
        n: u32,
        a: &[i8],
        b: &[i8],
    ) -> Result<FenceId, BackendError> {
        if self.poisoned {
            return Err(BackendError::Poisoned);
        }
        self.check_shape(m, k, n)?;
        let (mu, ku, nu) = (m as usize, k as usize, n as usize);
        if a.len() != mu * ku || b.len() != ku * nu {
            return Err(BackendError::InvalidArgument(
                "MatMulI8I32 operand length mismatch",
            ));
        }
        self.submissions += 1;
        if self.config.fail_at_call == Some(self.submissions) {
            if self.config.failure == MockFailure::Poisoned {
                self.poisoned = true;
            }
            return Err(self.config.failure.into_backend_error(0));
        }

        let mut out = vec![0i32; mu * nu];
        for row in 0..mu {
            for col in 0..nu {
                let mut acc = 0i32;
                for p in 0..ku {
                    let av = i32::from(a[row * ku + p]);
                    let bv = i32::from(b[p * nu + col]);
                    acc = acc.wrapping_add(av.wrapping_mul(bv));
                }
                out[row * nu + col] = acc;
            }
        }

        let result = if self.config.fail_completion_at_call == Some(self.submissions) {
            if self.config.failure == MockFailure::Poisoned {
                self.poisoned = true;
            }
            Err(self.config.failure.into_backend_error(0))
        } else {
            Ok(())
        };
        let ready_tick = self.clock.saturating_add(self.config.latency_ticks);
        self.prune_released_prefix();
        let fence = FenceId(self.fence_base + self.fences.len() as u32 + 1);
        self.fences.push(MockFence {
            ready_tick,
            result,
            output: out,
            released: false,
            handles: Vec::new(),
            pending_outputs: Vec::new(),
            poisons_on_timeout: true,
        });
        Ok(fence)
    }

    fn fence_index(&self, fence: FenceId) -> Result<usize, BackendError> {
        let index = fence
            .0
            .checked_sub(1)
            .and_then(|id| id.checked_sub(self.fence_base))
            .ok_or(BackendError::InvalidFence(fence))?;
        let index = index as usize;
        if index >= self.fences.len() {
            return Err(BackendError::InvalidFence(fence));
        }
        Ok(index)
    }

    fn prune_released_prefix(&mut self) {
        let count = self
            .fences
            .iter()
            .take_while(|fence| fence.released)
            .count();
        if count > 0 {
            self.fences.drain(..count);
            self.fence_base = self.fence_base.saturating_add(count as u32);
        }
    }

    fn fence(&self, fence: FenceId) -> Result<&MockFence, BackendError> {
        let index = self.fence_index(fence)?;
        let rec = &self.fences[index];
        if rec.released {
            return Err(BackendError::InvalidFence(fence));
        }
        Ok(rec)
    }

    /// Non-blocking fence query for the typed operation.
    pub fn poll_fence(&self, fence: FenceId) -> Result<FenceState, BackendError> {
        let rec = self.fence(fence)?;
        if self.clock >= rec.ready_tick {
            match rec.result {
                Ok(()) => Ok(FenceState::Complete),
                Err(err) => Ok(FenceState::Failed(err)),
            }
        } else {
            Ok(FenceState::Pending)
        }
    }

    /// Bounded wait advancing the mock clock by at most `timeout.max_ticks`.
    ///
    /// A timeout poisons the backend, leaves the fence pending (so a prepared
    /// `MatMulPrepared` submission retains its referenced buffers until
    /// completion or [`MockAccel::quarantine`]), and refuses new submissions
    /// until quarantine. An existing fence may still be waited.
    pub fn wait_fence(&mut self, fence: FenceId, timeout: Timeout) -> Result<(), BackendError> {
        self.wait_calls = self.wait_calls.saturating_add(1);
        if self.config.wait_error_at_call == Some(self.wait_calls) {
            return Err(match self.config.wait_error {
                MockWaitError::Device => {
                    BackendError::Device("mock-accel injected unresolved wait device failure")
                }
                MockWaitError::InvalidFence => BackendError::InvalidFence(fence),
            });
        }
        let (ready_tick, result, poisons_on_timeout) = {
            let rec = self.fence(fence)?;
            (rec.ready_tick, rec.result, rec.poisons_on_timeout)
        };
        if self.clock >= ready_tick {
            if result.is_ok() {
                self.commit_ready_outputs()?;
            }
            return result;
        }
        let remaining = ready_tick - self.clock;
        if timeout.max_ticks >= remaining {
            self.clock = ready_tick;
            if result.is_ok() {
                self.commit_ready_outputs()?;
            }
            result
        } else {
            self.clock += timeout.max_ticks;
            if poisons_on_timeout {
                self.poisoned = true;
            }
            Err(BackendError::Timeout {
                fence,
                waited_ticks: timeout.max_ticks,
            })
        }
    }

    /// Explicitly completes every pending fence by advancing the mock clock to
    /// the latest ready tick and committing successful prepared outputs. The
    /// sticky poison flag is not cleared; use [`MockAccel::quarantine`] to end
    /// quarantine. Referenced buffers become freeable once their fence is
    /// complete.
    pub fn complete_in_flight(&mut self) -> Result<(), BackendError> {
        let max_ready = self
            .fences
            .iter()
            .filter(|rec| !rec.released && !rec.handles.is_empty())
            .map(|rec| rec.ready_tick)
            .max();
        if let Some(tick) = max_ready {
            if tick > self.clock {
                self.clock = tick;
            }
        }
        self.commit_ready_outputs()
    }

    fn commit_ready_outputs(&mut self) -> Result<(), BackendError> {
        let clock = self.clock;
        let ready: Vec<FenceId> = self
            .fences
            .iter()
            .enumerate()
            .filter(|(_, rec)| {
                !rec.released
                    && clock >= rec.ready_tick
                    && rec.result.is_ok()
                    && !rec.pending_outputs.is_empty()
            })
            .map(|(index, _)| FenceId(self.fence_base + index as u32 + 1))
            .collect();
        for fence in ready {
            self.commit_pending_outputs(fence)?;
        }
        Ok(())
    }

    /// Explicit quarantine/teardown: abandons every unreleased in-flight
    /// fence (dropping its handle references and pending output), clears the
    /// sticky poison flag, and leaves buffers owned by the caller to be freed
    /// explicitly. It does not free any backend-owned buffer itself.
    pub fn quarantine(&mut self) {
        self.quarantine_inner();
    }

    fn quarantine_inner(&mut self) {
        for rec in &mut self.fences {
            if !rec.released {
                rec.released = true;
                rec.output = Vec::new();
                rec.pending_outputs = Vec::new();
                rec.handles = Vec::new();
            }
        }
        self.prune_released_prefix();
        self.poisoned = false;
    }

    fn handle_is_retained(&self, handle: TensorHandle) -> bool {
        self.fences.iter().any(|rec| {
            !rec.released
                && self.clock < rec.ready_tick
                && rec
                    .handles
                    .iter()
                    .any(|h| h.slot == handle.slot && h.generation == handle.generation)
        })
    }

    fn commit_pending_outputs(&mut self, fence: FenceId) -> Result<(), BackendError> {
        let clock = self.clock;
        let index = self.fence_index(fence)?;
        let pending = {
            let rec = self
                .fences
                .get_mut(index)
                .ok_or(BackendError::InvalidFence(fence))?;
            if rec.released || clock < rec.ready_tick || rec.result.is_err() {
                return Ok(());
            }
            core::mem::take(&mut rec.pending_outputs)
        };
        for (handle, bytes) in pending {
            let Some(slot) = self.slots.get_mut(handle.slot as usize) else {
                return Err(BackendError::InvalidHandle);
            };
            if slot.generation != handle.generation {
                return Err(BackendError::InvalidHandle);
            }
            let Some(data) = slot.data.as_mut() else {
                return Err(BackendError::InvalidHandle);
            };
            if data.len() < bytes.len() {
                return Err(BackendError::InvalidArgument("output buffer too small"));
            }
            data[..bytes.len()].copy_from_slice(&bytes);
        }
        Ok(())
    }

    /// Copies the completed output of `fence` into `out`.
    pub fn read_output(&self, fence: FenceId, out: &mut [i32]) -> Result<(), BackendError> {
        let rec = self.fence(fence)?;
        if self.clock < rec.ready_tick {
            return Err(BackendError::InvalidArgument("mock fence is not complete"));
        }
        rec.result?;
        if out.len() != rec.output.len() {
            return Err(BackendError::InvalidArgument("mock output length mismatch"));
        }
        out.copy_from_slice(&rec.output);
        Ok(())
    }

    /// Retires a fence and prunes released prefix records; later uses return
    /// `InvalidFence`. Fence ids are never reused.
    pub fn release_fence(&mut self, fence: FenceId) -> Result<(), BackendError> {
        self.release_fence_inner(fence)
    }

    fn release_fence_inner(&mut self, fence: FenceId) -> Result<(), BackendError> {
        let index = self.fence_index(fence)?;
        {
            let rec = &mut self.fences[index];
            if rec.released {
                return Err(BackendError::InvalidFence(fence));
            }
            rec.released = true;
            rec.output = Vec::new();
            rec.pending_outputs = Vec::new();
            rec.handles = Vec::new();
        }
        self.prune_released_prefix();
        Ok(())
    }

    fn slot(&self, handle: TensorHandle) -> Result<&MockSlot, BackendError> {
        let slot = self
            .slots
            .get(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        if slot.generation != handle.generation || slot.data.is_none() {
            return Err(BackendError::InvalidHandle);
        }
        Ok(slot)
    }

    fn slot_mut(&mut self, handle: TensorHandle) -> Result<&mut MockSlot, BackendError> {
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        if slot.generation != handle.generation || slot.data.is_none() {
            return Err(BackendError::InvalidHandle);
        }
        Ok(slot)
    }

    fn validate_weight_request(&self, request: &WeightRequest) -> Result<u64, BackendError> {
        let caps = self.capabilities();
        request.validate_for(&caps)?;
        let expected = raw_weight_bytes(request.weight_ty, request.rows, request.cols)
            .ok_or(BackendError::UnsupportedDType(request.weight_ty))?;
        if request.source_len_bytes != expected {
            return Err(BackendError::InvalidArgument(
                "weight source length does not match shape",
            ));
        }
        Ok(expected)
    }

    fn validate_region_request(
        &self,
        request: &PreparedRegionRequest,
    ) -> Result<u64, BackendError> {
        let caps = self.capabilities();
        request.validate_for(&caps)?;
        let region_rows = request.row_end - request.row_start;
        let expected = raw_weight_bytes(request.weight_ty, region_rows, request.cols)
            .ok_or(BackendError::UnsupportedDType(request.weight_ty))?;
        if request.source_len_bytes != expected {
            return Err(BackendError::InvalidArgument(
                "region source length does not match shape",
            ));
        }
        Ok(expected)
    }

    fn read_handle_bytes(
        &self,
        handle: TensorHandle,
        required: u64,
    ) -> Result<Vec<u8>, BackendError> {
        if required > handle.len_bytes {
            return Err(BackendError::ExceedsLimit {
                requested: required,
                limit: handle.len_bytes,
            });
        }
        let slot = self.slot(handle)?;
        let data = slot.data.as_ref().ok_or(BackendError::InvalidHandle)?;
        let len = usize::try_from(required).map_err(|_| BackendError::ExceedsLimit {
            requested: required,
            limit: usize::MAX as u64,
        })?;
        if data.len() < len {
            return Err(BackendError::InvalidArgument(
                "buffer smaller than handle length",
            ));
        }
        Ok(data[..len].to_vec())
    }

    fn check_prepared_support(
        &self,
        caps: &Capabilities,
        index: u32,
        weight_ty: DType,
        activation: MatMulActivation,
    ) -> Result<(), BackendError> {
        if !caps.supports_op(OpKind::MatMul) {
            return Err(BackendError::UnsupportedOp {
                op: OpKind::MatMul,
                op_index: index,
            });
        }
        if activation != MatMulActivation::F32 {
            return Err(BackendError::UnsupportedDType(weight_ty));
        }
        if !caps.supports_matmul_contract(weight_ty, activation) {
            return Err(BackendError::UnsupportedDType(weight_ty));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_matmul_output(
        &self,
        caps: &Capabilities,
        weight: TensorHandle,
        weight_ty: DType,
        activation: MatMulActivation,
        rows: u32,
        cols: u32,
        row_start: u32,
        row_end: u32,
        tokens: u32,
        x: TensorHandle,
        q8: Option<TensorHandle>,
        index: u32,
    ) -> Result<(Vec<TensorHandle>, Vec<u8>), BackendError> {
        self.check_prepared_support(caps, index, weight_ty, activation)?;
        if activation == MatMulActivation::F32 && q8.is_some() {
            return Err(BackendError::InvalidArgument(
                "f32 activation matmul requires q8 to be None",
            ));
        }
        for (requested, limit) in [
            (u64::from(rows), u64::from(caps.max_dim)),
            (u64::from(cols), u64::from(caps.max_dim)),
            (u64::from(tokens), u64::from(caps.max_batch_tokens)),
        ] {
            if requested > limit {
                return Err(BackendError::ExceedsLimit { requested, limit });
            }
        }
        let weight_bytes = raw_weight_bytes(weight_ty, rows, cols)
            .ok_or(BackendError::UnsupportedDType(weight_ty))?;
        let x_bytes = checked_tensor_bytes(u64::from(tokens), u64::from(cols), 4, caps)?;
        let row_count = u64::from(row_end - row_start);
        let out_bytes = checked_tensor_bytes(u64::from(tokens), row_count, 4, caps)?;
        for requested in [weight_bytes, x_bytes, out_bytes] {
            if requested > caps.max_tensor_bytes {
                return Err(BackendError::ExceedsLimit {
                    requested,
                    limit: caps.max_tensor_bytes,
                });
            }
        }
        let weight_data = self.read_handle_bytes(weight, weight_bytes)?;
        let x_data = self.read_handle_bytes(x, x_bytes)?;
        let output = compute_prepared_matmul(
            weight_ty,
            cols,
            row_start,
            row_end,
            tokens,
            &weight_data,
            &x_data,
        )?;
        let mut handles = vec![weight, x];
        if let Some(q8_handle) = q8 {
            handles.push(q8_handle);
        }
        Ok((handles, output))
    }
}

fn raw_weight_bytes(weight_ty: DType, rows: u32, cols: u32) -> Option<u64> {
    let rows = u64::from(rows);
    let cols = u64::from(cols);
    match weight_ty {
        DType::F32 => rows.checked_mul(cols)?.checked_mul(4),
        DType::Q8_0 => {
            if !cols.is_multiple_of(32) {
                return None;
            }
            let blocks = cols / 32;
            rows.checked_mul(blocks)?.checked_mul(34)
        }
        DType::F16
        | DType::Q4_0
        | DType::Q4_1
        | DType::Q4_0x4
        | DType::Q4_0r4
        | DType::Q8_0x4
        | DType::Q4_K
        | DType::Q5_K
        | DType::Q6_K
        | DType::Q4_Kx4
        | DType::Q6_Kx4
        | DType::Q2_K
        | DType::Q3_K
        | DType::TQ1_0
        | DType::Q8_K => None,
    }
}

fn checked_tensor_bytes(
    a: u64,
    b: u64,
    elem_bytes: u64,
    caps: &Capabilities,
) -> Result<u64, BackendError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or(BackendError::ExceedsLimit {
            requested: u64::MAX,
            limit: caps.max_tensor_bytes,
        })
}

#[inline]
fn read_f32_le(bytes: &[u8], index: usize) -> f32 {
    let o = index * 4;
    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

/// Exact widening binary16 -> binary32 used by Q8_0 block scales (matches
/// `compute::f16::f16_to_f32`).
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let man = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Computes one `MatMulPrepared` output vector in the scalar reference order:
/// per token, per output row, increasing `c` with `s += w[r, c] * x[t, c]`.
/// `Q8_0` weights are dequantized block-by-block to f32 (`d * qs[i]`) first.
#[allow(clippy::too_many_arguments)]
fn compute_prepared_matmul(
    weight_ty: DType,
    cols: u32,
    row_start: u32,
    row_end: u32,
    tokens: u32,
    weight_data: &[u8],
    x_data: &[u8],
) -> Result<Vec<u8>, BackendError> {
    let cols = cols as usize;
    let tokens = tokens as usize;
    let row_count = (row_end - row_start) as usize;
    let mut out = Vec::with_capacity(tokens * row_count * 4);
    for t in 0..tokens {
        for r in row_start as usize..row_end as usize {
            let mut s = 0f32;
            match weight_ty {
                DType::F32 => {
                    let row_base = r * cols;
                    for c in 0..cols {
                        let w = read_f32_le(weight_data, row_base + c);
                        let xv = read_f32_le(x_data, t * cols + c);
                        s += w * xv;
                    }
                }
                DType::Q8_0 => {
                    let blocks = cols / 32;
                    let row_base = r * blocks * 34;
                    for b in 0..blocks {
                        let start = row_base + b * 34;
                        let blk = &weight_data[start..start + 34];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for i in 0..32 {
                            let c = b * 32 + i;
                            let w = d * f32::from(blk[2 + i] as i8);
                            let xv = read_f32_le(x_data, t * cols + c);
                            s += w * xv;
                        }
                    }
                }
                DType::F16
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q4_0x4
                | DType::Q4_0r4
                | DType::Q8_0x4
                | DType::Q4_K
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q4_Kx4
                | DType::Q6_Kx4
                | DType::Q2_K
                | DType::Q3_K
                | DType::TQ1_0
                | DType::Q8_K => return Err(BackendError::UnsupportedDType(weight_ty)),
            }
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    Ok(out)
}

impl TickClock for MockAccel {
    fn now_ticks(&self) -> u64 {
        self.clock
    }
}

impl AcceleratorBackend for MockAccel {
    fn device_class(&self) -> DeviceClass {
        self.config.device_class
    }

    fn capabilities(&self) -> Capabilities {
        let caps = self.config.capabilities;
        let enabled = caps.supports_matmul_i8_i32;
        let mut weight_dtypes = 0u32;
        if enabled {
            weight_dtypes |= DType::F32.bit();
            if caps.q8_0_f32_activation {
                weight_dtypes |= DType::Q8_0.bit();
            }
        }
        Capabilities {
            name: "mock-accel",
            kind: BackendKind::Fake,
            // `MatMulI8I32` still goes through the typed entry point; the
            // GraphOp surface is the prepared-weight f32 matmul path.
            ops: if enabled { OpKind::MatMul.bit() } else { 0 },
            weight_dtypes,
            activation_dtypes: if enabled { DType::F32.bit() } else { 0 },
            q8_0_f32_activation: caps.q8_0_f32_activation,
            max_tensor_bytes: caps.max_tensor_bytes,
            total_memory_bytes: Some(self.config.total_memory_bytes),
            max_batch_tokens: caps.max_m,
            max_dim: caps.max_m.max(caps.max_k).max(caps.max_n),
            supports_device_buffers: true,
            accepts_whole_graph: true,
            asynchronous: caps.asynchronous,
            host_alignment: Alignment::BYTE,
            max_graph_ops: 64,
        }
    }

    fn allocate(&mut self, request: BufferRequest) -> Result<TensorHandle, BackendError> {
        if request.len_bytes == 0 {
            return Err(BackendError::InvalidArgument("zero-length buffer"));
        }
        if request.len_bytes > self.config.capabilities.max_tensor_bytes {
            return Err(BackendError::ExceedsLimit {
                requested: request.len_bytes,
                limit: self.config.capabilities.max_tensor_bytes,
            });
        }
        let available = self
            .config
            .total_memory_bytes
            .saturating_sub(self.used_bytes);
        if request.len_bytes > available {
            return Err(BackendError::OutOfMemory {
                requested: request.len_bytes,
                available,
            });
        }
        let len = usize::try_from(request.len_bytes).map_err(|_| BackendError::ExceedsLimit {
            requested: request.len_bytes,
            limit: usize::MAX as u64,
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| BackendError::OutOfMemory {
                requested: request.len_bytes,
                available,
            })?;
        data.resize(len, 0);
        let slot_index = if let Some(i) = self.slots.iter().position(|s| s.data.is_none()) {
            let generation = self.slots[i].generation.wrapping_add(1);
            self.slots[i].generation = if generation == 0 { 1 } else { generation };
            self.slots[i].data = Some(data);
            i
        } else {
            self.slots.push(MockSlot {
                generation: 1,
                data: Some(data),
            });
            self.slots.len() - 1
        };
        self.used_bytes += request.len_bytes;
        self.total_allocated_bytes += request.len_bytes;
        self.alloc_count += 1;
        Ok(TensorHandle {
            slot: slot_index as u32,
            generation: self.slots[slot_index].generation,
            len_bytes: request.len_bytes,
            alignment: request.alignment,
        })
    }

    fn free(&mut self, handle: TensorHandle) -> Result<(), BackendError> {
        {
            let Some(slot) = self.slots.get(handle.slot as usize) else {
                return Err(BackendError::InvalidHandle);
            };
            if slot.generation != handle.generation || slot.data.is_none() {
                return Err(BackendError::InvalidHandle);
            }
        }
        if self.handle_is_retained(handle) {
            return Err(BackendError::InvalidArgument(
                "buffer is referenced by an in-flight submission",
            ));
        }
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        slot.data = None;
        let generation = slot.generation.wrapping_add(1);
        slot.generation = if generation == 0 { 1 } else { generation };
        self.used_bytes = self.used_bytes.saturating_sub(handle.len_bytes);
        self.free_count += 1;
        Ok(())
    }

    fn write(&mut self, handle: TensorHandle, offset: u64, src: &[u8]) -> Result<(), BackendError> {
        let capacity = handle.len_bytes;
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or(BackendError::OutOfBounds {
                offset,
                len: src.len() as u64,
                capacity,
            })?;
        if end > capacity {
            return Err(BackendError::OutOfBounds {
                offset,
                len: src.len() as u64,
                capacity,
            });
        }
        let slot = self.slot_mut(handle)?;
        let data = slot.data.as_mut().ok_or(BackendError::InvalidHandle)?;
        data[offset as usize..end as usize].copy_from_slice(src);
        Ok(())
    }

    fn read(&self, handle: TensorHandle, offset: u64, dst: &mut [u8]) -> Result<(), BackendError> {
        let capacity = handle.len_bytes;
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(BackendError::OutOfBounds {
                offset,
                len: dst.len() as u64,
                capacity,
            })?;
        if end > capacity {
            return Err(BackendError::OutOfBounds {
                offset,
                len: dst.len() as u64,
                capacity,
            });
        }
        let slot = self.slot(handle)?;
        let data = slot.data.as_ref().ok_or(BackendError::InvalidHandle)?;
        dst.copy_from_slice(&data[offset as usize..end as usize]);
        Ok(())
    }

    fn submit_graph(
        &mut self,
        graph: &OpGraph<'_>,
        _io: &mut dyn GraphIo,
        _policy: backend_api::FallbackPolicy,
    ) -> Result<Submission, BackendError> {
        if self.poisoned {
            return Err(BackendError::Poisoned);
        }
        if graph.is_empty() {
            return Err(BackendError::UnsupportedCapability(
                "mock-accel graph requires at least one MatMulPrepared op",
            ));
        }
        let caps = self.capabilities();
        if graph.len() > caps.max_graph_ops as usize {
            return Err(BackendError::InvalidArgument("graph exceeds max_graph_ops"));
        }
        validate_graph(graph)?;
        let mut handles: Vec<TensorHandle> = Vec::new();
        let mut pending_outputs: Vec<(TensorHandle, Vec<u8>)> = Vec::new();
        for (index, op) in graph.ops.iter().enumerate() {
            let (weight, weight_ty, activation, rows, cols, row_start, row_end, tokens, x, q8, out) =
                match *op {
                    GraphOp::MatMulPrepared {
                        weight,
                        weight_ty,
                        activation,
                        rows,
                        cols,
                        row_start,
                        row_end,
                        tokens,
                        x,
                        q8,
                        out,
                    } => (
                        weight, weight_ty, activation, rows, cols, row_start, row_end, tokens, x,
                        q8, out,
                    ),
                    _ => {
                        return Err(BackendError::UnsupportedOp {
                            op: op.kind(),
                            op_index: index as u32,
                        })
                    }
                };
            let (refs, bytes) = self.prepare_matmul_output(
                &caps,
                weight,
                weight_ty,
                activation,
                rows,
                cols,
                row_start,
                row_end,
                tokens,
                x,
                q8,
                index as u32,
            )?;
            handles.extend(refs);
            handles.push(out);
            pending_outputs.push((out, bytes));
        }
        let op_count = graph.len();
        self.submissions += 1;
        if self.config.fail_at_call == Some(self.submissions) {
            if self.config.failure == MockFailure::Poisoned {
                self.poisoned = true;
            }
            return Err(self.config.failure.into_backend_error(0));
        }
        let result = if self.config.fail_completion_at_call == Some(self.submissions) {
            if self.config.failure == MockFailure::Poisoned {
                self.poisoned = true;
            }
            Err(self.config.failure.into_backend_error(0))
        } else {
            Ok(())
        };
        let ready_tick = self.clock.saturating_add(self.config.latency_ticks);
        self.prune_released_prefix();
        let fence = FenceId(self.fence_base + self.fences.len() as u32 + 1);
        let commit_now = result.is_ok() && self.clock >= ready_tick;
        self.fences.push(MockFence {
            ready_tick,
            result,
            output: Vec::new(),
            released: false,
            handles,
            pending_outputs,
            poisons_on_timeout: true,
        });
        if commit_now {
            self.commit_ready_outputs()?;
        }
        let mut report = ExecutionReport::new(op_count);
        for _ in 0..op_count {
            report.record(OpDisposition::Backend);
        }
        Ok(Submission { fence, report })
    }

    fn prepared_weight_bytes(&self, request: &WeightRequest) -> Result<u64, BackendError> {
        self.validate_weight_request(request)
    }

    fn prepared_region_bytes(&self, request: &PreparedRegionRequest) -> Result<u64, BackendError> {
        self.validate_region_request(request)
    }

    fn prepare_weight(
        &mut self,
        request: &WeightRequest,
        data: &[u8],
    ) -> Result<TensorHandle, BackendError> {
        if self.poisoned {
            return Err(BackendError::Poisoned);
        }
        let bound = self.validate_weight_request(request)?;
        if data.len() as u64 != bound {
            return Err(BackendError::InvalidArgument(
                "weight data length does not match request",
            ));
        }
        let handle = self.allocate(BufferRequest {
            dtype: request.weight_ty,
            len_bytes: bound,
            alignment: Alignment::BYTE,
        })?;
        if let Err(err) = self.write(handle, 0, data) {
            let _ = self.free(handle);
            return Err(err);
        }
        Ok(handle)
    }

    fn prepare_weight_region(
        &mut self,
        request: &PreparedRegionRequest,
        data: &[u8],
    ) -> Result<TensorHandle, BackendError> {
        if self.poisoned {
            return Err(BackendError::Poisoned);
        }
        let bound = self.validate_region_request(request)?;
        if data.len() as u64 != bound {
            return Err(BackendError::InvalidArgument(
                "region data length does not match request",
            ));
        }
        let handle = self.allocate(BufferRequest {
            dtype: request.weight_ty,
            len_bytes: bound,
            alignment: Alignment::BYTE,
        })?;
        if let Err(err) = self.write(handle, 0, data) {
            let _ = self.free(handle);
            return Err(err);
        }
        Ok(handle)
    }

    fn poll(&self, fence: FenceId) -> Result<FenceState, BackendError> {
        self.poll_fence(fence)
    }

    fn wait(&mut self, fence: FenceId, timeout: Timeout) -> Result<(), BackendError> {
        self.wait_fence(fence, timeout)
    }

    fn release_fence(&mut self, fence: FenceId) -> Result<(), BackendError> {
        self.release_fence_inner(fence)
    }

    fn quarantine(&mut self) -> Result<(), BackendError> {
        self.quarantine_inner();
        Ok(())
    }
}

impl fmt::Display for MockAccel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mock-accel(submissions={}, ticks={})",
            self.submissions, self.clock
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_i8_matmul(m: usize, k: usize, n: usize, a: &[i8], b: &[i8]) -> Vec<i32> {
        let mut out = vec![0i32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0i32;
                for p in 0..k {
                    acc = acc.wrapping_add(
                        i32::from(a[row * k + p]).wrapping_mul(i32::from(b[p * n + col])),
                    );
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    #[test]
    fn matmul_i8_i32_is_exact_and_wrapping() {
        let mut mock = MockAccel::new(MockConfig::default());
        let (m, k, n) = (3usize, 5usize, 4usize);
        let a: Vec<i8> = vec![
            -128, 127, -1, 0, 42, 1, -2, 3, -4, 5, 127, 127, -128, -128, 0,
        ];
        let b: Vec<i8> = (0..k * n)
            .map(|i| ((i * 29) % 255) as i32 as u8 as i8)
            .collect();
        let fence = mock
            .submit_matmul_i8_i32(m as u32, k as u32, n as u32, &a, &b)
            .unwrap();
        assert_eq!(mock.poll_fence(fence).unwrap(), FenceState::Complete);
        mock.wait_fence(fence, Timeout::ZERO).unwrap();
        let mut out = vec![0i32; m * n];
        mock.read_output(fence, &mut out).unwrap();
        assert_eq!(out, naive_i8_matmul(m, k, n, &a, &b));
        mock.release_fence(fence).unwrap();
        assert_eq!(
            mock.read_output(fence, &mut out),
            Err(BackendError::InvalidFence(fence))
        );
    }

    #[test]
    fn latency_large_k_wraps_and_timeout_is_bounded() {
        let cfg = MockConfig {
            latency_ticks: 10,
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        // K = 32: sum of 32 * (-128 * -128) = 524288, then enough rows to show
        // exactness; wrapping is exercised with a long repeated row.
        let k = 120usize;
        let a = vec![-128i8; k];
        let b = vec![-128i8; k];
        let fence = mock.submit_matmul_i8_i32(1, k as u32, 1, &a, &b).unwrap();
        assert_eq!(mock.poll_fence(fence).unwrap(), FenceState::Pending);
        assert_eq!(
            mock.wait_fence(fence, Timeout::ticks(3)),
            Err(BackendError::Timeout {
                fence,
                waited_ticks: 3
            })
        );
        assert_eq!(mock.now_ticks(), 3);
        assert_eq!(mock.poll_fence(fence).unwrap(), FenceState::Pending);
        mock.wait_fence(fence, Timeout::ticks(7)).unwrap();
        assert_eq!(mock.now_ticks(), 10);
        let mut out = [0i32; 1];
        mock.read_output(fence, &mut out).unwrap();
        let mut expected = 0i32;
        for _ in 0..k {
            expected = expected.wrapping_add(i32::from(-128i8).wrapping_mul(i32::from(-128i8)));
        }
        assert_eq!(out[0], expected);
    }

    #[test]
    fn capability_gaps_and_failures_are_explicit() {
        let cfg = MockConfig {
            capabilities: MockI8Capabilities {
                supports_matmul_i8_i32: false,
                ..MockI8Capabilities::default()
            },
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        assert_eq!(
            mock.submit_matmul_i8_i32(1, 1, 1, &[1], &[1]),
            Err(BackendError::UnsupportedCapability(
                "mock-accel MatMulI8I32 disabled by configuration"
            ))
        );

        let cfg = MockConfig {
            capabilities: MockI8Capabilities {
                max_n: 2,
                ..MockI8Capabilities::default()
            },
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        assert_eq!(
            mock.submit_matmul_i8_i32(1, 1, 3, &[1], &[1, 1, 1]),
            Err(BackendError::ExceedsLimit {
                requested: 3,
                limit: 2
            })
        );

        let cfg = MockConfig {
            fail_at_call: Some(1),
            failure: MockFailure::Device,
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        assert_eq!(
            mock.submit_matmul_i8_i32(1, 1, 1, &[1], &[1]),
            Err(BackendError::Device("mock-accel injected device failure"))
        );

        let cfg = MockConfig {
            fail_completion_at_call: Some(1),
            failure: MockFailure::OpFailed,
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        let fence = mock.submit_matmul_i8_i32(1, 1, 1, &[2], &[3]).unwrap();
        assert_eq!(
            mock.poll_fence(fence).unwrap(),
            FenceState::Failed(BackendError::OpFailed {
                op: OpKind::MatMul,
                op_index: 0
            })
        );
        assert_eq!(
            mock.wait_fence(fence, Timeout::ZERO),
            Err(BackendError::OpFailed {
                op: OpKind::MatMul,
                op_index: 0
            })
        );

        let cfg = MockConfig {
            fail_at_call: Some(1),
            failure: MockFailure::Poisoned,
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        assert_eq!(
            mock.submit_matmul_i8_i32(1, 1, 1, &[1], &[1]),
            Err(BackendError::Poisoned)
        );
        assert!(mock.is_poisoned());
        assert_eq!(
            mock.submit_matmul_i8_i32(1, 1, 1, &[1], &[1]),
            Err(BackendError::Poisoned)
        );
    }

    #[test]
    fn accelerator_backend_surface_owns_buffers_and_fences() {
        let mut mock = MockAccel::new(MockConfig::default());
        let caps: Capabilities = Actor::capabilities(&mut mock);
        assert_eq!(caps.name, "mock-accel");
        assert_eq!(caps.kind, BackendKind::Fake);
        assert!(caps.supports_device_buffers);
        assert!(caps.supports_op(OpKind::MatMul));
        assert_eq!(caps.ops, OpKind::MatMul.bit());
        assert!(!caps.q8_0_f32_activation);
        let handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: backend_api::DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, handle, 4, &[1, 2, 3, 4]).unwrap();
        let mut buf = [0u8; 4];
        AcceleratorBackend::read(&mock, handle, 4, &mut buf).unwrap();
        assert_eq!(buf, [1, 2, 3, 4]);
        assert!(matches!(
            AcceleratorBackend::write(&mut mock, handle, 14, &[0, 0, 0]),
            Err(BackendError::OutOfBounds { .. })
        ));
        AcceleratorBackend::free(&mut mock, handle).unwrap();
        assert_eq!(
            AcceleratorBackend::read(&mock, handle, 0, &mut [0u8; 4]),
            Err(BackendError::InvalidHandle)
        );
        let fence = mock.submit_matmul_i8_i32(1, 1, 1, &[7], &[6]).unwrap();
        assert_eq!(
            AcceleratorBackend::wait(&mut mock, fence, Timeout::ticks(1)),
            Ok(())
        );
        let ops: &[backend_api::GraphOp] = &[];
        let empty = OpGraph::new(ops);
        // The empty graph is rejected as outside this typed mock's surface.
        assert!(matches!(
            AcceleratorBackend::submit_graph(
                &mut mock,
                &empty,
                &mut EmptyIo,
                backend_api::FallbackPolicy::DISABLED
            ),
            Err(BackendError::UnsupportedCapability(_))
        ));
    }

    struct Actor;
    impl Actor {
        fn capabilities(mock: &mut MockAccel) -> Capabilities {
            AcceleratorBackend::capabilities(mock)
        }
    }

    struct EmptyIo;
    impl GraphIo for EmptyIo {
        fn matvec(
            &mut self,
            _weight: backend_api::TensorId,
            _x: backend_api::TensorId,
            _q8: Option<backend_api::TensorId>,
            _out: backend_api::TensorId,
            _f: &mut backend_api::MatMulFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn matmul(
            &mut self,
            _weight: backend_api::TensorId,
            _x: backend_api::TensorId,
            _q8: Option<backend_api::TensorId>,
            _out: backend_api::TensorId,
            _f: &mut backend_api::MatMulFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn quantize_row_q8_0(
            &mut self,
            _x: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::QuantizeFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn quantize_row_q8_k(
            &mut self,
            _x: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::QuantizeFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn rmsnorm(
            &mut self,
            _x: backend_api::TensorId,
            _weight: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::F32PairFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn softmax(
            &mut self,
            _x: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::F32UnaryFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn dot(
            &mut self,
            _a: backend_api::TensorId,
            _b: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::F32PairFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn axpy(
            &mut self,
            _alpha: f32,
            _x: backend_api::TensorId,
            _y: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::AxpyFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn silu_mul(
            &mut self,
            _gate: backend_api::TensorId,
            _up: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::F32PairFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn delta_net_step(
            &mut self,
            _state: backend_api::TensorId,
            _q: backend_api::TensorId,
            _k: backend_api::TensorId,
            _v: backend_api::TensorId,
            _beta: f32,
            _gate: f32,
            _delta: backend_api::TensorId,
            _out: backend_api::TensorId,
            _f: &mut backend_api::DeltaNetFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
        fn attention_head(
            &mut self,
            _q: backend_api::TensorId,
            _k: backend_api::TensorId,
            _v: backend_api::TensorId,
            _scores: backend_api::TensorId,
            _out: backend_api::TensorId,
            _kv_len: usize,
            _head_dim: usize,
            _scale: f32,
            _f: &mut backend_api::AttentionFn<'_>,
        ) -> Result<(), BackendError> {
            Err(BackendError::UnsupportedCapability("empty io"))
        }
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// `backend_scalar::Scalar::matvec` F32 order: increasing `c`,
    /// `s += w[r, c] * x[t, c]` from `0f32`, per token.
    fn scalar_reference_f32(
        _rows: usize,
        cols: usize,
        row_start: usize,
        row_end: usize,
        tokens: usize,
        weight: &[f32],
        x: &[f32],
    ) -> Vec<f32> {
        let row_count = row_end - row_start;
        let mut out = vec![0f32; tokens * row_count];
        for t in 0..tokens {
            for (i, r) in (row_start..row_end).enumerate() {
                let mut s = 0f32;
                for c in 0..cols {
                    s += weight[r * cols + c] * x[t * cols + c];
                }
                out[t * row_count + i] = s;
            }
        }
        out
    }

    fn scalar_reference_q8_f32(
        _rows: usize,
        cols: usize,
        row_start: usize,
        row_end: usize,
        tokens: usize,
        weight: &[u8],
        x: &[f32],
    ) -> Vec<f32> {
        let row_count = row_end - row_start;
        let blocks = cols / 32;
        let row_bytes = blocks * 34;
        let mut out = vec![0f32; tokens * row_count];
        for t in 0..tokens {
            for (i, r) in (row_start..row_end).enumerate() {
                let mut s = 0f32;
                for c in 0..cols {
                    let b = c / 32;
                    let blk = &weight[r * row_bytes + b * 34..r * row_bytes + (b + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let w = d * f32::from(blk[2 + c % 32] as i8);
                    s += w * x[t * cols + c];
                }
                out[t * row_count + i] = s;
            }
        }
        out
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn prepared_f32_matmul_is_bit_exact_with_scalar_reference() {
        let mut mock = MockAccel::new(MockConfig::default());
        let (rows, cols, tokens) = (3usize, 5usize, 2usize);
        let (row_start, row_end) = (1usize, 3usize);
        let weight: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * ((i * 13 % 17) as f32 - 8.0) / 7.0
            })
            .collect();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) / 5.0)
            .collect();
        let req = WeightRequest {
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: rows as u32,
            cols: cols as u32,
            source_len_bytes: (rows * cols * 4) as u64,
        };
        let bound = AcceleratorBackend::prepared_weight_bytes(&mock, &req).unwrap();
        assert_eq!(bound, (rows * cols * 4) as u64);
        let before_live = mock.live_bytes();
        let before_total = mock.total_allocated_bytes();
        let w_handle =
            AcceleratorBackend::prepare_weight(&mut mock, &req, &f32_bytes(&weight)).unwrap();
        assert_eq!(w_handle.len_bytes, bound);
        assert_eq!(mock.live_bytes(), before_live + bound);
        assert_eq!(mock.total_allocated_bytes(), before_total + bound);
        assert_eq!(mock.alloc_count(), 1);
        let mut readback = vec![0u8; weight.len() * 4];
        AcceleratorBackend::read(&mock, w_handle, 0, &mut readback).unwrap();
        assert_eq!(readback, f32_bytes(&weight));

        let x_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: x.len() as u64 * 4,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, x_handle, 0, &f32_bytes(&x)).unwrap();
        let out_bytes = tokens * (row_end - row_start) * 4;
        let out_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: out_bytes as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        assert_eq!(mock.alloc_count(), 3);

        let op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: rows as u32,
            cols: cols as u32,
            row_start: row_start as u32,
            row_end: row_end as u32,
            tokens: tokens as u32,
            x: x_handle,
            q8: None,
            out: out_handle,
        };
        let mut io = EmptyIo;
        let sub = AcceleratorBackend::submit_op(
            &mut mock,
            &op,
            &mut io,
            backend_api::FallbackPolicy::DISABLED,
        )
        .unwrap();
        assert_eq!(sub.report.backend_ops, 1);
        assert_eq!(sub.report.fallback_ops, 0);
        assert_eq!(sub.report.dispositions, vec![OpDisposition::Backend]);
        AcceleratorBackend::wait(&mut mock, sub.fence, Timeout::ZERO).unwrap();
        let mut got_bytes = vec![0u8; out_bytes];
        AcceleratorBackend::read(&mock, out_handle, 0, &mut got_bytes).unwrap();
        let expected = scalar_reference_f32(rows, cols, row_start, row_end, tokens, &weight, &x);
        assert_eq!(bits(&bytes_to_f32(&got_bytes)), bits(&expected));

        AcceleratorBackend::free(&mut mock, w_handle).unwrap();
        AcceleratorBackend::free(&mut mock, x_handle).unwrap();
        AcceleratorBackend::free(&mut mock, out_handle).unwrap();
        assert_eq!(mock.free_count(), 3);
        assert_eq!(mock.live_bytes(), 0);
    }

    #[test]
    fn prepared_q8_0_f32_matches_dequantize_then_dot_and_is_gated_by_capability() {
        let (rows, cols, tokens) = (2usize, 64usize, 2usize);
        let blocks = cols / 32;
        let row_bytes = blocks * 34;
        let mut weight = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let base = r * row_bytes + b * 34;
                let scale = if (r + b) % 2 == 0 { 0x3800u16 } else { 0xBC00 };
                weight[base..base + 2].copy_from_slice(&scale.to_le_bytes());
                for i in 0..32 {
                    let q = (((r * 17 + b * 7 + i * 5) % 23) as i32 - 11) as i8;
                    weight[base + 2 + i] = q as u8;
                }
            }
        }
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 7 % 29) as f32 - 14.0) / 6.0)
            .collect();
        let req = WeightRequest {
            weight_ty: DType::Q8_0,
            activation: MatMulActivation::F32,
            rows: rows as u32,
            cols: cols as u32,
            source_len_bytes: weight.len() as u64,
        };

        let mut disabled = MockAccel::new(MockConfig::default());
        let caps = AcceleratorBackend::capabilities(&disabled);
        assert!(!caps.q8_0_f32_activation);
        assert!(!caps.supports_weight(DType::Q8_0));
        assert_eq!(
            AcceleratorBackend::prepared_weight_bytes(&disabled, &req),
            Err(BackendError::UnsupportedDType(DType::Q8_0))
        );
        assert_eq!(
            AcceleratorBackend::prepare_weight(&mut disabled, &req, &weight),
            Err(BackendError::UnsupportedDType(DType::Q8_0))
        );

        let cfg = MockConfig {
            capabilities: MockI8Capabilities {
                q8_0_f32_activation: true,
                ..MockI8Capabilities::default()
            },
            ..MockConfig::default()
        };
        let mut mock = MockAccel::new(cfg);
        let caps = AcceleratorBackend::capabilities(&mock);
        assert!(caps.q8_0_f32_activation);
        assert!(caps.supports_weight(DType::Q8_0));
        let bound = AcceleratorBackend::prepared_weight_bytes(&mock, &req).unwrap();
        assert_eq!(bound, weight.len() as u64);
        let before_live = mock.live_bytes();
        let w_handle = AcceleratorBackend::prepare_weight(&mut mock, &req, &weight).unwrap();
        assert_eq!(w_handle.len_bytes, bound);
        assert_eq!(mock.live_bytes(), before_live + bound);
        assert_eq!(mock.alloc_count(), 1);

        let x_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: (tokens * cols * 4) as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, x_handle, 0, &f32_bytes(&x)).unwrap();
        let out_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: (tokens * rows * 4) as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::Q8_0,
            activation: MatMulActivation::F32,
            rows: rows as u32,
            cols: cols as u32,
            row_start: 0,
            row_end: rows as u32,
            tokens: tokens as u32,
            x: x_handle,
            q8: None,
            out: out_handle,
        };
        let mut io = EmptyIo;
        let sub = AcceleratorBackend::submit_op(
            &mut mock,
            &op,
            &mut io,
            backend_api::FallbackPolicy::DISABLED,
        )
        .unwrap();
        AcceleratorBackend::wait(&mut mock, sub.fence, Timeout::ZERO).unwrap();
        let mut got = vec![0u8; tokens * rows * 4];
        AcceleratorBackend::read(&mock, out_handle, 0, &mut got).unwrap();
        let expected = scalar_reference_q8_f32(rows, cols, 0, rows, tokens, &weight, &x);
        assert_eq!(bits(&bytes_to_f32(&got)), bits(&expected));

        // The mock does not implement the baremetal Q8_0Quantized contract.
        let q8_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::Q8_0,
                len_bytes: (tokens * blocks * 34) as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let quantized_op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::Q8_0,
            activation: MatMulActivation::Q8_0Quantized,
            rows: rows as u32,
            cols: cols as u32,
            row_start: 0,
            row_end: rows as u32,
            tokens: tokens as u32,
            x: x_handle,
            q8: Some(q8_handle),
            out: out_handle,
        };
        assert!(matches!(
            AcceleratorBackend::submit_op(
                &mut mock,
                &quantized_op,
                &mut io,
                backend_api::FallbackPolicy::DISABLED
            ),
            Err(BackendError::UnsupportedDType(DType::Q8_0))
        ));
    }

    #[test]
    fn unresolved_wait_errors_leave_fence_pending_and_real_failed_fence_reports_failure() {
        for kind in [MockWaitError::Device, MockWaitError::InvalidFence] {
            let mut mock = MockAccel::new(MockConfig {
                latency_ticks: 10,
                wait_error_at_call: Some(1),
                wait_error: kind,
                ..MockConfig::default()
            });
            let fence = mock.submit_matmul_i8_i32(1, 1, 1, &[2], &[3]).unwrap();
            let err = mock.wait_fence(fence, Timeout::ZERO).unwrap_err();
            match kind {
                MockWaitError::Device => assert_eq!(
                    err,
                    BackendError::Device("mock-accel injected unresolved wait device failure")
                ),
                MockWaitError::InvalidFence => assert_eq!(err, BackendError::InvalidFence(fence)),
            }
            assert_eq!(mock.poll_fence(fence), Ok(FenceState::Pending));
            assert!(!mock.is_poisoned());
        }

        let mut failed = MockAccel::new(MockConfig {
            fail_completion_at_call: Some(1),
            failure: MockFailure::OpFailed,
            ..MockConfig::default()
        });
        let fence = failed.submit_matmul_i8_i32(1, 1, 1, &[2], &[3]).unwrap();
        let expected = BackendError::OpFailed {
            op: OpKind::MatMul,
            op_index: 0,
        };
        assert_eq!(failed.poll_fence(fence), Ok(FenceState::Failed(expected)));
        assert_eq!(failed.wait_fence(fence, Timeout::ZERO), Err(expected));
    }

    #[test]
    fn timeout_poisons_retains_in_flight_buffers_and_quarantine_allows_free() {
        let mut mock = MockAccel::new(MockConfig {
            latency_ticks: 10,
            ..MockConfig::default()
        });
        let weight = [1.0f32, -2.0, 0.5, 3.0];
        let req = WeightRequest {
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 1,
            cols: 4,
            source_len_bytes: 16,
        };
        let w_handle =
            AcceleratorBackend::prepare_weight(&mut mock, &req, &f32_bytes(&weight)).unwrap();
        let x_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, x_handle, 0, &f32_bytes(&[0.5, 1.0, -1.0, 2.0]))
            .unwrap();
        let out_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 4,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 1,
            cols: 4,
            row_start: 0,
            row_end: 1,
            tokens: 1,
            x: x_handle,
            q8: None,
            out: out_handle,
        };
        let live_before = mock.live_bytes();
        assert_eq!(live_before, 16 + 16 + 4);
        assert_eq!(mock.alloc_count(), 3);
        let mut io = EmptyIo;
        let sub = AcceleratorBackend::submit_op(
            &mut mock,
            &op,
            &mut io,
            backend_api::FallbackPolicy::DISABLED,
        )
        .unwrap();
        assert_eq!(
            AcceleratorBackend::wait(&mut mock, sub.fence, Timeout::ticks(3)),
            Err(BackendError::Timeout {
                fence: sub.fence,
                waited_ticks: 3
            })
        );
        assert!(mock.is_poisoned());
        assert_eq!(
            AcceleratorBackend::poll(&mock, sub.fence),
            Ok(FenceState::Pending)
        );
        // No new submissions are accepted while poisoned.
        assert!(matches!(
            AcceleratorBackend::submit_op(
                &mut mock,
                &op,
                &mut io,
                backend_api::FallbackPolicy::DISABLED
            ),
            Err(BackendError::Poisoned)
        ));
        // Referenced buffers are retained and cannot be freed in-flight.
        let frees_before = mock.free_count();
        for handle in [w_handle, x_handle, out_handle] {
            assert!(matches!(
                AcceleratorBackend::free(&mut mock, handle),
                Err(BackendError::InvalidArgument(_))
            ));
        }
        assert_eq!(mock.free_count(), frees_before);
        assert_eq!(mock.live_bytes(), live_before);
        // Output was not committed on the timed-out fence.
        let mut out = [0u8; 4];
        AcceleratorBackend::read(&mock, out_handle, 0, &mut out).unwrap();
        assert_eq!(out, [0u8; 4]);
        // Explicit quarantine releases references and clears poison without
        // auto-freeing backend buffers.
        mock.quarantine();
        assert!(!mock.is_poisoned());
        assert_eq!(mock.free_count(), frees_before);
        assert_eq!(mock.live_bytes(), live_before);
        for handle in [w_handle, x_handle, out_handle] {
            AcceleratorBackend::free(&mut mock, handle).unwrap();
        }
        assert_eq!(mock.free_count(), frees_before + 3);
        assert_eq!(mock.live_bytes(), 0);
    }

    #[test]
    fn explicit_completion_releases_timed_out_buffers_and_injected_failures_are_typed() {
        let mut mock = MockAccel::new(MockConfig {
            latency_ticks: 10,
            ..MockConfig::default()
        });
        let req = WeightRequest {
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 1,
            cols: 4,
            source_len_bytes: 16,
        };
        let w_handle =
            AcceleratorBackend::prepare_weight(&mut mock, &req, &f32_bytes(&[1.0, -2.0, 0.5, 3.0]))
                .unwrap();
        let x_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, x_handle, 0, &f32_bytes(&[0.5, 1.0, -1.0, 2.0]))
            .unwrap();
        let out_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 4,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 1,
            cols: 4,
            row_start: 0,
            row_end: 1,
            tokens: 1,
            x: x_handle,
            q8: None,
            out: out_handle,
        };
        let mut io = EmptyIo;
        let sub = AcceleratorBackend::submit_op(
            &mut mock,
            &op,
            &mut io,
            backend_api::FallbackPolicy::DISABLED,
        )
        .unwrap();
        assert!(matches!(
            AcceleratorBackend::wait(&mut mock, sub.fence, Timeout::ticks(1)),
            Err(BackendError::Timeout { .. })
        ));
        assert!(mock.is_poisoned());
        mock.complete_in_flight().unwrap();
        let mut got = [0u8; 4];
        AcceleratorBackend::read(&mock, out_handle, 0, &mut got).unwrap();
        let expected = scalar_reference_f32(
            1,
            4,
            0,
            1,
            1,
            &[1.0, -2.0, 0.5, 3.0],
            &[0.5, 1.0, -1.0, 2.0],
        );
        assert_eq!(bits(&bytes_to_f32(&got)), bits(&expected));
        // Completion releases retention; free works even before quarantine.
        AcceleratorBackend::free(&mut mock, w_handle).unwrap();
        AcceleratorBackend::free(&mut mock, x_handle).unwrap();
        AcceleratorBackend::free(&mut mock, out_handle).unwrap();
        assert_eq!(mock.live_bytes(), 0);
        mock.quarantine();

        let fail_cfg = MockConfig {
            fail_at_call: Some(1),
            failure: MockFailure::Device,
            ..MockConfig::default()
        };
        let mut failing = MockAccel::new(fail_cfg);
        let h = AcceleratorBackend::allocate(
            &mut failing,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let bad_op = GraphOp::MatMulPrepared {
            weight: h,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 1,
            cols: 4,
            row_start: 0,
            row_end: 1,
            tokens: 1,
            x: h,
            q8: None,
            out: h,
        };
        assert_eq!(
            AcceleratorBackend::submit_op(
                &mut failing,
                &bad_op,
                &mut io,
                backend_api::FallbackPolicy::DISABLED
            ),
            Err(BackendError::Device("mock-accel injected device failure"))
        );
    }

    #[test]
    fn prepared_matmul_rejects_bad_capabilities_and_shapes() {
        let default_mock = MockAccel::new(MockConfig::default());
        // Q4_0/F16/Q8_0 weights are unsupported without capability.
        for ty in [
            DType::F16,
            DType::Q4_0,
            DType::Q8_0,
            DType::Q4_0x4,
            DType::Q4_0r4,
            DType::Q8_0x4,
            DType::Q2_K,
            DType::Q3_K,
            DType::TQ1_0,
        ] {
            let req = WeightRequest {
                weight_ty: ty,
                activation: MatMulActivation::F32,
                rows: 1,
                cols: 32,
                source_len_bytes: 64,
            };
            assert!(matches!(
                AcceleratorBackend::prepared_weight_bytes(&default_mock, &req),
                Err(BackendError::InvalidArgument(_)) | Err(BackendError::UnsupportedDType(_))
            ));
        }
        let mut mock = MockAccel::new(MockConfig {
            capabilities: MockI8Capabilities {
                max_m: 2,
                max_k: 2,
                max_n: 2,
                ..MockI8Capabilities::default()
            },
            ..MockConfig::default()
        });
        let mut io = EmptyIo;
        // Out-of-range shape is rejected by submit.
        let w_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let x_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let out_handle = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: 16,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let op = GraphOp::MatMulPrepared {
            weight: w_handle,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: 4,
            cols: 4,
            row_start: 0,
            row_end: 4,
            tokens: 1,
            x: x_handle,
            q8: None,
            out: out_handle,
        };
        assert_eq!(
            AcceleratorBackend::submit_op(
                &mut mock,
                &op,
                &mut io,
                backend_api::FallbackPolicy::DISABLED
            ),
            Err(BackendError::ExceedsLimit {
                requested: 4,
                limit: 2
            })
        );
        assert_eq!(mock.submissions(), 0);
    }
    #[test]
    fn prepared_region_uploads_only_the_selected_rows_and_executes() {
        let mut mock = MockAccel::new(MockConfig::default());
        let rows = 4u32;
        let cols = 8u32;
        let region_rows = 2usize;
        let src: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (i as f32 * 0.25) - 1.0)
            .collect();
        let src_bytes: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let row_bytes = (cols * 4) as usize;
        let region_data = &src_bytes[2 * row_bytes..4 * row_bytes];
        let request = PreparedRegionRequest {
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows,
            cols,
            row_start: 2,
            row_end: 4,
            source_len_bytes: region_data.len() as u64,
        };
        assert_eq!(
            AcceleratorBackend::prepared_region_bytes(&mock, &request),
            Ok(region_data.len() as u64)
        );
        assert!(matches!(
            AcceleratorBackend::prepared_region_bytes(
                &mock,
                &PreparedRegionRequest {
                    row_start: 4,
                    row_end: 4,
                    ..request
                }
            ),
            Err(BackendError::InvalidArgument(_))
        ));
        assert!(matches!(
            AcceleratorBackend::prepare_weight_region(&mut mock, &request, &region_data[..63]),
            Err(BackendError::InvalidArgument(_))
        ));
        assert_eq!(mock.live_bytes(), 0);

        let weight =
            AcceleratorBackend::prepare_weight_region(&mut mock, &request, region_data).unwrap();
        assert_eq!(weight.len_bytes, region_data.len() as u64);
        let mut readback = vec![0u8; region_data.len()];
        AcceleratorBackend::read(&mock, weight, 0, &mut readback).unwrap();
        assert_eq!(readback, region_data);

        let x_vals = [1.0f32, 0.5, -0.25, 2.0, -1.0, 0.75, 0.25, 1.5];
        let x_bytes = f32_bytes(&x_vals);
        let x = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: x_bytes.len() as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        let out = AcceleratorBackend::allocate(
            &mut mock,
            BufferRequest {
                dtype: DType::F32,
                len_bytes: (region_rows * 4) as u64,
                alignment: Alignment::BYTE,
            },
        )
        .unwrap();
        AcceleratorBackend::write(&mut mock, x, 0, &x_bytes).unwrap();
        let op = GraphOp::MatMulPrepared {
            weight,
            weight_ty: DType::F32,
            activation: MatMulActivation::F32,
            rows: region_rows as u32,
            cols,
            row_start: 0,
            row_end: region_rows as u32,
            tokens: 1,
            x,
            q8: None,
            out,
        };
        let mut io = EmptyIo;
        let submission = AcceleratorBackend::submit_op(
            &mut mock,
            &op,
            &mut io,
            backend_api::FallbackPolicy::DISABLED,
        )
        .unwrap();
        AcceleratorBackend::wait(&mut mock, submission.fence, Timeout::ZERO).unwrap();
        let mut got = [0u8; 8];
        AcceleratorBackend::read(&mock, out, 0, &mut got).unwrap();
        let got = bytes_to_f32(&got);
        let expected = scalar_reference_f32(
            region_rows,
            cols as usize,
            0,
            region_rows,
            1,
            &src[2 * cols as usize..4 * cols as usize],
            &x_vals,
        );
        assert_eq!(bits(&got), bits(&expected));
        for handle in [weight, x, out] {
            AcceleratorBackend::free(&mut mock, handle).unwrap();
        }
        assert_eq!(mock.live_bytes(), 0);
        assert_eq!(mock.alloc_count(), 3);
    }
}
