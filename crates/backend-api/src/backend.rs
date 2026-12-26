//! The accelerator backend trait and device-buffer operations.

use crate::buffer::{Alignment, BackendError, BufferRequest, TensorHandle};
use crate::capabilities::{
    validate_matmul_contract, Capabilities, DType, DeviceClass, MatMulActivation,
};
use crate::fallback::FallbackPolicy;
use crate::graph::{validate_graph, GraphIo, GraphOp, OpGraph};
use crate::sync::{FenceId, FenceState, Submission, Timeout};
use crate::tq1::{Tq1Q8KMatmul, Tq1Q8KWeight};

/// Description of one weight matrix to prepare into backend-owned memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightRequest {
    pub weight_ty: DType,
    pub activation: MatMulActivation,
    pub rows: u32,
    pub cols: u32,
    pub source_len_bytes: u64,
}

impl WeightRequest {
    /// Checks structural shape/contract rules and the backend's declared
    /// capability for this weight and activation contract.
    pub fn validate_for(&self, caps: &Capabilities) -> Result<(), BackendError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(BackendError::InvalidArgument("matrix dimension is zero"));
        }
        if self.rows > caps.max_dim || self.cols > caps.max_dim {
            return Err(BackendError::ExceedsLimit {
                requested: self.rows.max(self.cols) as u64,
                limit: caps.max_dim as u64,
            });
        }
        if matches!(
            self.weight_ty,
            DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4_0x4 | DType::Q8_0x4
        ) && !self.cols.is_multiple_of(32)
        {
            return Err(BackendError::InvalidArgument(
                "quantized matrix cols must be a multiple of 32",
            ));
        }
        if self.weight_ty.is_q8_k_activated() && !self.cols.is_multiple_of(256) {
            return Err(BackendError::InvalidArgument(
                "K-quant matrix cols must be a multiple of 256",
            ));
        }
        validate_matmul_contract(self.weight_ty, self.activation)?;
        if matches!(
            self.weight_ty,
            DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4_0x4 | DType::Q8_0x4
        ) && self.activation == MatMulActivation::F32
            && !caps.q8_0_f32_activation
        {
            // Only reachable for Q8_0: Q4_0/Q4_0x4/Q8_0x4 + F32 was rejected above.
            return Err(BackendError::UnsupportedDType(self.weight_ty));
        }
        if !caps.supports_matmul_contract(self.weight_ty, self.activation) {
            return Err(BackendError::UnsupportedDType(self.weight_ty));
        }
        if self.source_len_bytes > caps.max_tensor_bytes {
            return Err(BackendError::ExceedsLimit {
                requested: self.source_len_bytes,
                limit: caps.max_tensor_bytes,
            });
        }
        Ok(())
    }
}

/// Description of one row region `[row_start, row_end)` of a larger weight
/// matrix to prepare into backend-owned memory. The supplied source bytes are
/// the exact contiguous region rows (region_rows × row_bytes); backends that
/// implement region preparation return a handle for a standalone
/// `row_end - row_start` × `cols` matrix, executed with `MatMulPrepared` using
/// `rows = row_end - row_start`, `row_start = 0`, `row_end = row_end - row_start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedRegionRequest {
    pub weight_ty: DType,
    pub activation: MatMulActivation,
    /// Full logical matrix row count.
    pub rows: u32,
    pub cols: u32,
    /// Half-open source row range within `0..rows`.
    pub row_start: u32,
    pub row_end: u32,
    /// Exact source byte length of the selected region.
    pub source_len_bytes: u64,
}

impl PreparedRegionRequest {
    /// Validates the row range and the region's shape/contract/capability
    /// rules using the same structural checks as [`WeightRequest`].
    pub fn validate_for(&self, caps: &Capabilities) -> Result<(), BackendError> {
        if self.row_start >= self.row_end || self.row_end > self.rows {
            return Err(BackendError::InvalidArgument(
                "invalid prepared region row range",
            ));
        }
        let region_rows = self.row_end - self.row_start;
        WeightRequest {
            weight_ty: self.weight_ty,
            activation: self.activation,
            rows: region_rows,
            cols: self.cols,
            source_len_bytes: self.source_len_bytes,
        }
        .validate_for(caps)
    }
}

/// Interface every accelerator (or CPU) implementation of the Phase 18
/// backend contract provides. See the crate-level docs for ownership,
/// synchronization and fallback rules.
pub trait AcceleratorBackend {
    /// Capabilities and limits; may be called at any time and must be cheap.
    fn capabilities(&self) -> Capabilities;

    /// Coarse device class of backend-owned memory for per-class accounting.
    /// Defaults to [`DeviceClass::Cpu`] so existing implementations keep
    /// compiling without changes.
    fn device_class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }

    /// Allocate a backend-owned buffer. Fails with `ExceedsLimit` or
    /// `OutOfMemory` rather than clamping; returns `UnsupportedCapability`
    /// when `Capabilities::supports_device_buffers` is false.
    fn allocate(&mut self, request: BufferRequest) -> Result<TensorHandle, BackendError>;

    /// Free a backend-owned buffer. Double free or stale handle returns
    /// `InvalidHandle`. Callers must wait for referencing submissions first.
    fn free(&mut self, handle: TensorHandle) -> Result<(), BackendError>;

    /// Copy `src` into backend-owned `handle` at byte `offset` (synchronous).
    fn write(&mut self, handle: TensorHandle, offset: u64, src: &[u8]) -> Result<(), BackendError>;

    /// Copy from backend-owned `handle` at byte `offset` into `dst`
    /// (synchronous; the caller must have waited for pending writes).
    fn read(&self, handle: TensorHandle, offset: u64, dst: &mut [u8]) -> Result<(), BackendError>;

    /// Accept and (synchronously or asynchronously) execute a whole graph.
    ///
    /// `policy` controls CPU fallback per op. The returned [`Submission`]
    /// carries the fence and per-op dispositions; inputs bound through `io`
    /// must remain valid until the returned fence completes.
    fn submit_graph(
        &mut self,
        graph: &OpGraph<'_>,
        io: &mut dyn GraphIo,
        policy: FallbackPolicy,
    ) -> Result<Submission, BackendError>;

    /// Execute a single op. Default implementation submits a one-op graph.
    fn submit_op(
        &mut self,
        op: &GraphOp,
        io: &mut dyn GraphIo,
        policy: FallbackPolicy,
    ) -> Result<Submission, BackendError> {
        let ops = [*op];
        self.submit_graph(&OpGraph::new(&ops), io, policy)
    }

    /// Non-blocking fence state query.
    fn poll(&self, fence: FenceId) -> Result<FenceState, BackendError>;

    /// Wait for `fence` for at most `timeout.max_ticks`. Returns `Ok(())` on
    /// completion, the sticky failure on a failed fence, or
    /// `Err(BackendError::Timeout { .. })` if still pending.
    fn wait(&mut self, fence: FenceId, timeout: Timeout) -> Result<(), BackendError>;

    /// Release a fence record after its completion/failure has been confirmed.
    /// Implementations may free bounded fence-log storage; the default is a
    /// no-op so existing adapters keep compiling. A fence is never reused.
    fn release_fence(&mut self, _fence: FenceId) -> Result<(), BackendError> {
        Ok(())
    }

    /// Explicit caller-directed adapter reset/quarantine hook. `Ok(())` means
    /// the device can no longer touch any buffer of an unreleased fence, so
    /// the owner may free retained handles. The default rejects: an adapter
    /// that cannot reset its device must never report that it did.
    fn quarantine(&mut self) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "adapter quarantine not supported",
        ))
    }

    /// Exact upper bound, in bytes, that the subsequent [`Self::prepare_weight`]
    /// for `request` will commit. Allocation-free. The default returns
    /// `request.source_len_bytes` (the raw GGML weight bytes).
    fn prepared_weight_bytes(&self, request: &WeightRequest) -> Result<u64, BackendError> {
        request.validate_for(&self.capabilities())?;
        Ok(request.source_len_bytes)
    }

    /// Prepare a weight into backend-owned memory, returning a handle owned
    /// exactly like an [`Self::allocate`] handle. The default allocates
    /// `source_len_bytes` and writes the raw GGML bytes unchanged; backends
    /// that pack weights override this and [`Self::prepared_weight_bytes`].
    fn prepare_weight(
        &mut self,
        request: &WeightRequest,
        data: &[u8],
    ) -> Result<TensorHandle, BackendError> {
        request.validate_for(&self.capabilities())?;
        if data.len() as u64 != request.source_len_bytes {
            return Err(BackendError::InvalidArgument(
                "weight data length does not match request",
            ));
        }
        let bound = self.prepared_weight_bytes(request)?;
        if bound != request.source_len_bytes {
            return Err(BackendError::InvalidArgument(
                "default prepare bound must equal source length",
            ));
        }
        let handle = self.allocate(BufferRequest {
            dtype: request.weight_ty,
            len_bytes: request.source_len_bytes,
            alignment: Alignment::BYTE,
        })?;
        if let Err(err) = self.write(handle, 0, data) {
            let _ = self.free(handle);
            return Err(err);
        }
        Ok(handle)
    }

    /// Exact upper bound, in bytes, that the subsequent
    /// [`Self::prepare_weight_region`] for `request` will commit, or a typed
    /// rejection when the backend cannot prepare paged weight regions. The
    /// default rejects with `UnsupportedCapability` so existing adapters
    /// remain valid and never silently prepare a whole matrix for a region.
    fn prepared_region_bytes(&self, request: &PreparedRegionRequest) -> Result<u64, BackendError> {
        request.validate_for(&self.capabilities())?;
        Err(BackendError::UnsupportedCapability(
            "region-prepared weights not supported",
        ))
    }

    /// Prepare only the requested source row region into backend-owned
    /// memory. `data` is exactly the region's source bytes. The default
    /// rejects with `UnsupportedCapability`; backends that support region
    /// upload override both this method and [`Self::prepared_region_bytes`].
    fn prepare_weight_region(
        &mut self,
        request: &PreparedRegionRequest,
        data: &[u8],
    ) -> Result<TensorHandle, BackendError> {
        request.validate_for(&self.capabilities())?;
        let _ = data;
        Err(BackendError::UnsupportedCapability(
            "region-prepared weights not supported",
        ))
    }

    /// Declares that this backend computes `TQ1_0` weights against
    /// already-rotated `Q8_K` activations (see [`crate::tq1`]). Only a backend
    /// returning true is offered such work; it must then implement the three
    /// methods below. The default declares nothing.
    fn tq1_q8_k(&self) -> bool {
        false
    }

    /// Exact upper bound on the bytes [`Self::prepare_tq1_q8_k_weight`] will
    /// commit, computed without allocating.
    fn tq1_q8_k_weight_bytes(&self, request: &Tq1Q8KWeight) -> Result<u64, BackendError> {
        let _ = request;
        Err(BackendError::UnsupportedCapability(
            "TQ1_0 with Q8_K activations not supported",
        ))
    }

    /// Prepares one `TQ1_0` matrix into backend-owned memory. The handle's
    /// `len_bytes` equals the reported bound and is released by [`Self::free`].
    fn prepare_tq1_q8_k_weight(
        &mut self,
        request: &Tq1Q8KWeight,
        data: &[u8],
    ) -> Result<TensorHandle, BackendError> {
        let _ = (request, data);
        Err(BackendError::UnsupportedCapability(
            "TQ1_0 with Q8_K activations not supported",
        ))
    }

    /// Submits one ternary matmul. As for [`Self::submit_op`], an error means
    /// nothing was accepted; otherwise the output is valid once the returned
    /// fence completes, and the report must claim one backend op and no
    /// fallback or numerical change.
    fn submit_tq1_q8_k(&mut self, op: &Tq1Q8KMatmul<'_>) -> Result<Submission, BackendError> {
        let _ = op;
        Err(BackendError::UnsupportedCapability(
            "TQ1_0 with Q8_K activations not supported",
        ))
    }

    /// Convenience helper: validate a graph with the shared structural rules.
    fn validate(&self, graph: &OpGraph<'_>) -> Result<(), BackendError> {
        validate_graph(graph)
    }
}
