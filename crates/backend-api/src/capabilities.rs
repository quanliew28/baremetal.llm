//! Backend capability discovery: operations, data types, limits and memory.

use compute::GgmlType;

use crate::buffer::{Alignment, BackendError};

/// Operation kinds covered by the Phase 18 inference contract.
///
/// These mirror the frozen `compute::Backend` methods; a new operation must be
/// added here and to [`crate::graph::GraphOp`] together.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    MatVec,
    MatMul,
    QuantizeRowQ8_0,
    QuantizeRowQ8_K,
    RmsNorm,
    Softmax,
    Dot,
    Axpy,
    SiluMul,
    AttentionHead,
    /// Gated DeltaNet single-token recurrence (Qwen3.5).
    DeltaNetStep,
    /// Embedding weight-row dequantisation (direct CPU op).
    Embedding,
    /// Rotary positional embedding application (direct CPU op).
    Rope,
    /// KV-cache row store/conversion (direct CPU op).
    KvStore,
    /// Qwen3.5 causal depthwise conv + SiLU (direct CPU op).
    ConvSilu,
    /// Qwen3.5 per-group L2 normalisation (direct CPU op).
    L2Norm,
    /// Qwen3.5 gated RMSNorm post-multiply (direct CPU op).
    GatedSilu,
    /// Qwen3.5 attention sigmoid gate multiply (direct CPU op).
    SigmoidMul,
}

impl OpKind {
    pub const ALL: [OpKind; 18] = [
        Self::MatVec,
        Self::MatMul,
        Self::QuantizeRowQ8_0,
        Self::QuantizeRowQ8_K,
        Self::RmsNorm,
        Self::Softmax,
        Self::Dot,
        Self::Axpy,
        Self::SiluMul,
        Self::AttentionHead,
        Self::DeltaNetStep,
        Self::Embedding,
        Self::Rope,
        Self::KvStore,
        Self::ConvSilu,
        Self::L2Norm,
        Self::GatedSilu,
        Self::SigmoidMul,
    ];

    /// Number of operation kinds (index range for counter arrays).
    pub const COUNT: usize = Self::ALL.len();

    /// Dense index in `0..COUNT` for counter arrays.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Single-bit mask for use in [`Capabilities::ops`].
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::MatVec => "matvec",
            Self::MatMul => "matmul",
            Self::QuantizeRowQ8_0 => "quantize_row_q8_0",
            Self::QuantizeRowQ8_K => "quantize_row_q8_k",
            Self::RmsNorm => "rmsnorm",
            Self::Softmax => "softmax",
            Self::Dot => "dot",
            Self::Axpy => "axpy",
            Self::SiluMul => "silu_mul",
            Self::AttentionHead => "attention_head",
            Self::DeltaNetStep => "delta_net_step",
            Self::Embedding => "embedding",
            Self::Rope => "rope",
            Self::KvStore => "kv_store",
            Self::ConvSilu => "conv_silu",
            Self::L2Norm => "l2_norm",
            Self::GatedSilu => "gated_silu",
            Self::SigmoidMul => "sigmoid_mul",
        }
    }
}

/// Data type of a tensor or GGML weight matrix.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    /// Interleaved four-row group layout of repacked Q4_0 weights (same
    /// bytes and per-block math as Q4_0, rows not individually contiguous).
    Q4_0x4,
    /// Four-row group layout of Q4_0 weights with whole blocks side by side,
    /// for CPUs without DotProd (same bytes and per-block math as Q4_0).
    Q4_0r4,
    /// Interleaved four-row group layout of repacked Q8_0 weights (same
    /// bytes and per-block math as Q8_0, rows not individually contiguous).
    Q8_0x4,
    /// K-quant 4-bit affine super-block (`QK_K = 256` elements); pairs with
    /// `Q8_K` activations (not wired through `MatMulActivation` yet).
    Q4_K,
    /// K-quant 5-bit affine super-block; pairs with `Q8_K` activations.
    Q5_K,
    /// K-quant 6-bit signed-scale super-block; pairs with `Q8_K` activations.
    Q6_K,
    /// `Q8_K` activation super-block (not a GGML weight type; activation-only
    /// dtype used by graph tensor specs and capability masks).
    Q8_K,
    /// K-quant 2-bit affine super-block; pairs with `Q8_K` activations.
    /// Declared after `Q8_K` so existing [`Self::bit`] values do not move.
    Q2_K,
    /// K-quant 3-bit signed-scale super-block; pairs with `Q8_K` activations.
    Q3_K,
    /// Ternary super-block; pairs with `Q8_K` activations.
    TQ1_0,
    /// Interleaved four-row group layout of repacked Q4_K weights (same bytes
    /// per row and block as Q4_K, rows not individually contiguous). Declared
    /// last so existing [`Self::bit`] values do not move.
    Q4_Kx4,
    /// The same for repacked Q6_K weights.
    Q6_Kx4,
    /// 4-bit affine blocks of 32 with a minimum; consumed with `Q8_0`
    /// activations. Declared last so existing [`Self::bit`] values do not move.
    Q4_1,
}

impl DType {
    pub const ALL: [DType; 16] = [
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q8_0,
        Self::Q4_0x4,
        Self::Q4_0r4,
        Self::Q8_0x4,
        Self::Q4_K,
        Self::Q5_K,
        Self::Q6_K,
        Self::Q2_K,
        Self::Q3_K,
        Self::TQ1_0,
        Self::Q4_Kx4,
        Self::Q6_Kx4,
        Self::Q4_1,
    ];

    /// Whether this is a weight dtype consumed with `Q8_K` activations.
    pub const fn is_q8_k_activated(self) -> bool {
        !matches!(self, Self::Q8_K) && self.to_ggml().is_q8_k_activated()
    }

    /// Single-bit mask for use in [`Capabilities::weight_dtypes`] and
    /// [`Capabilities::activation_dtypes`].
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0x4 => "Q4_0x4",
            Self::Q4_0r4 => "Q4_0r4",
            Self::Q8_0x4 => "Q8_0x4",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::TQ1_0 => "TQ1_0",
            Self::Q4_Kx4 => "Q4_Kx4",
            Self::Q6_Kx4 => "Q6_Kx4",
            Self::Q4_1 => "Q4_1",
        }
    }

    pub const fn to_ggml(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0x4 => GgmlType::Q4_0x4,
            Self::Q4_0r4 => GgmlType::Q4_0r4,
            Self::Q8_0x4 => GgmlType::Q8_0x4,
            Self::Q4_K => GgmlType::Q4_K,
            Self::Q5_K => GgmlType::Q5_K,
            Self::Q6_K => GgmlType::Q6_K,
            Self::Q8_K => panic!("Q8_K is an activation type, not a GGML weight type"),
            Self::Q2_K => GgmlType::Q2_K,
            Self::Q3_K => GgmlType::Q3_K,
            Self::TQ1_0 => GgmlType::TQ1_0,
            Self::Q4_Kx4 => GgmlType::Q4_Kx4,
            Self::Q6_Kx4 => GgmlType::Q6_Kx4,
            Self::Q4_1 => GgmlType::Q4_1,
        }
    }

    pub const fn from_ggml(ty: GgmlType) -> Self {
        match ty {
            GgmlType::F32 => Self::F32,
            GgmlType::F16 => Self::F16,
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q4_0x4 => Self::Q4_0x4,
            GgmlType::Q4_0r4 => Self::Q4_0r4,
            GgmlType::Q4_1 => Self::Q4_1,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q8_0x4 => Self::Q8_0x4,
            GgmlType::Q4_K => Self::Q4_K,
            GgmlType::Q5_K => Self::Q5_K,
            GgmlType::Q6_K => Self::Q6_K,
            GgmlType::Q2_K => Self::Q2_K,
            GgmlType::Q3_K => Self::Q3_K,
            GgmlType::TQ1_0 => Self::TQ1_0,
            GgmlType::Q4_Kx4 => Self::Q4_Kx4,
            GgmlType::Q6_Kx4 => Self::Q6_Kx4,
        }
    }
}

/// Activation contract of a matmul with a prepared (backend-resident) weight.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatMulActivation {
    /// f32 activations. The baremetal Q8_0 weight contract instead uses
    /// [`Self::Q8_0Quantized`]; Q8_0 weights with f32 activations are accepted
    /// only by a backend with [`Capabilities::q8_0_f32_activation`].
    F32,
    /// Existing baremetal contract: raw Q8_0 quantized activations with an
    /// integer block dot.
    Q8_0Quantized,
    /// K-quant contract: raw Q8_K super-block activations paired with
    /// K-family weights ([`DType::is_q8_k_activated`]).
    Q8_KQuantized,
}

impl MatMulActivation {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q8_0Quantized => "Q8_0Quantized",
            Self::Q8_KQuantized => "Q8_KQuantized",
        }
    }
}

/// Structural validity of one `(weight_ty, activation)` matmul contract.
///
/// Backend-specific capability checks (such as
/// [`Capabilities::q8_0_f32_activation`]) are performed separately.
pub const fn validate_matmul_contract(
    weight_ty: DType,
    activation: MatMulActivation,
) -> Result<(), BackendError> {
    match (weight_ty, activation) {
        (DType::F32 | DType::F16 | DType::Q8_0, MatMulActivation::F32) => Ok(()),
        (
            DType::Q4_0 | DType::Q4_1 | DType::Q4_0x4 | DType::Q4_0r4 | DType::Q8_0x4,
            MatMulActivation::F32,
        ) => Err(BackendError::InvalidArgument(
            "f32 activation is forbidden for Q4_0/Q4_1/Q4_0x4/Q4_0r4/Q8_0x4 weights",
        )),
        (
            DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4_0x4 | DType::Q4_0r4 | DType::Q8_0x4,
            MatMulActivation::Q8_0Quantized,
        ) => Ok(()),
        (DType::F32 | DType::F16, MatMulActivation::Q8_0Quantized) => Err(
            BackendError::InvalidArgument("quantized activation requires quantized weights"),
        ),
        (
            DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::Q4_Kx4
            | DType::Q6_Kx4
            | DType::Q2_K
            | DType::Q3_K
            | DType::TQ1_0,
            MatMulActivation::Q8_KQuantized,
        ) => Ok(()),
        (
            DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::Q4_Kx4
            | DType::Q6_Kx4
            | DType::Q2_K
            | DType::Q3_K
            | DType::TQ1_0,
            MatMulActivation::F32,
        ) => Err(BackendError::InvalidArgument(
            "K-quant matmul requires Q8_K activation, not f32",
        )),
        (
            DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::Q4_Kx4
            | DType::Q6_Kx4
            | DType::Q2_K
            | DType::Q3_K
            | DType::TQ1_0,
            MatMulActivation::Q8_0Quantized,
        ) => Err(BackendError::InvalidArgument(
            "K-quant matmul requires Q8_K activation, not Q8_0",
        )),
        (
            DType::F32
            | DType::F16
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q8_0
            | DType::Q4_0x4
            | DType::Q4_0r4
            | DType::Q8_0x4,
            MatMulActivation::Q8_KQuantized,
        ) => Err(BackendError::InvalidArgument(
            "Q8_K activation requires K-quant weights",
        )),
        (DType::Q8_K, _) => Err(BackendError::InvalidArgument(
            "Q8_K is an activation dtype, not a weight type",
        )),
    }
}

/// Broad class of an implementation, for logs and records only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// Portable scalar CPU reference.
    CpuReference,
    /// Optimised CPU (for example NEON/SDOT).
    CpuSimd,
    /// Non-CPU accelerator (GPU, DSP, NPU).
    Accelerator,
    /// Host test double.
    Fake,
}

/// Coarse device class declared by a backend for memory accounting/placement.
/// This is an accounting label only: a backend still declares its concrete
/// operations, dtypes and limits in [`Capabilities`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceClass {
    /// Host CPU (including OUNPU CPU backends and baremetal.llm CPU).
    #[default]
    Cpu,
    /// GPU device (for example a Vulkan-backed adapter).
    Gpu,
    /// DSP device (for example Hexagon/HVX when an adapter exists).
    Dsp,
}

impl DeviceClass {
    /// All device classes in stable order.
    pub const ALL: [Self; 3] = [Self::Cpu, Self::Gpu, Self::Dsp];

    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Dsp => "dsp",
        }
    }
}

/// Static description of what a backend accepts. A backend must reject work
/// outside these limits with a typed error; it must never silently clamp or
/// fall back unless the caller's [`crate::fallback::FallbackPolicy`] allows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Stable identifier for benchmark/evidence records.
    pub name: &'static str,
    pub kind: BackendKind,
    /// Bitmask of [`OpKind::bit`] values the backend executes itself.
    pub ops: u32,
    /// Bitmask of [`DType::bit`] weights accepted by matrix ops.
    pub weight_dtypes: u32,
    /// Bitmask of [`DType::bit`] activation/result types.
    pub activation_dtypes: u32,
    /// Whether the backend accepts `Q8_0` weights with f32 activations
    /// ([`MatMulActivation::F32`]). Defaults to `false` (the baremetal
    /// contract quantizes activations for quantized weights).
    pub q8_0_f32_activation: bool,
    /// Largest single tensor buffer the backend accepts, in bytes.
    pub max_tensor_bytes: u64,
    /// Total backend memory budget, when fixed (`None` = host memory).
    pub total_memory_bytes: Option<u64>,
    /// Maximum token batch for `MatMul` (`0` = no batched matmul).
    pub max_batch_tokens: u32,
    /// Maximum dimension (rows, cols, head_dim, kv_len) accepted.
    pub max_dim: u32,
    /// Whether the backend has its own backend-owned buffer allocator.
    pub supports_device_buffers: bool,
    /// Whether [`crate::backend::AcceleratorBackend::submit_graph`] accepts a
    /// whole graph in one submission (otherwise it is executed op by op).
    pub accepts_whole_graph: bool,
    /// Whether completion is asynchronous (a submitted fence can be pending).
    pub asynchronous: bool,
    /// Alignment required from host-owned buffers bound to this backend.
    pub host_alignment: Alignment,
    /// Largest graph accepted by one `submit_graph` call.
    pub max_graph_ops: u32,
}

impl Capabilities {
    /// Everything the CPU reference backend implements.
    pub const fn cpu_reference(name: &'static str, max_tensor_bytes: u64, max_dim: u32) -> Self {
        Self {
            name,
            kind: BackendKind::CpuReference,
            ops: all_ops_mask(),
            weight_dtypes: all_dtypes_mask(),
            activation_dtypes: DType::F32.bit() | DType::Q8_0.bit() | DType::Q8_K.bit(),
            q8_0_f32_activation: false,
            max_tensor_bytes,
            total_memory_bytes: None,
            max_batch_tokens: u32::MAX,
            max_dim,
            supports_device_buffers: false,
            accepts_whole_graph: true,
            asynchronous: false,
            host_alignment: Alignment::F32,
            max_graph_ops: crate::graph::MAX_GRAPH_OPS,
        }
    }

    pub const fn supports_op(&self, op: OpKind) -> bool {
        (self.ops & op.bit()) != 0
    }

    pub const fn supports_weight(&self, dtype: DType) -> bool {
        (self.weight_dtypes & dtype.bit()) != 0
    }

    pub const fn supports_activation(&self, dtype: DType) -> bool {
        (self.activation_dtypes & dtype.bit()) != 0
    }

    /// Whether this backend accepts a structurally valid weight/activation
    /// matmul contract.
    pub const fn supports_matmul_contract(
        &self,
        weight_ty: DType,
        activation: MatMulActivation,
    ) -> bool {
        if validate_matmul_contract(weight_ty, activation).is_err() {
            return false;
        }
        if !self.supports_weight(weight_ty) {
            return false;
        }
        match activation {
            MatMulActivation::F32 => {
                if matches!(weight_ty, DType::Q8_0) {
                    self.q8_0_f32_activation && self.supports_activation(DType::F32)
                } else {
                    self.supports_activation(DType::F32)
                }
            }
            MatMulActivation::Q8_0Quantized => self.supports_activation(DType::Q8_0),
            MatMulActivation::Q8_KQuantized => self.supports_activation(DType::Q8_K),
        }
    }
}

/// Bitmask with every [`OpKind`] set.
pub const fn all_ops_mask() -> u32 {
    let mut mask = 0u32;
    let mut i = 0;
    while i < OpKind::ALL.len() {
        mask |= OpKind::ALL[i].bit();
        i += 1;
    }
    mask
}

/// Bitmask with every [`DType`] set.
pub const fn all_dtypes_mask() -> u32 {
    let mut mask = 0u32;
    let mut i = 0;
    while i < DType::ALL.len() {
        mask |= DType::ALL[i].bit();
        i += 1;
    }
    mask
}
