//! Host tests for the backend interface contract: scalar adapter parity with
//! `compute::Backend`, fake accelerator lifecycle, synchronization, error
//! propagation and CPU fallback policy. No hardware is touched.

extern crate std;

use alloc::vec;
use std::collections::BTreeMap;
use std::vec::Vec;

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::{Activation, Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, QK};
use platform_api::CpuFeatures;

use crate::backend::{AcceleratorBackend, PreparedRegionRequest, WeightRequest};
use crate::buffer::{check_host_alignment, Alignment, BackendError, BufferRequest, TensorHandle};
use crate::capabilities::{
    all_dtypes_mask, all_ops_mask, BackendKind, Capabilities, DType, MatMulActivation, OpKind,
};
use crate::cpu_exec::{CpuExecutor, OpCounters, OpCounts};
use crate::fallback::{
    CpuFallback, ExecutionReport, FallbackMode, FallbackPolicy, NumericalClass, OpDisposition,
};
use crate::graph::{
    validate_graph, AttentionFn, AxpyFn, F32PairFn, F32UnaryFn, GraphIo, GraphOp, MatMulFn,
    OpGraph, QuantizeFn, TensorId,
};
use crate::scalar_adapter::ScalarAdapter;
use crate::sync::{FenceId, FenceState, Submission, Timeout};

/// Host-side tensor arena implementing `GraphIo` with owned test vectors.
struct HostArena {
    f32s: BTreeMap<TensorId, Vec<f32>>,
    bytes: BTreeMap<TensorId, Vec<u8>>,
}

impl HostArena {
    fn new() -> Self {
        Self {
            f32s: BTreeMap::new(),
            bytes: BTreeMap::new(),
        }
    }

    fn put_f32(&mut self, id: u32, data: &[f32]) -> TensorId {
        let id = TensorId(id);
        self.f32s.insert(id, data.to_vec());
        id
    }

    fn put_bytes(&mut self, id: u32, data: &[u8]) -> TensorId {
        let id = TensorId(id);
        self.bytes.insert(id, data.to_vec());
        id
    }

    fn f32(&self, id: TensorId) -> &[f32] {
        self.f32s.get(&id).expect("f32 tensor")
    }

    fn bytes(&self, id: TensorId) -> &[u8] {
        self.bytes.get(&id).expect("bytes tensor")
    }

    fn take_f32(&mut self, id: TensorId) -> Result<Vec<f32>, BackendError> {
        self.f32s.remove(&id).ok_or(BackendError::MissingTensor(id))
    }

    fn take_bytes(&mut self, id: TensorId) -> Result<Vec<u8>, BackendError> {
        self.bytes
            .remove(&id)
            .ok_or(BackendError::MissingTensor(id))
    }

    fn restore_f32(&mut self, id: TensorId, v: Vec<f32>) {
        self.f32s.insert(id, v);
    }

    fn restore_bytes(&mut self, id: TensorId, v: Vec<u8>) {
        self.bytes.insert(id, v);
    }
}

impl GraphIo for HostArena {
    fn matvec(
        &mut self,
        weight: TensorId,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
        f: &mut MatMulFn<'_>,
    ) -> Result<(), BackendError> {
        let w = self.take_bytes(weight)?;
        let xv = self.take_f32(x)?;
        let q8v = match q8 {
            Some(id) => Some(self.take_bytes(id)?),
            None => None,
        };
        let mut o = self.take_f32(out)?;
        f(&w, &xv, q8v.as_deref(), &mut o);
        self.restore_bytes(weight, w);
        self.restore_f32(x, xv);
        if let (Some(id), Some(v)) = (q8, q8v) {
            self.restore_bytes(id, v);
        }
        self.restore_f32(out, o);
        Ok(())
    }

    fn matmul(
        &mut self,
        weight: TensorId,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
        f: &mut MatMulFn<'_>,
    ) -> Result<(), BackendError> {
        self.matvec(weight, x, q8, out, f)
    }

    fn quantize_row_q8_0(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut QuantizeFn<'_>,
    ) -> Result<(), BackendError> {
        let xv = self.take_f32(x)?;
        let mut o = self.take_bytes(out)?;
        f(&xv, &mut o);
        self.restore_f32(x, xv);
        self.restore_bytes(out, o);
        Ok(())
    }

    fn quantize_row_q8_k(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut QuantizeFn<'_>,
    ) -> Result<(), BackendError> {
        let xv = self.take_f32(x)?;
        let mut o = self.take_bytes(out)?;
        f(&xv, &mut o);
        self.restore_f32(x, xv);
        self.restore_bytes(out, o);
        Ok(())
    }

    fn rmsnorm(
        &mut self,
        x: TensorId,
        weight: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        let xv = self.take_f32(x)?;
        let w = self.take_f32(weight)?;
        let mut o = self.take_f32(out)?;
        f(&xv, &w, &mut o);
        self.restore_f32(x, xv);
        self.restore_f32(weight, w);
        self.restore_f32(out, o);
        Ok(())
    }

    fn softmax(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut F32UnaryFn<'_>,
    ) -> Result<(), BackendError> {
        let xv = self.take_f32(x)?;
        let mut o = self.take_f32(out)?;
        f(&xv, &mut o);
        self.restore_f32(x, xv);
        self.restore_f32(out, o);
        Ok(())
    }

    fn dot(
        &mut self,
        a: TensorId,
        b: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        let av = self.take_f32(a)?;
        let bv = self.take_f32(b)?;
        let mut o = self.take_f32(out)?;
        f(&av, &bv, &mut o);
        self.restore_f32(a, av);
        self.restore_f32(b, bv);
        self.restore_f32(out, o);
        Ok(())
    }

    fn axpy(
        &mut self,
        alpha: f32,
        x: TensorId,
        y: TensorId,
        out: TensorId,
        f: &mut AxpyFn<'_>,
    ) -> Result<(), BackendError> {
        let xv = self.take_f32(x)?;
        let yv = self.take_f32(y)?;
        let mut o = self.take_f32(out)?;
        f(alpha, &xv, &yv, &mut o);
        self.restore_f32(x, xv);
        self.restore_f32(y, yv);
        self.restore_f32(out, o);
        Ok(())
    }

    fn silu_mul(
        &mut self,
        gate: TensorId,
        up: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        let g = self.take_f32(gate)?;
        let u = self.take_f32(up)?;
        let mut o = self.take_f32(out)?;
        f(&g, &u, &mut o);
        self.restore_f32(gate, g);
        self.restore_f32(up, u);
        self.restore_f32(out, o);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_net_step(
        &mut self,
        state: TensorId,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        beta: f32,
        gate: f32,
        delta: TensorId,
        out: TensorId,
        f: &mut crate::graph::DeltaNetFn<'_>,
    ) -> Result<(), BackendError> {
        let mut st = self.take_f32(state)?;
        let qv = self.take_f32(q)?;
        let kv = self.take_f32(k)?;
        let vv = self.take_f32(v)?;
        let mut dv = self.take_f32(delta)?;
        let mut ov = self.take_f32(out)?;
        f(&mut st, &qv, &kv, &vv, beta, gate, &mut dv, &mut ov);
        self.restore_f32(state, st);
        self.restore_f32(q, qv);
        self.restore_f32(k, kv);
        self.restore_f32(v, vv);
        self.restore_f32(delta, dv);
        self.restore_f32(out, ov);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        &mut self,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        scores: TensorId,
        out: TensorId,
        _kv_len: usize,
        _head_dim: usize,
        _scale: f32,
        f: &mut AttentionFn<'_>,
    ) -> Result<(), BackendError> {
        let qv = self.take_f32(q)?;
        let kv = self.take_f32(k)?;
        let vv = self.take_f32(v)?;
        let mut sc = self.take_f32(scores)?;
        let mut o = self.take_f32(out)?;
        f(&qv, &kv, &vv, &mut sc, &mut o);
        self.restore_f32(q, qv);
        self.restore_f32(k, kv);
        self.restore_f32(v, vv);
        self.restore_f32(scores, sc);
        self.restore_f32(out, o);
        Ok(())
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Fake accelerator backend with backend-owned buffers and async fences.
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct FakeSlot {
    generation: u32,
    data: Option<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct FenceRecord {
    ready_tick: u64,
    result: Result<(), BackendError>,
}

struct FakeBackend {
    caps: Capabilities,
    cpu: ScalarAdapter,
    fallback_numerical: NumericalClass,
    clock: u64,
    latency: u64,
    fail_at_op: Option<u32>,
    fences: Vec<FenceRecord>,
    slots: Vec<FakeSlot>,
    used_bytes: u64,
}

impl FakeBackend {
    fn new(unsupported: &[OpKind]) -> Self {
        let mut ops = all_ops_mask();
        for op in unsupported {
            ops &= !op.bit();
        }
        let caps = Capabilities {
            name: "fake-async",
            kind: BackendKind::Fake,
            ops,
            weight_dtypes: all_dtypes_mask(),
            activation_dtypes: DType::F32.bit() | DType::Q8_0.bit(),
            q8_0_f32_activation: false,
            max_tensor_bytes: 4096,
            total_memory_bytes: Some(8192),
            max_batch_tokens: 32,
            max_dim: 1024,
            supports_device_buffers: true,
            accepts_whole_graph: true,
            asynchronous: true,
            host_alignment: Alignment::F32,
            max_graph_ops: 256,
        };
        Self {
            caps,
            cpu: ScalarAdapter::default(),
            fallback_numerical: NumericalClass::BitExact,
            clock: 0,
            latency: 0,
            fail_at_op: None,
            fences: Vec::new(),
            slots: Vec::new(),
            used_bytes: 0,
        }
    }

    fn advance(&mut self, ticks: u64) {
        self.clock += ticks;
    }

    fn slot_mut(&mut self, handle: TensorHandle) -> Result<&mut Vec<u8>, BackendError> {
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        if slot.generation != handle.generation {
            return Err(BackendError::InvalidHandle);
        }
        slot.data.as_mut().ok_or(BackendError::InvalidHandle)
    }

    fn slot(&self, handle: TensorHandle) -> Result<&Vec<u8>, BackendError> {
        let slot = self
            .slots
            .get(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        if slot.generation != handle.generation {
            return Err(BackendError::InvalidHandle);
        }
        slot.data.as_ref().ok_or(BackendError::InvalidHandle)
    }

    fn fence(&self, fence: FenceId) -> Result<FenceRecord, BackendError> {
        let idx = (fence.0 as usize)
            .checked_sub(1)
            .ok_or(BackendError::InvalidFence(fence))?;
        self.fences
            .get(idx)
            .copied()
            .ok_or(BackendError::InvalidFence(fence))
    }
}

impl AcceleratorBackend for FakeBackend {
    fn capabilities(&self) -> Capabilities {
        self.caps
    }

    fn allocate(&mut self, request: BufferRequest) -> Result<TensorHandle, BackendError> {
        if request.len_bytes == 0 {
            return Err(BackendError::InvalidArgument("zero-length buffer"));
        }
        if request.len_bytes > self.caps.max_tensor_bytes {
            return Err(BackendError::ExceedsLimit {
                requested: request.len_bytes,
                limit: self.caps.max_tensor_bytes,
            });
        }
        let total = self.caps.total_memory_bytes.unwrap_or(u64::MAX);
        let available = total.saturating_sub(self.used_bytes);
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
            self.slots[i].generation = self.slots[i].generation.wrapping_add(1);
            if self.slots[i].generation == 0 {
                self.slots[i].generation = 1;
            }
            self.slots[i].data = Some(data);
            i
        } else {
            self.slots.push(FakeSlot {
                generation: 1,
                data: Some(data),
            });
            self.slots.len() - 1
        };
        self.used_bytes += request.len_bytes;
        Ok(TensorHandle {
            slot: slot_index as u32,
            generation: self.slots[slot_index].generation,
            len_bytes: request.len_bytes,
            alignment: request.alignment,
        })
    }

    fn free(&mut self, handle: TensorHandle) -> Result<(), BackendError> {
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .ok_or(BackendError::InvalidHandle)?;
        if slot.generation != handle.generation || slot.data.is_none() {
            return Err(BackendError::InvalidHandle);
        }
        self.used_bytes = self.used_bytes.saturating_sub(handle.len_bytes);
        slot.data = None;
        slot.generation = slot.generation.wrapping_add(1);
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
        let data = self.slot_mut(handle)?;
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
        let data = self.slot(handle)?;
        dst.copy_from_slice(&data[offset as usize..end as usize]);
        Ok(())
    }

    fn submit_graph(
        &mut self,
        graph: &OpGraph<'_>,
        io: &mut dyn GraphIo,
        policy: FallbackPolicy,
    ) -> Result<Submission, BackendError> {
        validate_graph(graph)?;
        if graph.len() > self.caps.max_graph_ops as usize {
            return Err(BackendError::InvalidArgument("graph exceeds max_graph_ops"));
        }
        // First pass: decide dispositions before mutating any tensor, so a
        // policy/validation error rejects the whole submission.
        let mut report = ExecutionReport::new(graph.len());
        let mut plan: Vec<(bool, OpDisposition)> = Vec::with_capacity(graph.len());
        for (index, op) in graph.ops.iter().enumerate() {
            let kind = op.kind();
            if self.caps.supports_op(kind) {
                plan.push((false, OpDisposition::Backend));
                report.record(OpDisposition::Backend);
            } else {
                let disposition = crate::fallback::fallback_disposition(
                    policy,
                    index as u32,
                    kind,
                    self.fallback_numerical,
                )?;
                plan.push((true, disposition));
                report.record(disposition);
            }
        }
        let failure = self.fail_at_op.and_then(|idx| {
            graph
                .ops
                .get(idx as usize)
                .map(|op| BackendError::OpFailed {
                    op: op.kind(),
                    op_index: idx,
                })
        });
        for (index, op) in graph.ops.iter().enumerate() {
            if self.fail_at_op == Some(index as u32) {
                break;
            }
            let _ = plan[index];
            self.cpu.execute_op(op, io)?;
        }
        // Replace the provisional disposition vector with the checked plan
        // (identical content; kept explicit for clarity).
        report.dispositions = plan.iter().map(|(_, d)| *d).collect();
        let fence_id = self.fences.len() as u32 + 1;
        let ready_tick = self.clock + self.latency;
        self.fences.push(FenceRecord {
            ready_tick,
            result: match failure {
                Some(err) => Err(err),
                None => Ok(()),
            },
        });
        Ok(Submission {
            fence: FenceId(fence_id),
            report,
        })
    }

    fn poll(&self, fence: FenceId) -> Result<FenceState, BackendError> {
        let rec = self.fence(fence)?;
        if self.clock >= rec.ready_tick {
            match rec.result {
                Ok(()) => Ok(FenceState::Complete),
                Err(e) => Ok(FenceState::Failed(e)),
            }
        } else {
            Ok(FenceState::Pending)
        }
    }

    fn wait(&mut self, fence: FenceId, timeout: Timeout) -> Result<(), BackendError> {
        let rec = self.fence(fence)?;
        if self.clock >= rec.ready_tick {
            return rec.result;
        }
        let remaining = rec.ready_tick - self.clock;
        if timeout.max_ticks >= remaining {
            self.clock = rec.ready_tick;
            rec.result
        } else {
            self.clock += timeout.max_ticks;
            Err(BackendError::Timeout {
                fence,
                waited_ticks: timeout.max_ticks,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Capabilities and buffers
// ---------------------------------------------------------------------------

#[test]
fn capabilities_and_alignment_queries() {
    let adapter = ScalarAdapter::default();
    let caps = adapter.capabilities();
    assert_eq!(caps.kind, BackendKind::CpuReference);
    assert_eq!(caps.name, "scalar");
    assert_eq!(caps.ops, all_ops_mask());
    for op in OpKind::ALL {
        assert!(caps.supports_op(op), "scalar supports {}", op.name());
        assert_eq!(op.bit().count_ones(), 1);
    }
    for ty in DType::ALL {
        assert!(caps.supports_weight(ty));
        assert_eq!(DType::from_ggml(ty.to_ggml()), ty);
    }
    assert!(caps.supports_activation(DType::F32));
    assert!(caps.supports_activation(DType::Q8_0));
    assert!(!caps.supports_device_buffers);
    assert!(caps.accepts_whole_graph);
    assert!(!caps.asynchronous);

    let fake = FakeBackend::new(&[OpKind::AttentionHead, OpKind::Softmax]);
    let fc = fake.capabilities();
    assert_eq!(fc.kind, BackendKind::Fake);
    assert!(!fc.supports_op(OpKind::AttentionHead));
    assert!(!fc.supports_op(OpKind::Softmax));
    assert!(fc.supports_op(OpKind::MatVec));
    assert!(fc.supports_device_buffers);
    assert!(fc.asynchronous);

    assert_eq!(Alignment::new(0), None);
    assert_eq!(Alignment::new(3), None);
    assert_eq!(Alignment::new(4), Some(Alignment::F32));
    assert_eq!(Alignment::new(4096), Some(Alignment::PAGE4K));
    assert_eq!(Alignment::PAGE4K.align_up(4097), Some(8192));
    assert_eq!(Alignment::PAGE4K.align_up(0), Some(0));
    assert_eq!(Alignment::PAGE4K.align_up(u64::MAX), None);
    #[repr(align(32))]
    struct Aligned([u8; 64]);
    let aligned = Aligned([0u8; 64]);
    assert!(Alignment::F32.accepts_slice(&aligned.0));
    assert!(Alignment::SIMD32.accepts_slice(&aligned.0));
    let raw = [0u8; 8];
    assert!(Alignment::BYTE.accepts_slice(&raw));
    assert_eq!(check_host_alignment(&raw, Alignment::BYTE), Ok(()));
}

#[test]
fn device_buffer_lifecycle_bounds_and_limits() {
    let mut fake = FakeBackend::new(&[]);
    // Misaligned host slice is rejected by the helper (stack alignment is at
    // least 1, so ask for page alignment on a stack slice).
    let stack = [0u8; 8];
    assert!(matches!(
        check_host_alignment(&stack, Alignment::PAGE4K),
        Err(BackendError::Misaligned { .. })
    ));

    let req = BufferRequest {
        dtype: DType::F32,
        len_bytes: 64,
        alignment: Alignment::SIMD32,
    };
    let h = fake.allocate(req).unwrap();
    assert_eq!(h.len_bytes, 64);
    assert_eq!(h.alignment, Alignment::SIMD32);

    fake.write(h, 0, &[1, 2, 3, 4]).unwrap();
    fake.write(h, 60, &[9, 8, 7, 6]).unwrap();
    let mut out = [0u8; 4];
    fake.read(h, 60, &mut out).unwrap();
    assert_eq!(out, [9, 8, 7, 6]);
    assert_eq!(
        fake.write(h, 62, &[0, 0, 0]),
        Err(BackendError::OutOfBounds {
            offset: 62,
            len: 3,
            capacity: 64
        })
    );
    assert_eq!(
        fake.read(h, 65, &mut out),
        Err(BackendError::OutOfBounds {
            offset: 65,
            len: 4,
            capacity: 64
        })
    );

    // Per-tensor and total-memory limits are typed errors, not clamps.
    assert_eq!(
        fake.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 4097,
            alignment: Alignment::BYTE,
        }),
        Err(BackendError::ExceedsLimit {
            requested: 4097,
            limit: 4096
        })
    );
    let h2 = fake
        .allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 4096,
            alignment: Alignment::PAGE4K,
        })
        .unwrap();
    let h3 = fake
        .allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 4000,
            alignment: Alignment::BYTE,
        })
        .unwrap();
    assert_eq!(
        fake.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 64,
            alignment: Alignment::BYTE,
        }),
        Err(BackendError::OutOfMemory {
            requested: 64,
            available: 8192 - 64 - 4096 - 4000
        })
    );
    assert_eq!(
        fake.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 0,
            alignment: Alignment::BYTE,
        }),
        Err(BackendError::InvalidArgument("zero-length buffer"))
    );

    // Free invalidates the handle and stale generations are rejected.
    fake.free(h).unwrap();
    assert_eq!(fake.free(h), Err(BackendError::InvalidHandle));
    assert_eq!(fake.write(h, 0, &[1]), Err(BackendError::InvalidHandle));
    assert_eq!(fake.read(h, 0, &mut out), Err(BackendError::InvalidHandle));
    let h_reused = fake
        .allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 32,
            alignment: Alignment::BYTE,
        })
        .unwrap();
    assert_ne!(h_reused.generation, h.generation);
    fake.free(h2).unwrap();
    fake.free(h3).unwrap();
    fake.free(h_reused).unwrap();
    assert_eq!(fake.free(h2), Err(BackendError::InvalidHandle));
    let forged = TensorHandle {
        slot: 999,
        generation: 1,
        len_bytes: 4,
        alignment: Alignment::BYTE,
    };
    assert_eq!(fake.free(forged), Err(BackendError::InvalidHandle));
}

// ---------------------------------------------------------------------------
// Scalar adapter parity with compute::Backend (every operation)
// ---------------------------------------------------------------------------

fn make_arena() -> (HostArena, Vec<f32>) {
    let mut arena = HostArena::new();
    let x: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) / 4.0).collect();
    arena.put_f32(1, &x);
    (arena, x)
}

#[test]
fn scalar_adapter_matches_direct_backend_for_every_op() {
    let scalar = Scalar;
    let mut adapter = ScalarAdapter::default();
    let policy = FallbackPolicy::DISABLED;

    // --- F32 matvec (rows 0..2 of a 3x4 matrix) ---
    let w = vec![
        0.5f32, -1.0, 0.25, 2.0, 1.5, 0.75, -0.5, 0.125, -2.0, 1.0, 0.5, -0.25,
    ];
    let x = vec![0.5f32, -0.25, 1.0, 0.75];
    let mut arena = HostArena::new();
    let wid = arena.put_bytes(1, &f32_bytes(&w));
    let xid = arena.put_f32(2, &x);
    let oid = arena.put_f32(3, &[0.0; 2]);
    let op = GraphOp::MatVec {
        weight: wid,
        weight_ty: DType::F32,
        rows: 3,
        cols: 4,
        row_start: 0,
        row_end: 2,
        x: xid,
        q8: None,
        out: oid,
    };
    let sub = adapter.submit_op(&op, &mut arena, policy).expect("matvec");
    assert_eq!(sub.fence, FenceId(1));
    assert_eq!(sub.report.backend_ops, 1);
    adapter.wait(sub.fence, Timeout::ZERO).unwrap();
    let mut expect = [0f32; 2];
    scalar.matvec(
        &compute::WeightMatrix::new(compute::GgmlType::F32, 3, 4, &f32_bytes(&w)).unwrap(),
        &compute::Activation {
            f32: &x,
            q8: None,
            q8_k: None,
        },
        0..2,
        &mut expect,
    );
    assert_eq!(arena.f32(oid), &expect);

    // --- Q8_0 matvec with quantized activations ---
    let wq_src: Vec<f32> = (0..2 * 64)
        .map(|i| ((i * 29 % 23) as f32 - 11.0) / 6.0)
        .collect();
    let mut wq = vec![0u8; 2 * 64 / QK * Q8_0_BLOCK_BYTES];
    scalar.quantize_row_q8_0(&wq_src, &mut wq);
    let xq_src: Vec<f32> = (0..64)
        .map(|i| ((i * 11 % 17) as f32 - 8.0) / 3.0)
        .collect();
    let mut xq = vec![0u8; 64 / QK * Q8_0_BLOCK_BYTES];
    scalar.quantize_row_q8_0(&xq_src, &mut xq);
    let mut arena = HostArena::new();
    let wid = arena.put_bytes(1, &wq);
    let xid = arena.put_f32(2, &xq_src);
    let qid = arena.put_bytes(3, &xq);
    let oid = arena.put_f32(4, &[0.0; 2]);
    let op = GraphOp::MatVec {
        weight: wid,
        weight_ty: DType::Q8_0,
        rows: 2,
        cols: 64,
        row_start: 0,
        row_end: 2,
        x: xid,
        q8: Some(qid),
        out: oid,
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    let mut expect = [0f32; 2];
    scalar.matvec(
        &compute::WeightMatrix::new(compute::GgmlType::Q8_0, 2, 64, &wq).unwrap(),
        &compute::Activation {
            f32: &xq_src,
            q8: Some(&xq),
            q8_k: None,
        },
        0..2,
        &mut expect,
    );
    assert_eq!(arena.f32(oid), &expect);

    // --- batched matmul (2 tokens, Q8_0 weights) ---
    let tokens = 2usize;
    let mut x_batch = Vec::with_capacity(tokens * 64);
    let mut q_batch = Vec::with_capacity(tokens * (64 / QK * Q8_0_BLOCK_BYTES));
    for t in 0..tokens {
        let row: Vec<f32> = (0..64).map(|i| ((i + t * 5) as f32 - 30.0) / 9.0).collect();
        let mut q = vec![0u8; 64 / QK * Q8_0_BLOCK_BYTES];
        scalar.quantize_row_q8_0(&row, &mut q);
        x_batch.extend_from_slice(&row);
        q_batch.extend_from_slice(&q);
    }
    let mut arena = HostArena::new();
    let wid = arena.put_bytes(1, &wq);
    let xid = arena.put_f32(2, &x_batch);
    let qid = arena.put_bytes(3, &q_batch);
    let oid = arena.put_f32(4, &vec![0.0; tokens * 2]);
    let op = GraphOp::MatMul {
        weight: wid,
        weight_ty: DType::Q8_0,
        rows: 2,
        cols: 64,
        row_start: 0,
        row_end: 2,
        tokens: tokens as u32,
        x: xid,
        q8: Some(qid),
        out: oid,
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    let mut expect = vec![0f32; tokens * 2];
    scalar.matmul(
        &compute::WeightMatrix::new(compute::GgmlType::Q8_0, 2, 64, &wq).unwrap(),
        &x_batch,
        Some(&q_batch),
        None,
        tokens,
        0..2,
        &mut expect,
    );
    assert_eq!(arena.f32(oid), &expect);

    // --- quantize_row_q8_0 ---
    let mut arena = HostArena::new();
    let xid = arena.put_f32(1, &xq_src);
    let oid = arena.put_bytes(2, &[0u8; 64 / QK * Q8_0_BLOCK_BYTES]);
    let op = GraphOp::QuantizeRowQ8_0 { x: xid, out: oid };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    assert_eq!(arena.bytes(oid), &xq);

    // --- rmsnorm ---
    let x = vec![0.5f32, -1.0, 2.0, 0.25, -0.75];
    let gw = vec![1.0f32, 0.5, 2.0, 0.25, 1.5];
    let mut arena = HostArena::new();
    let xid = arena.put_f32(1, &x);
    let wid = arena.put_f32(2, &gw);
    let oid = arena.put_f32(3, &[0.0; 5]);
    let op = GraphOp::RmsNorm {
        x: xid,
        weight: wid,
        out: oid,
        eps_bits: 1e-5f32.to_bits(),
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    let mut expect = [0f32; 5];
    scalar.rmsnorm(&mut expect, &x, &gw, 1e-5);
    assert_eq!(arena.f32(oid), &expect);

    // --- softmax ---
    let x = vec![1.0f32, -2.0, 0.5, 3.0];
    let mut arena = HostArena::new();
    let xid = arena.put_f32(1, &x);
    let oid = arena.put_f32(2, &[0.0; 4]);
    adapter
        .submit_op(&GraphOp::Softmax { x: xid, out: oid }, &mut arena, policy)
        .unwrap();
    let mut expect = x.clone();
    scalar.softmax(&mut expect);
    assert_eq!(arena.f32(oid), &expect);

    // --- dot ---
    let a = vec![0.5f32, 1.5, -2.0];
    let b = vec![-1.0f32, 2.0, 0.25];
    let mut arena = HostArena::new();
    let aid = arena.put_f32(1, &a);
    let bid = arena.put_f32(2, &b);
    let oid = arena.put_f32(3, &[0.0]);
    adapter
        .submit_op(
            &GraphOp::Dot {
                a: aid,
                b: bid,
                out: oid,
            },
            &mut arena,
            policy,
        )
        .unwrap();
    assert_eq!(arena.f32(oid)[0], scalar.dot(&a, &b));

    // --- axpy ---
    let x = vec![1.0f32, -0.5, 2.0];
    let y = vec![0.25f32, 3.0, -1.0];
    let mut arena = HostArena::new();
    let xid = arena.put_f32(1, &x);
    let yid = arena.put_f32(2, &y);
    let oid = arena.put_f32(3, &[0.0; 3]);
    adapter
        .submit_op(
            &GraphOp::Axpy {
                alpha_bits: 1.5f32.to_bits(),
                x: xid,
                y: yid,
                out: oid,
            },
            &mut arena,
            policy,
        )
        .unwrap();
    let mut expect = y.clone();
    scalar.axpy(1.5, &x, &mut expect);
    assert_eq!(arena.f32(oid), &expect);

    // --- silu_mul ---
    let gate = vec![0.5f32, -1.0, 2.0];
    let up = vec![1.0f32, 0.25, -0.75];
    let mut arena = HostArena::new();
    let gid = arena.put_f32(1, &gate);
    let uid = arena.put_f32(2, &up);
    let oid = arena.put_f32(3, &[0.0; 3]);
    adapter
        .submit_op(
            &GraphOp::SiluMul {
                gate: gid,
                up: uid,
                out: oid,
            },
            &mut arena,
            policy,
        )
        .unwrap();
    let mut expect = gate.clone();
    scalar.silu_mul(&mut expect, &up);
    assert_eq!(arena.f32(oid), &expect);

    // --- attention_head ---
    let head_dim = 4usize;
    let kv_len = 3usize;
    let q = vec![0.25f32, -0.5, 1.0, 0.75];
    let k: Vec<f32> = (0..kv_len * head_dim)
        .map(|i| (i as f32 - 4.0) / 5.0)
        .collect();
    let v: Vec<f32> = (0..kv_len * head_dim)
        .map(|i| (i as f32 + 1.0) / 7.0)
        .collect();
    let mut arena = HostArena::new();
    let qid = arena.put_f32(1, &q);
    let kid = arena.put_f32(2, &k);
    let vid = arena.put_f32(3, &v);
    let sid = arena.put_f32(4, &vec![0.0; kv_len]);
    let oid = arena.put_f32(5, &vec![0.0; head_dim]);
    let op = GraphOp::AttentionHead {
        q: qid,
        k: kid,
        v: vid,
        scores: sid,
        out: oid,
        kv_len: kv_len as u32,
        head_dim: head_dim as u32,
        scale_bits: 0.5f32.to_bits(),
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    let mut scores = vec![0f32; kv_len];
    let mut out = vec![0f32; head_dim];
    scalar.attention_head(&q, &k, &v, kv_len, head_dim, 0.5, &mut scores, &mut out);
    assert_eq!(arena.f32(sid), &scores);
    assert_eq!(arena.f32(oid), &out);
}

#[test]
fn scalar_adapter_accepts_graphs_and_reports_fences() {
    let mut adapter = ScalarAdapter::default();
    let (mut arena, x) = make_arena();
    let weight = vec![1.0f32; 8];
    let wid = arena.put_f32(10, &weight);
    // out = rmsnorm(x), then softmax copy, then dot(out, weight)
    let nid = arena.put_f32(11, &[0.0; 8]);
    let sid = arena.put_f32(12, &[0.0; 8]);
    let did = arena.put_f32(13, &[0.0]);
    let ops = [
        GraphOp::RmsNorm {
            x: TensorId(1),
            weight: wid,
            out: nid,
            eps_bits: 1e-5f32.to_bits(),
        },
        GraphOp::Softmax { x: nid, out: sid },
        GraphOp::Dot {
            a: sid,
            b: wid,
            out: did,
        },
    ];
    let graph = OpGraph::new(&ops);
    validate_graph(&graph).unwrap();
    let sub = adapter
        .submit_graph(&graph, &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    assert_eq!(sub.report.backend_ops, 3);
    assert_eq!(sub.report.fallback_ops, 0);
    assert!(!sub.report.numerical_change);
    assert_eq!(sub.report.dispositions.len(), 3);
    assert!(sub
        .report
        .dispositions
        .iter()
        .all(|d| *d == OpDisposition::Backend));
    assert_eq!(adapter.poll(sub.fence).unwrap(), FenceState::Complete);
    adapter.wait(sub.fence, Timeout::ticks(0)).unwrap();
    assert!(arena.f32(did)[0].is_finite());

    // Unknown fences are rejected, and device buffer calls are unsupported.
    assert_eq!(
        adapter.poll(FenceId(0)),
        Err(BackendError::InvalidFence(FenceId(0)))
    );
    assert_eq!(
        adapter.wait(FenceId(99), Timeout::ZERO),
        Err(BackendError::InvalidFence(FenceId(99)))
    );
    assert_eq!(
        adapter.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: 4,
            alignment: Alignment::F32,
        }),
        Err(BackendError::UnsupportedCapability(
            "cpu adapter uses host-owned tensors"
        ))
    );
    // Same arithmetic as direct compute::Backend calls.
    let scalar = Scalar;
    let mut expect = [0f32; 8];
    scalar.rmsnorm(&mut expect, &x, &weight, 1e-5);
    assert_eq!(arena.f32(nid), &expect);
}

// ---------------------------------------------------------------------------
// Fake backend: graph execution, policy, async fences, error propagation
// ---------------------------------------------------------------------------

fn rmsnorm_dot_graph(arena: &mut HostArena) -> (Vec<GraphOp>, TensorId) {
    let x: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) / 8.0).collect();
    let weight = vec![1.0f32; 8];
    let xid = arena.put_f32(1, &x);
    let wid = arena.put_f32(2, &weight);
    let nid = arena.put_f32(3, &[0.0; 8]);
    let did = arena.put_f32(4, &[0.0]);
    let ops = vec![
        GraphOp::RmsNorm {
            x: xid,
            weight: wid,
            out: nid,
            eps_bits: 1e-5f32.to_bits(),
        },
        GraphOp::Dot {
            a: nid,
            b: wid,
            out: did,
        },
    ];
    (ops, did)
}

#[test]
fn fake_backend_whole_graph_and_per_op_are_equivalent() {
    let mut fake = FakeBackend::new(&[]);
    let mut arena = HostArena::new();
    let (ops, did) = rmsnorm_dot_graph(&mut arena);
    let graph = OpGraph::new(&ops);
    let sub = fake
        .submit_graph(&graph, &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    assert_eq!(sub.report.backend_ops, 2);
    assert_eq!(sub.report.fallback_ops, 0);
    fake.wait(sub.fence, Timeout::ticks(0)).unwrap();
    let whole = arena.f32(did)[0];

    // Per-op submission through the default trait method gives the same result.
    let mut fake2 = FakeBackend::new(&[]);
    let mut arena2 = HostArena::new();
    let (ops2, did2) = rmsnorm_dot_graph(&mut arena2);
    for op in &ops2 {
        let s = fake2
            .submit_op(op, &mut arena2, FallbackPolicy::DISABLED)
            .unwrap();
        assert_eq!(s.report.backend_ops, 1);
        fake2.wait(s.fence, Timeout::ticks(0)).unwrap();
    }
    assert_eq!(arena2.f32(did2)[0], whole);
}

#[test]
fn fake_backend_cpu_fallback_policy_is_explicit() {
    // RmsNorm unsupported -> fallback for that op only, Dot still native.
    let mut arena = HostArena::new();
    let (ops, did) = rmsnorm_dot_graph(&mut arena);
    let graph = OpGraph::new(&ops);

    // Disabled: whole submission rejected before any output is changed.
    let mut fake = FakeBackend::new(&[OpKind::RmsNorm]);
    let before = arena.f32(did).to_vec();
    assert_eq!(
        fake.submit_graph(&graph, &mut arena, FallbackPolicy::DISABLED),
        Err(BackendError::UnsupportedOp {
            op: OpKind::RmsNorm,
            op_index: 0
        })
    );
    assert_eq!(arena.f32(did), before.as_slice());

    // Per-op exact fallback: executed via CPU, reported per op.
    let mut arena = HostArena::new();
    let (ops, did) = rmsnorm_dot_graph(&mut arena);
    let graph = OpGraph::new(&ops);
    let mut fake = FakeBackend::new(&[OpKind::RmsNorm]);
    let sub = fake
        .submit_graph(&graph, &mut arena, FallbackPolicy::PER_OP_EXACT)
        .unwrap();
    assert_eq!(sub.report.backend_ops, 1);
    assert_eq!(sub.report.fallback_ops, 1);
    assert!(!sub.report.numerical_change);
    assert_eq!(
        sub.report.dispositions,
        vec![
            OpDisposition::CpuFallback {
                numerical: NumericalClass::BitExact
            },
            OpDisposition::Backend
        ]
    );
    fake.wait(sub.fence, Timeout::ticks(0)).unwrap();
    let exact = arena.f32(did)[0];
    assert!(exact.is_finite());

    // A numerically different fallback is refused without the explicit flag...
    let mut arena = HostArena::new();
    let (ops, did) = rmsnorm_dot_graph(&mut arena);
    let mut fake = FakeBackend::new(&[OpKind::RmsNorm]);
    fake.fallback_numerical = NumericalClass::Different;
    assert_eq!(
        fake.submit_graph(
            &OpGraph::new(&ops),
            &mut arena,
            FallbackPolicy::PER_OP_EXACT
        ),
        Err(BackendError::NumericalChangeNotAllowed {
            op: OpKind::RmsNorm,
            op_index: 0,
            numerical: NumericalClass::Different
        })
    );
    assert_eq!(arena.f32(did), &[0.0]);

    // ...and allowed only with allow_numerical_change, recorded in the report.
    let sub = fake
        .submit_graph(
            &OpGraph::new(&ops),
            &mut arena,
            FallbackPolicy::PER_OP_ALLOW_NUMERIC_CHANGE,
        )
        .unwrap();
    assert!(sub.report.numerical_change);
    assert_eq!(
        sub.report.dispositions[0],
        OpDisposition::CpuFallback {
            numerical: NumericalClass::Different
        }
    );
    fake.wait(sub.fence, Timeout::ticks(0)).unwrap();

    // WithinTolerance fallback needs no numeric-change opt-in but is reported.
    let mut arena = HostArena::new();
    let (ops, _) = rmsnorm_dot_graph(&mut arena);
    let mut fake = FakeBackend::new(&[OpKind::RmsNorm]);
    fake.fallback_numerical = NumericalClass::WithinTolerance;
    let sub = fake
        .submit_graph(
            &OpGraph::new(&ops),
            &mut arena,
            FallbackPolicy {
                mode: FallbackMode::PerOp,
                allow_numerical_change: false,
            },
        )
        .unwrap();
    assert!(!sub.report.numerical_change);
    assert_eq!(sub.report.fallback_ops, 1);
    assert_eq!(
        sub.report.dispositions[0],
        OpDisposition::CpuFallback {
            numerical: NumericalClass::WithinTolerance
        }
    );
}

#[test]
fn fake_backend_wait_has_bounded_timeout_and_keeps_fence_pending() {
    let mut fake = FakeBackend::new(&[]);
    fake.latency = 10;
    let mut arena = HostArena::new();
    let (ops, _) = rmsnorm_dot_graph(&mut arena);
    let sub = fake
        .submit_graph(&OpGraph::new(&ops), &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    assert_eq!(fake.poll(sub.fence).unwrap(), FenceState::Pending);
    assert_eq!(
        fake.wait(sub.fence, Timeout::ticks(3)),
        Err(BackendError::Timeout {
            fence: sub.fence,
            waited_ticks: 3
        })
    );
    assert_eq!(fake.poll(sub.fence).unwrap(), FenceState::Pending);
    // Zero-timeout wait is a single poll.
    assert_eq!(
        fake.wait(sub.fence, Timeout::ZERO),
        Err(BackendError::Timeout {
            fence: sub.fence,
            waited_ticks: 0
        })
    );
    fake.advance(7);
    assert_eq!(fake.wait(sub.fence, Timeout::ZERO), Ok(()));
    assert_eq!(fake.poll(sub.fence).unwrap(), FenceState::Complete);
    // Completed fences stay complete.
    assert_eq!(fake.wait(sub.fence, Timeout::ticks(5)), Ok(()));
    // Bounded wait can also elapse the remaining latency within its budget.
    let sub2 = fake
        .submit_graph(&OpGraph::new(&ops), &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    assert_eq!(fake.wait(sub2.fence, Timeout::ticks(100)), Ok(()));
    assert_eq!(fake.clock, 20);
}

#[test]
fn fake_backend_error_propagation_is_sticky_and_isolated() {
    let mut fake = FakeBackend::new(&[]);
    fake.latency = 2;
    fake.fail_at_op = Some(1);
    let mut arena = HostArena::new();
    let (ops, _) = rmsnorm_dot_graph(&mut arena);
    let sub = fake
        .submit_graph(&OpGraph::new(&ops), &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    // The failure surfaces through poll/wait and repeats identically.
    assert_eq!(fake.poll(sub.fence).unwrap(), FenceState::Pending);
    let err = fake.wait(sub.fence, Timeout::ticks(5));
    let expected = BackendError::OpFailed {
        op: OpKind::Dot,
        op_index: 1,
    };
    assert_eq!(err, Err(expected));
    assert_eq!(fake.poll(sub.fence).unwrap(), FenceState::Failed(expected));
    assert_eq!(fake.wait(sub.fence, Timeout::ZERO), Err(expected));

    // A later submission without the injected failure succeeds.
    fake.fail_at_op = None;
    let sub2 = fake
        .submit_graph(&OpGraph::new(&ops), &mut arena, FallbackPolicy::DISABLED)
        .unwrap();
    fake.wait(sub2.fence, Timeout::ticks(5)).unwrap();
    assert_eq!(fake.poll(sub2.fence).unwrap(), FenceState::Complete);
    // Unknown fences return InvalidFence, not a hang.
    assert_eq!(
        fake.poll(FenceId(99)),
        Err(BackendError::InvalidFence(FenceId(99)))
    );
    assert_eq!(
        fake.wait(FenceId(0), Timeout::ticks(1)),
        Err(BackendError::InvalidFence(FenceId(0)))
    );
}

#[test]
fn graph_validation_rejects_bad_descriptions() {
    let op_zero_rows = GraphOp::MatVec {
        weight: TensorId(1),
        weight_ty: DType::F32,
        rows: 0,
        cols: 4,
        row_start: 0,
        row_end: 0,
        x: TensorId(2),
        q8: None,
        out: TensorId(3),
    };
    assert_eq!(
        op_zero_rows.validate(),
        Err(BackendError::InvalidArgument("matrix dimension is zero"))
    );
    let bad_rows = GraphOp::MatVec {
        weight: TensorId(1),
        weight_ty: DType::F32,
        rows: 4,
        cols: 4,
        row_start: 2,
        row_end: 5,
        x: TensorId(2),
        q8: None,
        out: TensorId(3),
    };
    assert_eq!(
        bad_rows.validate(),
        Err(BackendError::InvalidArgument("invalid matvec row range"))
    );
    let bad_quant_cols = GraphOp::MatVec {
        weight: TensorId(1),
        weight_ty: DType::Q8_0,
        rows: 2,
        cols: 33,
        row_start: 0,
        row_end: 2,
        x: TensorId(2),
        q8: Some(TensorId(4)),
        out: TensorId(3),
    };
    assert_eq!(
        bad_quant_cols.validate(),
        Err(BackendError::InvalidArgument(
            "quantized matrix cols must be a multiple of 32"
        ))
    );
    let missing_q8 = GraphOp::MatVec {
        weight: TensorId(1),
        weight_ty: DType::Q8_0,
        rows: 2,
        cols: 64,
        row_start: 0,
        row_end: 2,
        x: TensorId(2),
        q8: None,
        out: TensorId(3),
    };
    assert_eq!(
        validate_graph(&OpGraph::new(&[missing_q8])),
        Err(BackendError::InvalidArgument(
            "quantized matmul requires q8 activations"
        ))
    );
    let zero_attn = GraphOp::AttentionHead {
        q: TensorId(1),
        k: TensorId(2),
        v: TensorId(3),
        scores: TensorId(4),
        out: TensorId(5),
        kv_len: 0,
        head_dim: 4,
        scale_bits: 0x3f80_0000,
    };
    assert!(validate_graph(&OpGraph::new(&[zero_attn])).is_err());
    // An empty graph is structurally valid (zero-op submission).
    assert_eq!(validate_graph(&OpGraph::new(&[])), Ok(()));
}

// ---------------------------------------------------------------------------
// CPU executor (direct synchronous execution) and logical-op counters
// ---------------------------------------------------------------------------

fn f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Deterministic raw bytes for one weight matrix of `ty`, including repacked
/// `Q4_0x4` (rows must be a multiple of 4 for Q4_0x4).
fn test_matrix_bytes(backend: &dyn Backend, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let rb = ty.row_bytes(cols).unwrap();
    let fval = |i: usize| ((i * 7 % 19) as f32 - 9.0) / 4.0;
    match ty {
        GgmlType::F32 => (0..rows * cols)
            .flat_map(|i| fval(i).to_le_bytes())
            .collect(),
        GgmlType::F16 => (0..rows * cols)
            .flat_map(|i| compute::f16::f32_to_f16(fval(i)).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            let src: Vec<f32> = (0..rows * cols).map(fval).collect();
            let mut out = vec![0u8; rows * rb];
            backend.quantize_row_q8_0(&src, &mut out);
            out
        }
        GgmlType::Q4_0 => {
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                for b in 0..cols / QK {
                    let o = r * rb + b * 18;
                    let scale = compute::f16::f32_to_f16(0.125 * (1 + (r + b) % 5) as f32);
                    out[o..o + 2].copy_from_slice(&scale.to_le_bytes());
                    for j in 0..16 {
                        out[o + 2 + j] = ((r * 31 + b * 17 + j * 13 + 5) % 256) as u8;
                    }
                }
            }
            out
        }
        GgmlType::Q4_1 => {
            let mut out = vec![0u8; rows * rb];
            for (i, block) in out.chunks_exact_mut(compute::Q4_1_BLOCK_BYTES).enumerate() {
                let scale = compute::f16::f32_to_f16(0.125 * (1 + i % 5) as f32);
                let min = compute::f16::f32_to_f16(-1.0 + 0.25 * (i % 7) as f32);
                block[..2].copy_from_slice(&scale.to_le_bytes());
                block[2..4].copy_from_slice(&min.to_le_bytes());
                for (j, q) in block[4..].iter_mut().enumerate() {
                    *q = ((i * 31 + j * 13 + 5) % 256) as u8;
                }
            }
            out
        }
        GgmlType::Q4_0x4 => {
            let mut out = test_matrix_bytes(backend, GgmlType::Q4_0, rows, cols);
            let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
            assert!(compute::repack_q4_0x4(
                &mut out,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
            out
        }
        GgmlType::Q4_0r4 => {
            let mut out = test_matrix_bytes(backend, GgmlType::Q4_0, rows, cols);
            let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
            assert!(compute::repack_q4_0r4(
                &mut out,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
            out
        }
        GgmlType::Q8_0x4 => {
            let mut out = test_matrix_bytes(backend, GgmlType::Q8_0, rows, cols);
            let mut scratch = vec![0u8; compute::q8_0x4_scratch_bytes(cols).unwrap()];
            assert!(compute::repack_q8_0x4(
                &mut out,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
            out
        }
        GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => {
            let plain = if ty == GgmlType::Q4_Kx4 {
                GgmlType::Q4_K
            } else {
                GgmlType::Q6_K
            };
            let mut out = test_matrix_bytes(backend, plain, rows, cols);
            let mut scratch = vec![0u8; compute::kx4_scratch_bytes(ty, cols).unwrap()];
            assert!(compute::repack_kx4(
                ty,
                &mut out,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
            out
        }
        GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0 => {
            panic!("K-quant test matrix bytes are not wired in step Q2a")
        }
    }
}

fn check_executor_matches_backend<B: Backend>(backend: &B) {
    let counters = OpCounters::new();
    let exec = CpuExecutor::new(backend, &counters);
    let mut expected = OpCounts::default();

    let rows = 4usize;
    let cols = 64usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 5 % 23) as f32 - 11.0) / 7.0)
        .collect();
    let mut xq = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
    backend.quantize_row_q8_0(&x, &mut xq);

    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q4_0x4,
        GgmlType::Q4_0r4,
        GgmlType::Q8_0x4,
    ] {
        let data = test_matrix_bytes(backend, ty, rows, cols);
        let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
        let q8 = ty.is_q8_activated().then_some(xq.as_slice());
        let act = Activation {
            f32: &x,
            q8,
            q8_k: None,
        };

        let mut direct = vec![0f32; rows];
        let mut via = vec![0f32; rows];
        backend.matvec(&w, &act, 0..rows, &mut direct);
        exec.matvec(&w, &act, 0..rows, &mut via);
        assert_eq!(f32_bits(&via), f32_bits(&direct), "matvec {ty:?}");
        expected.matvec += 1;

        let tokens = 2usize;
        let xb: Vec<f32> = (0..tokens)
            .flat_map(|t| (0..cols).map(move |i| ((i + t * 3) as f32 - 25.0) / 6.0))
            .collect();
        let mut qb = vec![0u8; tokens * (cols / QK * Q8_0_BLOCK_BYTES)];
        backend.quantize_row_q8_0(&xb, &mut qb);
        let q8b = ty.is_q8_activated().then_some(qb.as_slice());
        let mut direct = vec![0f32; tokens * rows];
        let mut via = vec![0f32; tokens * rows];
        backend.matmul(&w, &xb, q8b, None, tokens, 0..rows, &mut direct);
        exec.matmul(&w, &xb, q8b, None, tokens, 0..rows, &mut via);
        assert_eq!(f32_bits(&via), f32_bits(&direct), "matmul {ty:?}");
        expected.matmul += 1;
    }

    // quantize_row_q8_0
    let qsrc: Vec<f32> = (0..64)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 5.0)
        .collect();
    let mut qd = vec![0u8; 64 / QK * Q8_0_BLOCK_BYTES];
    let mut qe = vec![0u8; 64 / QK * Q8_0_BLOCK_BYTES];
    backend.quantize_row_q8_0(&qsrc, &mut qd);
    exec.quantize_row_q8_0(&qsrc, &mut qe);
    assert_eq!(qe, qd, "quantize_row_q8_0");
    expected.quantize_row_q8_0 += 1;

    // rmsnorm
    let n = 8usize;
    let rx: Vec<f32> = (0..n).map(|i| ((i as f32) - 3.0) / 4.0).collect();
    let rw: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 0.125).collect();
    let mut rd = vec![0f32; n];
    let mut re = vec![0f32; n];
    backend.rmsnorm(&mut rd, &rx, &rw, 1e-5);
    exec.rmsnorm(&mut re, &rx, &rw, 1e-5);
    assert_eq!(f32_bits(&re), f32_bits(&rd), "rmsnorm");
    expected.rmsnorm += 1;

    // softmax
    let mut sd = vec![0.5f32, -2.0, 3.0, 0.0, -0.25, 1.5];
    let mut se = sd.clone();
    backend.softmax(&mut sd);
    exec.softmax(&mut se);
    assert_eq!(f32_bits(&se), f32_bits(&sd), "softmax");
    expected.softmax += 1;

    // dot
    let a: Vec<f32> = (0..8).map(|i| (i as f32 - 2.5) / 3.0).collect();
    let b: Vec<f32> = (0..8).map(|i| (7 - i) as f32 / 4.0).collect();
    assert_eq!(
        exec.dot(&a, &b).to_bits(),
        backend.dot(&a, &b).to_bits(),
        "dot"
    );
    expected.dot += 1;

    // axpy
    let ax: Vec<f32> = (0..8).map(|i| (i as f32 - 4.0) / 5.0).collect();
    let mut yd: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect();
    let mut ye = yd.clone();
    backend.axpy(0.75, &ax, &mut yd);
    exec.axpy(0.75, &ax, &mut ye);
    assert_eq!(f32_bits(&ye), f32_bits(&yd), "axpy");
    expected.axpy += 1;

    // silu_mul
    let up: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) / 9.0).collect();
    let mut gd: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) / 2.0).collect();
    let mut ge = gd.clone();
    backend.silu_mul(&mut gd, &up);
    exec.silu_mul(&mut ge, &up);
    assert_eq!(f32_bits(&ge), f32_bits(&gd), "silu_mul");
    expected.silu_mul += 1;

    // attention_head
    let head_dim = 4usize;
    let kv_len = 3usize;
    let q: Vec<f32> = vec![0.25, -0.5, 1.0, 0.75];
    let k: Vec<f32> = (0..kv_len * head_dim)
        .map(|i| (i as f32 - 4.0) / 5.0)
        .collect();
    let v: Vec<f32> = (0..kv_len * head_dim)
        .map(|i| (i as f32 + 1.0) / 7.0)
        .collect();
    let mut scd = vec![0f32; kv_len];
    let mut sce = vec![0f32; kv_len];
    let mut od = vec![0f32; head_dim];
    let mut oe = vec![0f32; head_dim];
    backend.attention_head(&q, &k, &v, kv_len, head_dim, 0.5, &mut scd, &mut od);
    exec.attention_head(&q, &k, &v, kv_len, head_dim, 0.5, &mut sce, &mut oe);
    assert_eq!(f32_bits(&sce), f32_bits(&scd), "attention scores");
    assert_eq!(f32_bits(&oe), f32_bits(&od), "attention out");
    expected.attention_head += 1;

    // delta_net_step
    let s = 4usize;
    let state: Vec<f32> = (0..s * s)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) / 8.0)
        .collect();
    let dq: Vec<f32> = (0..s).map(|i| (i as f32 + 1.0) / 6.0).collect();
    let dk: Vec<f32> = (0..s).map(|i| (4 - i) as f32 / 7.0).collect();
    let dv: Vec<f32> = (0..s).map(|i| (i as f32 - 2.0) / 3.0).collect();
    let mut sd_state = state.clone();
    let mut sd_delta = vec![0f32; s];
    let mut sd_out = vec![0f32; s];
    let mut se_state = state.clone();
    let mut se_delta = vec![0f32; s];
    let mut se_out = vec![0f32; s];
    backend.delta_net_step(
        &mut sd_state,
        &dq,
        &dk,
        &dv,
        0.5,
        -0.25,
        &mut sd_delta,
        &mut sd_out,
    );
    exec.delta_net_step(
        &mut se_state,
        &dq,
        &dk,
        &dv,
        0.5,
        -0.25,
        &mut se_delta,
        &mut se_out,
    );
    assert_eq!(f32_bits(&se_state), f32_bits(&sd_state), "delta state");
    assert_eq!(f32_bits(&se_delta), f32_bits(&sd_delta), "delta scratch");
    assert_eq!(f32_bits(&se_out), f32_bits(&sd_out), "delta out");
    expected.delta_net_step += 1;

    assert_eq!(expected.total(), 24);
    assert_eq!(expected.get(OpKind::MatMul), 8);
    assert_eq!(counters.snapshot(), expected);

    // One logical pooled op: record at dispatch, call kernel uncounted.
    let data = test_matrix_bytes(backend, GgmlType::F32, rows, cols);
    let w = WeightMatrix::new(GgmlType::F32, rows, cols, &data).unwrap();
    let mut out = vec![0f32; rows];
    exec.record(OpKind::MatMul);
    let kernel = exec.kernel();
    for _ in 0..3 {
        kernel.matmul(&w, &x, None, None, 1, 0..rows, &mut out);
    }
    expected.matmul += 1;
    assert_eq!(counters.snapshot(), expected);

    // Reset zeroes every counter.
    counters.reset();
    assert_eq!(counters.snapshot(), OpCounts::default());
    assert_eq!(counters.snapshot().get(OpKind::DeltaNetStep), 0);
    assert_eq!(counters.snapshot().total(), 0);
}

#[test]
fn cpu_executor_matches_scalar_bit_for_bit_for_every_op() {
    check_executor_matches_backend(&Scalar);
}

#[test]
fn cpu_executor_matches_aarch64_bit_for_bit_for_every_op() {
    let features = CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    };
    check_executor_matches_backend(&Aarch64::new(features));
}

#[test]
fn cpu_adapter_counters_q4_0x4_and_delta_net_graph_ops() {
    let scalar = Scalar;
    let mut adapter = ScalarAdapter::default();
    let policy = FallbackPolicy::DISABLED;

    // Q4_0x4 graph matvec keeps the repacked layout and matches direct.
    let rows = 4usize;
    let cols = 64usize;
    let data = test_matrix_bytes(&scalar, GgmlType::Q4_0x4, rows, cols);
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 3 % 17) as f32 - 8.0) / 5.0)
        .collect();
    let mut xq = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
    scalar.quantize_row_q8_0(&x, &mut xq);
    let mut arena = HostArena::new();
    let wid = arena.put_bytes(1, &data);
    let xid = arena.put_f32(2, &x);
    let qid = arena.put_bytes(3, &xq);
    let oid = arena.put_f32(4, &vec![0.0; rows]);
    let op = GraphOp::MatVec {
        weight: wid,
        weight_ty: DType::Q4_0x4,
        rows: rows as u32,
        cols: cols as u32,
        row_start: 0,
        row_end: rows as u32,
        x: xid,
        q8: Some(qid),
        out: oid,
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    assert_eq!(adapter.counters().snapshot().matvec, 1);
    let w = WeightMatrix::new(GgmlType::Q4_0x4, rows, cols, &data).unwrap();
    let mut expect = vec![0f32; rows];
    scalar.matvec(
        &w,
        &Activation {
            f32: &x,
            q8: Some(&xq),
            q8_k: None,
        },
        0..rows,
        &mut expect,
    );
    assert_eq!(f32_bits(arena.f32(oid)), f32_bits(&expect));
    adapter.reset_counters();
    assert_eq!(adapter.counters().snapshot(), OpCounts::default());

    // DeltaNetStep graph op matches direct and is counted.
    let s = 4usize;
    let state: Vec<f32> = (0..s * s)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 7.0)
        .collect();
    let dq: Vec<f32> = (0..s).map(|i| (i as f32 + 1.0) / 6.0).collect();
    let dk: Vec<f32> = (0..s).map(|i| (4 - i) as f32 / 7.0).collect();
    let dv: Vec<f32> = (0..s).map(|i| (i as f32 - 2.0) / 3.0).collect();
    let mut arena = HostArena::new();
    let sid = arena.put_f32(1, &state);
    let dqid = arena.put_f32(2, &dq);
    let dkid = arena.put_f32(3, &dk);
    let dvid = arena.put_f32(4, &dv);
    let deltaid = arena.put_f32(5, &vec![0.0; s]);
    let outid = arena.put_f32(6, &vec![0.0; s]);
    let op = GraphOp::DeltaNetStep {
        state: sid,
        q: dqid,
        k: dkid,
        v: dvid,
        delta: deltaid,
        out: outid,
        size: s as u32,
        beta_bits: 0.5f32.to_bits(),
        gate_bits: (-0.25f32).to_bits(),
    };
    adapter.submit_op(&op, &mut arena, policy).unwrap();
    assert_eq!(adapter.counters().snapshot().delta_net_step, 1);
    let mut direct_state = state.clone();
    let mut direct_delta = vec![0f32; s];
    let mut direct_out = vec![0f32; s];
    scalar.delta_net_step(
        &mut direct_state,
        &dq,
        &dk,
        &dv,
        0.5,
        -0.25,
        &mut direct_delta,
        &mut direct_out,
    );
    assert_eq!(f32_bits(arena.f32(sid)), f32_bits(&direct_state));
    assert_eq!(f32_bits(arena.f32(deltaid)), f32_bits(&direct_delta));
    assert_eq!(f32_bits(arena.f32(outid)), f32_bits(&direct_out));
    adapter.reset_counters();
    assert_eq!(adapter.counters().snapshot(), OpCounts::default());

    // Zero size is rejected before execution.
    let bad = GraphOp::DeltaNetStep {
        state: TensorId(1),
        q: TensorId(2),
        k: TensorId(3),
        v: TensorId(4),
        delta: TensorId(5),
        out: TensorId(6),
        size: 0,
        beta_bits: 0,
        gate_bits: 0,
    };
    assert_eq!(
        bad.validate(),
        Err(BackendError::InvalidArgument(
            "delta_net_step needs size > 0"
        ))
    );
}

#[test]
fn op_counters_fallback_snapshot_tracks_reason_and_resets() {
    let counters = OpCounters::new();
    assert_eq!(counters.fallback_snapshot().total(), 0);
    assert_eq!(counters.last_fallback_reason(), None);
    counters.record_fallback(OpKind::MatMul, crate::fallback::FallbackReason::Timeout);
    counters.record_fallback(
        OpKind::MatMul,
        crate::fallback::FallbackReason::SubmissionRejected,
    );
    counters.record_fallback(OpKind::Rope, crate::fallback::FallbackReason::Timeout);
    assert_eq!(
        counters.last_fallback_reason(),
        Some(crate::fallback::FallbackReason::Timeout)
    );
    let snap = counters.fallback_snapshot();
    assert_eq!(
        snap.get(OpKind::MatMul, crate::fallback::FallbackReason::Timeout),
        1
    );
    assert_eq!(snap.op_total(OpKind::MatMul), 2);
    assert_eq!(
        snap.reason_total(crate::fallback::FallbackReason::Timeout),
        2
    );
    assert_eq!(snap.total(), 3);
    counters.reset_fallback();
    assert_eq!(counters.fallback_snapshot().total(), 0);
    assert_eq!(counters.last_fallback_reason(), None);
    counters.record_fallback(OpKind::Axpy, crate::fallback::FallbackReason::UnsupportedOp);
    assert_eq!(
        counters.last_fallback_reason(),
        Some(crate::fallback::FallbackReason::UnsupportedOp)
    );
    counters.reset();
    assert_eq!(
        counters.fallback_snapshot(),
        crate::fallback::FallbackCounts::default()
    );
    assert_eq!(counters.last_fallback_reason(), None);
}

#[test]
fn cpu_executor_counts_new_direct_ops_and_kv_attention() {
    let scalar = Scalar;
    let counters = OpCounters::new();
    let exec = CpuExecutor::new(&scalar, &counters);

    exec.embedding();
    exec.rope();
    exec.kv_store();

    // F16 KV attention counted method matches the direct backend.
    let q = [1.0f32, 0.0, 0.0, 0.0];
    let k_f16 = [0x3c00u16, 0x4000, 0, 0, 0x3c00, 0, 0, 0];
    let v_f16 = [0x3c00u16, 0, 0, 0, 0x4000, 0, 0, 0];
    let mut s_exec = [0f32; 2];
    let mut o_exec = [0f32; 4];
    let mut s_dir = [0f32; 2];
    let mut o_dir = [0f32; 4];
    exec.attention_head_f16(&q, &k_f16, &v_f16, 2, 4, 0.5, &mut s_exec, &mut o_exec);
    scalar.attention_head_f16(&q, &k_f16, &v_f16, 2, 4, 0.5, &mut s_dir, &mut o_dir);
    assert_eq!(f32_bits(&s_exec), f32_bits(&s_dir));
    assert_eq!(f32_bits(&o_exec), f32_bits(&o_dir));

    // Q8_0 KV attention counted method matches the direct backend (head_dim 32).
    let q32 = [0f32; 32];
    let k_q8 = [0u8; 34];
    let v_q8 = [0u8; 34];
    let mut sq_exec = [0f32; 1];
    let mut oq_exec = [0f32; 32];
    let mut sq_dir = [0f32; 1];
    let mut oq_dir = [0f32; 32];
    exec.attention_head_q8(&q32, &k_q8, &v_q8, 1, 32, 0.5, &mut sq_exec, &mut oq_exec);
    scalar.attention_head_q8(&q32, &k_q8, &v_q8, 1, 32, 0.5, &mut sq_dir, &mut oq_dir);
    assert_eq!(f32_bits(&sq_exec), f32_bits(&sq_dir));
    assert_eq!(f32_bits(&oq_exec), f32_bits(&oq_dir));

    let snap = counters.snapshot();
    assert_eq!(snap.embedding, 1);
    assert_eq!(snap.rope, 1);
    assert_eq!(snap.kv_store, 1);
    assert_eq!(snap.attention_head, 2);
    assert_eq!(snap.total(), 5);
}

// ---------------------------------------------------------------------------
// Phase 21 X2: prepared-weight contract and MatMulPrepared
// ---------------------------------------------------------------------------

fn sample_handle(slot: u32, len_bytes: u64) -> TensorHandle {
    TensorHandle {
        slot,
        generation: 1,
        len_bytes,
        alignment: Alignment::BYTE,
    }
}

#[test]
fn default_prepare_weight_allocates_and_writes_exact_source_bytes() {
    let mut fake = FakeBackend::new(&[]);
    let source: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    let req = WeightRequest {
        weight_ty: DType::F32,
        activation: MatMulActivation::F32,
        rows: 2,
        cols: 8,
        source_len_bytes: source.len() as u64,
    };
    assert_eq!(fake.prepared_weight_bytes(&req), Ok(64));
    let handle = fake.prepare_weight(&req, &source).unwrap();
    assert_eq!(handle.len_bytes, 64);
    assert_eq!(handle.alignment, Alignment::BYTE);
    assert_eq!(fake.used_bytes, 64);
    let mut readback = vec![0u8; source.len()];
    fake.read(handle, 0, &mut readback).unwrap();
    assert_eq!(readback, source);
    fake.free(handle).unwrap();
    assert_eq!(fake.used_bytes, 0);

    // The default contract rejects malformed requests and missing
    // capabilities with typed errors before allocating.
    let bad_shape = WeightRequest { rows: 0, ..req };
    assert_eq!(
        fake.prepared_weight_bytes(&bad_shape),
        Err(BackendError::InvalidArgument("matrix dimension is zero"))
    );
    assert!(matches!(
        fake.prepare_weight(&bad_shape, &source),
        Err(BackendError::InvalidArgument(_))
    ));
    let short = &source[..63];
    assert!(matches!(
        fake.prepare_weight(&req, short),
        Err(BackendError::InvalidArgument(_))
    ));
    assert_eq!(fake.used_bytes, 0);
}

#[test]
fn weight_request_and_graph_validation_reject_illegal_contracts() {
    // Q8_0 weight with f32 activation requires the capability bit.
    assert!(!FakeBackend::new(&[]).capabilities().q8_0_f32_activation);
    assert!(!ScalarAdapter::default().capabilities().q8_0_f32_activation);
    let q8_f32 = WeightRequest {
        weight_ty: DType::Q8_0,
        activation: MatMulActivation::F32,
        rows: 2,
        cols: 64,
        source_len_bytes: 128,
    };
    let mut fake = FakeBackend::new(&[]);
    assert_eq!(
        fake.prepared_weight_bytes(&q8_f32),
        Err(BackendError::UnsupportedDType(DType::Q8_0))
    );
    assert_eq!(
        fake.prepare_weight(&q8_f32, &[0u8; 128]),
        Err(BackendError::UnsupportedDType(DType::Q8_0))
    );
    fake.caps.q8_0_f32_activation = true;
    assert_eq!(fake.prepared_weight_bytes(&q8_f32), Ok(128));
    let h = fake.prepare_weight(&q8_f32, &[0u8; 128]).unwrap();
    assert_eq!(h.len_bytes, 128);
    fake.free(h).unwrap();

    // F32 activation is structurally forbidden for Q4_0/Q4_0x4, and
    // quantized activation requires quantized weights.
    let q4_f32 = WeightRequest {
        weight_ty: DType::Q4_0,
        ..q8_f32
    };
    assert!(matches!(
        fake.prepared_weight_bytes(&q4_f32),
        Err(BackendError::InvalidArgument(_))
    ));
    let f32_q8act = WeightRequest {
        weight_ty: DType::F32,
        activation: MatMulActivation::Q8_0Quantized,
        rows: 2,
        cols: 64,
        source_len_bytes: 64,
    };
    assert!(matches!(
        fake.prepared_weight_bytes(&f32_q8act),
        Err(BackendError::InvalidArgument(_))
    ));
    // Quantized cols must be a multiple of 32.
    let bad_cols = WeightRequest { cols: 33, ..q8_f32 };
    assert!(matches!(
        fake.prepared_weight_bytes(&bad_cols),
        Err(BackendError::InvalidArgument(_))
    ));

    // GraphOp::MatMulPrepared structural validation and kind.
    let mk = |weight_ty: DType,
              activation: MatMulActivation,
              rows: u32,
              cols: u32,
              row_start: u32,
              row_end: u32,
              tokens: u32,
              q8: Option<TensorHandle>| GraphOp::MatMulPrepared {
        weight: sample_handle(0, 64),
        weight_ty,
        activation,
        rows,
        cols,
        row_start,
        row_end,
        tokens,
        x: sample_handle(1, 32),
        q8,
        out: sample_handle(2, 8),
    };
    let base = mk(DType::F32, MatMulActivation::F32, 2, 8, 0, 2, 1, None);
    assert_eq!(base.kind(), OpKind::MatMul);
    assert_eq!(base.validate(), Ok(()));
    assert_eq!(validate_graph(&OpGraph::new(&[base])), Ok(()));

    let bad_cases = [
        mk(DType::F32, MatMulActivation::F32, 0, 8, 0, 0, 1, None),
        mk(DType::F32, MatMulActivation::F32, 2, 8, 2, 2, 1, None),
        mk(DType::F32, MatMulActivation::F32, 2, 8, 0, 3, 1, None),
        mk(DType::F32, MatMulActivation::F32, 2, 8, 0, 2, 0, None),
        mk(DType::Q4_0, MatMulActivation::F32, 2, 64, 0, 2, 1, None),
        mk(DType::Q8_0, MatMulActivation::F32, 2, 33, 0, 2, 1, None),
        mk(
            DType::F32,
            MatMulActivation::F32,
            2,
            8,
            0,
            2,
            1,
            Some(sample_handle(3, 32)),
        ),
        mk(
            DType::Q8_0,
            MatMulActivation::Q8_0Quantized,
            2,
            64,
            0,
            2,
            1,
            None,
        ),
        mk(
            DType::F32,
            MatMulActivation::Q8_0Quantized,
            2,
            8,
            0,
            2,
            1,
            None,
        ),
    ];
    for op in bad_cases {
        assert!(
            matches!(op.validate(), Err(BackendError::InvalidArgument(_))),
            "expected InvalidArgument for {op:?}"
        );
        assert!(matches!(
            validate_graph(&OpGraph::new(&[op])),
            Err(BackendError::InvalidArgument(_))
        ));
    }

    // Q8_0Quantized with q8 handle is structurally valid (backend capability
    // checking is separate).
    let quantized = mk(
        DType::Q8_0,
        MatMulActivation::Q8_0Quantized,
        2,
        64,
        0,
        2,
        1,
        Some(sample_handle(3, 34)),
    );
    assert_eq!(quantized.validate(), Ok(()));
    assert_eq!(validate_graph(&OpGraph::new(&[quantized])), Ok(()));
}

#[test]
fn scalar_adapter_rejects_matmul_prepared_with_typed_error() {
    let op = GraphOp::MatMulPrepared {
        weight: sample_handle(0, 64),
        weight_ty: DType::F32,
        activation: MatMulActivation::F32,
        rows: 2,
        cols: 8,
        row_start: 0,
        row_end: 2,
        tokens: 1,
        x: sample_handle(1, 32),
        q8: None,
        out: sample_handle(2, 8),
    };
    let expected = Err(BackendError::UnsupportedCapability(
        "cpu adapter does not support prepared device-operand matmul",
    ));
    let mut adapter = ScalarAdapter::default();
    let mut arena = HostArena::new();
    assert_eq!(
        adapter.submit_op(&op, &mut arena, FallbackPolicy::DISABLED),
        expected
    );
    assert_eq!(
        adapter.submit_graph(&OpGraph::new(&[op]), &mut arena, FallbackPolicy::DISABLED),
        expected
    );
    assert!(matches!(
        crate::scalar_adapter::execute_scalar_op(&Scalar, &op, &mut arena),
        Err(BackendError::UnsupportedCapability(_))
    ));
    // No fence or op counter was consumed by the rejected submission.
    assert_eq!(adapter.counters().snapshot(), OpCounts::default());
}

#[test]
fn prepared_region_request_validates_and_default_rejects() {
    let mut fake = FakeBackend::new(&[]);
    let region = PreparedRegionRequest {
        weight_ty: DType::F32,
        activation: MatMulActivation::F32,
        rows: 4,
        cols: 8,
        row_start: 2,
        row_end: 4,
        source_len_bytes: 64,
    };
    assert_eq!(region.validate_for(&fake.capabilities()), Ok(()));
    assert_eq!(
        fake.prepared_region_bytes(&region),
        Err(BackendError::UnsupportedCapability(
            "region-prepared weights not supported"
        ))
    );
    assert_eq!(
        fake.prepare_weight_region(&region, &[0u8; 64]),
        Err(BackendError::UnsupportedCapability(
            "region-prepared weights not supported"
        ))
    );
    assert_eq!(fake.used_bytes, 0);

    for bad in [
        PreparedRegionRequest {
            row_start: 4,
            row_end: 4,
            ..region
        },
        PreparedRegionRequest {
            row_start: 3,
            row_end: 5,
            ..region
        },
        PreparedRegionRequest {
            rows: 0,
            row_start: 0,
            row_end: 0,
            ..region
        },
        PreparedRegionRequest { cols: 0, ..region },
        PreparedRegionRequest {
            source_len_bytes: 4097,
            ..region
        },
    ] {
        assert!(matches!(
            bad.validate_for(&fake.capabilities()),
            Err(BackendError::InvalidArgument(_)) | Err(BackendError::ExceedsLimit { .. })
        ));
    }

    let q8_region = PreparedRegionRequest {
        weight_ty: DType::Q8_0,
        activation: MatMulActivation::F32,
        rows: 4,
        cols: 64,
        row_start: 1,
        row_end: 3,
        source_len_bytes: 136,
    };
    assert_eq!(
        q8_region.validate_for(&fake.capabilities()),
        Err(BackendError::UnsupportedDType(DType::Q8_0))
    );
    fake.caps.q8_0_f32_activation = true;
    assert_eq!(q8_region.validate_for(&fake.capabilities()), Ok(()));
    assert_eq!(
        fake.prepared_region_bytes(&q8_region),
        Err(BackendError::UnsupportedCapability(
            "region-prepared weights not supported"
        ))
    );
}
