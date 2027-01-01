//! LFM3 text models: gated short convolutions, sliding-window attention and
//! full attention, each layer followed by a SwiGLU block, with an RMS norm
//! before and after both halves.
//!
//! State is the attention KV cache (every position of every attention layer; a
//! sliding layer reads only its window) and, per convolution layer, the last
//! `conv_width - 1` gated inputs. A step writes the new convolution state to a
//! spare bank that becomes current only when the whole step is done, so a
//! cancelled step can be repeated from the same position.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use backend_api::{CpuExecutor, OpKind};
use compute::{Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K};
use model_format::lfm3::{Lfm3Config, Lfm3Op};
use model_format::{Gguf, GgufError};
use platform_api::WorkerPool;

use crate::qwen35::{rmsnorm_rows, silu_mul_rows};
use crate::{
    alloc_atomics, alloc_f32, alloc_u8, attention_forward, kv_bytes, kv_invalid_head_dim,
    layer_matrix, layer_norm, load_matrix, load_norm, math, matmul_pooled, needs_q8, needs_q8_k,
    oom, quantize_activation_rows, store_kv_rows, AttnGeometry, F16Layout, F32Layout,
    InferenceError, KvLayout, KvStorage, KvType, MemoryUsage, Q8Layout, SessionBufferClass,
    SessionOptions, SessionPlan, ATTN_MAX_BATCH, ATTN_MAX_SLOTS,
};

#[derive(Debug)]
struct ConvWeights<'a> {
    in_proj: WeightMatrix<'a>,
    out_proj: WeightMatrix<'a>,
    /// `[conv_width][dim]`, oldest position first.
    kernel: Vec<f32>,
}

#[derive(Debug)]
struct AttnWeights<'a> {
    q: WeightMatrix<'a>,
    k: WeightMatrix<'a>,
    v: WeightMatrix<'a>,
    out: WeightMatrix<'a>,
    /// One value per head.
    gate: WeightMatrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    sliding: bool,
}

#[derive(Debug)]
enum Op<'a> {
    Conv(ConvWeights<'a>),
    Attention(AttnWeights<'a>),
}

#[derive(Debug)]
struct Layer<'a> {
    op_norm: Vec<f32>,
    op_post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_post_norm: Vec<f32>,
    ffn_gate: WeightMatrix<'a>,
    ffn_up: WeightMatrix<'a>,
    ffn_down: WeightMatrix<'a>,
    op: Op<'a>,
}

impl<'a> Layer<'a> {
    fn matrices(&self) -> impl Iterator<Item = &WeightMatrix<'a>> {
        let op: [Option<&WeightMatrix<'a>>; 5] = match &self.op {
            Op::Conv(c) => [Some(&c.in_proj), Some(&c.out_proj), None, None, None],
            Op::Attention(a) => [
                Some(&a.q),
                Some(&a.k),
                Some(&a.v),
                Some(&a.gate),
                Some(&a.out),
            ],
        };
        op.into_iter()
            .flatten()
            .chain([&self.ffn_gate, &self.ffn_up, &self.ffn_down])
    }

    fn matrices_mut(&mut self) -> impl Iterator<Item = &mut WeightMatrix<'a>> {
        let op: [Option<&mut WeightMatrix<'a>>; 5] = match &mut self.op {
            Op::Conv(c) => [
                Some(&mut c.in_proj),
                Some(&mut c.out_proj),
                None,
                None,
                None,
            ],
            Op::Attention(a) => [
                Some(&mut a.q),
                Some(&mut a.k),
                Some(&mut a.v),
                Some(&mut a.gate),
                Some(&mut a.out),
            ],
        };
        op.into_iter()
            .flatten()
            .chain([&mut self.ffn_gate, &mut self.ffn_up, &mut self.ffn_down])
    }
}

#[derive(Debug)]
pub(crate) struct Lfm3Weights<'a> {
    pub(crate) cfg: Lfm3Config,
    token_embd: WeightMatrix<'a>,
    /// `None`: the logits use `token_embd`.
    output: Option<WeightMatrix<'a>>,
    output_norm: Vec<f32>,
    /// Divisors of the full-attention rotation frequencies.
    pub(crate) rope_freqs: Vec<f32>,
    layers: Vec<Layer<'a>>,
}

impl<'a> Lfm3Weights<'a> {
    /// The attention layers: rotation 0 is the full one, 1 the sliding one.
    pub(crate) fn manager_slots(&self) -> Vec<context_memory::manager::SlotSpec> {
        let window = u32::try_from(self.cfg.window).unwrap_or(u32::MAX);
        let slot = |sliding: bool| context_memory::manager::SlotSpec {
            window: sliding.then_some(window),
            rope: usize::from(sliding),
        };
        self.layers
            .iter()
            .filter_map(|l| match &l.op {
                Op::Attention(a) => Some(slot(a.sliding)),
                Op::Conv(_) => None,
            })
            .collect()
    }

    /// Also returns the bytes of weight data the model refers to.
    pub(crate) fn load(g: &Gguf<'a>) -> Result<(Self, u64), InferenceError> {
        let cfg = Lfm3Config::from_gguf(g)?;
        let (d, h, head) = (cfg.dim, cfg.hidden_dim, cfg.head_dim);
        let span = cfg.n_heads * head;
        let kv_dim = cfg.n_kv_heads * head;
        if head > MAX_HEAD_DIM {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "lfm3.attention.key_length",
            )));
        }
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        for (l, kind) in cfg.layer_ops().iter().enumerate() {
            let matrix = |suffix, rows, cols| layer_matrix(g, l, suffix, rows, cols);
            let norm = |suffix, len| layer_norm(g, l, suffix, len);
            let op = if *kind == Lfm3Op::Conv {
                Op::Conv(ConvWeights {
                    in_proj: matrix("shortconv.in_proj.weight", 3 * d, d)?,
                    out_proj: matrix("shortconv.out_proj.weight", d, d)?,
                    kernel: load_kernel(
                        &matrix("shortconv.conv.weight", d, cfg.conv_width)?,
                        d,
                        cfg.conv_width,
                    )?,
                })
            } else {
                Op::Attention(AttnWeights {
                    q: matrix("attn_q.weight", span, d)?,
                    k: matrix("attn_k.weight", kv_dim, d)?,
                    v: matrix("attn_v.weight", kv_dim, d)?,
                    out: matrix("attn_output.weight", d, span)?,
                    gate: matrix("attn_gate.weight", cfg.n_heads, d)?,
                    q_norm: norm("attn_q_norm.weight", head)?,
                    k_norm: norm("attn_k_norm.weight", head)?,
                    sliding: *kind == Lfm3Op::Sliding,
                })
            };
            layers.push(Layer {
                op_norm: norm("attn_norm.weight", d)?,
                op_post_norm: norm("post_attention_norm.weight", d)?,
                ffn_norm: norm("ffn_norm.weight", d)?,
                ffn_post_norm: norm("post_ffw_norm.weight", d)?,
                ffn_gate: matrix("ffn_gate.weight", h, d)?,
                ffn_up: matrix("ffn_up.weight", h, d)?,
                ffn_down: matrix("ffn_down.weight", d, h)?,
                op,
            });
        }
        let rope_freqs = if cfg.layer_ops().contains(&Lfm3Op::Full) {
            let f = load_norm(g, "rope_freqs.weight", head / 2)?;
            if !f.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(InferenceError::Model(GgufError::InvalidConfig(
                    "rope_freqs.weight",
                )));
            }
            f
        } else {
            Vec::new()
        };
        let weights = Self {
            token_embd: load_matrix(g, "token_embd.weight", cfg.vocab_size, d)?,
            output: if cfg.tied_embeddings {
                None
            } else {
                Some(load_matrix(g, "output.weight", cfg.vocab_size, d)?)
            },
            output_norm: load_norm(g, "output_norm.weight", d)?,
            rope_freqs,
            layers,
            cfg,
        };
        // The head may differ from the layers, but each input is quantized to
        // whole blocks of what its matrix needs.
        for m in weights.matrices() {
            let block = if needs_q8_k(m.ty()) {
                QK_K
            } else if needs_q8(m.ty()) {
                QK
            } else {
                1
            };
            if !m.cols().is_multiple_of(block) {
                return Err(InferenceError::Model(GgufError::BadTensorShape));
            }
        }
        let mut bytes = 0u64;
        for t in g.tensors() {
            bytes = bytes.saturating_add(t.data.len() as u64);
        }
        Ok((weights, bytes))
    }

    fn head(&self) -> &WeightMatrix<'a> {
        self.output.as_ref().unwrap_or(&self.token_embd)
    }

    /// Every matrix, the lookup table included.
    pub(crate) fn all_matrices(&self) -> impl Iterator<Item = &WeightMatrix<'a>> {
        core::iter::once(&self.token_embd)
            .chain(&self.output)
            .chain(self.layers.iter().flat_map(Layer::matrices))
    }

    /// Every matrix that a matmul uses, the output head last.
    pub(crate) fn matrices(&self) -> impl Iterator<Item = &WeightMatrix<'a>> {
        self.layers
            .iter()
            .flat_map(Layer::matrices)
            .chain(core::iter::once(self.head()))
    }

    /// [`Self::all_matrices`], to be moved or repacked.
    pub(crate) fn matrices_mut(&mut self) -> impl Iterator<Item = &mut WeightMatrix<'a>> {
        core::iter::once(&mut self.token_embd)
            .chain(&mut self.output)
            .chain(self.layers.iter_mut().flat_map(Layer::matrices_mut))
    }

    pub(crate) fn output_head(&self) -> &WeightMatrix<'a> {
        self.head()
    }

    fn has_k_quant(&self) -> bool {
        self.matrices().any(|m| needs_q8_k(m.ty()))
    }

    /// Matrices whose input is the same rows, which one quantization serves.
    pub(crate) fn for_each_shared_input(&self, set: &mut dyn FnMut(&[&WeightMatrix<'a>])) {
        for l in &self.layers {
            if let Op::Attention(a) = &l.op {
                set(&[&a.q, &a.k, &a.v, &a.gate]);
            }
            set(&[&l.ffn_gate, &l.ffn_up]);
        }
    }

    /// Heap bytes of the small tensors that were copied to f32.
    pub(crate) fn heap_bytes(&self) -> u64 {
        let mut n = self.output_norm.len() + self.rope_freqs.len();
        for l in &self.layers {
            n += l.op_norm.len() + l.op_post_norm.len() + l.ffn_norm.len() + l.ffn_post_norm.len();
            n += match &l.op {
                Op::Conv(c) => c.kernel.len(),
                Op::Attention(a) => a.q_norm.len() + a.k_norm.len(),
            };
        }
        (n * 4 + self.layers.capacity() * size_of::<Layer<'_>>()) as u64
    }

    /// Bytes of convolution state one checkpoint holds.
    pub(crate) fn conv_state_bytes(&self) -> u64 {
        (bank_len(&self.cfg) * 4) as u64
    }
}

/// The stored kernel is `[dim][width]`; by position it can be applied a whole
/// row at a time.
fn load_kernel(m: &WeightMatrix<'_>, dim: usize, width: usize) -> Result<Vec<f32>, InferenceError> {
    if !matches!(m.ty(), GgmlType::F32 | GgmlType::F16) {
        return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
            ggml_type: m.ty().id(),
        }));
    }
    let mut kernel = alloc_f32(dim * width)?;
    let mut row = [0.0f32; model_format::lfm3::LFM3_MAX_CONV];
    for c in 0..dim {
        m.dequantize_row(c, &mut row[..width]);
        for (j, &v) in row[..width].iter().enumerate() {
            kernel[j * dim + c] = v;
        }
    }
    Ok(kernel)
}

/// Convolution state of all layers, in floats.
fn bank_len(cfg: &Lfm3Config) -> usize {
    cfg.conv_layers() * (cfg.conv_width - 1) * cfg.dim
}

/// Buffer lengths, for the plan and the allocation alike.
struct Layout {
    kv: usize,
    bank: usize,
    /// Rows of the model width.
    x: usize,
    /// The widest projection output.
    wide: usize,
    hidden: usize,
    kv_rows: usize,
    window: usize,
    gate: usize,
    scores: usize,
    q8: usize,
    q8_k: usize,
    staging: usize,
    plan: SessionPlan,
}

impl Layout {
    fn new(
        cfg: &Lfm3Config,
        opts: &SessionOptions,
        batch: usize,
        has_k: bool,
    ) -> Result<Self, InferenceError> {
        let ctx = opts.context_len;
        if ctx > cfg.max_seq_len {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "context_len",
            )));
        }
        if opts.kv_type == KvType::Q8_0 && !cfg.head_dim.is_multiple_of(QK) {
            return Err(kv_invalid_head_dim());
        }
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(oom);
        let kv_dim = mul(cfg.n_kv_heads, cfg.head_dim)?;
        let span = mul(cfg.n_heads, cfg.head_dim)?;
        let model = cfg.dim.max(span);
        let wide = cfg.hidden_dim.max(mul(cfg.dim, 3)?);
        let input = model.max(cfg.hidden_dim);
        let q8_k_rows = if has_k { batch } else { 0 };
        let mut l = Self {
            kv: mul(mul(cfg.attention_layers(), 2 * kv_dim)?, ctx)?,
            bank: bank_len(cfg),
            x: mul(batch, model)?,
            wide: mul(batch, wide)?,
            hidden: mul(batch, cfg.hidden_dim)?,
            kv_rows: mul(batch, kv_dim)?,
            window: mul(cfg.conv_width - 1 + batch, cfg.dim)?,
            gate: mul(batch, cfg.n_heads)?,
            scores: mul(
                ctx.checked_add(cfg.head_dim).ok_or_else(oom)?,
                ATTN_MAX_SLOTS * ATTN_MAX_BATCH,
            )?,
            q8: mul(batch, input.div_ceil(QK) * Q8_0_BLOCK_BYTES)?,
            q8_k: mul(q8_k_rows, input.div_ceil(QK_K) * Q8_K_BLOCK_BYTES)?,
            staging: cfg.vocab_size.max(mul(batch, wide.max(model))?),
            plan: SessionPlan::new(),
        };
        let floats = |n: usize| (n as u64).checked_mul(4).ok_or_else(oom);
        l.plan.push(
            "kv_cache",
            SessionBufferClass::KvCache,
            kv_bytes(opts.kv_type, l.kv)?,
        )?;
        for name in ["conv_state", "conv_state.next"] {
            l.plan
                .push(name, SessionBufferClass::ConvHistory, floats(l.bank)?)?;
        }
        for (name, len) in [
            ("scratch.x", l.x),
            ("scratch.a", l.x),
            ("scratch.b", l.x),
            ("scratch.wide", l.wide),
            ("scratch.up", l.hidden),
            ("scratch.k", l.kv_rows),
            ("scratch.v", l.kv_rows),
            ("scratch.window", l.window),
            ("scratch.gate", l.gate),
            ("scratch.logits", cfg.vocab_size),
            ("scratch.scores", l.scores),
            ("scratch.staging", l.staging),
        ] {
            l.plan
                .push(name, SessionBufferClass::Scratch, floats(len)?)?;
        }
        l.plan
            .push("scratch.q8", SessionBufferClass::Scratch, l.q8 as u64)?;
        if has_k {
            l.plan
                .push("scratch.q8_k", SessionBufferClass::Scratch, l.q8_k as u64)?;
        }
        if l.plan.total_bytes() > opts.max_bytes {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: l.plan.total_bytes(),
            });
        }
        Ok(l)
    }
}

pub(crate) fn plan(
    w: &Lfm3Weights<'_>,
    opts: &SessionOptions,
    batch: usize,
) -> Result<SessionPlan, InferenceError> {
    Ok(Layout::new(&w.cfg, opts, batch, w.has_k_quant())?.plan)
}

#[derive(Debug)]
pub(crate) struct Lfm3State {
    kv: KvStorage,
    /// Convolution state now and after the step under way.
    banks: [Vec<f32>; 2],
    current: usize,
    x: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    wide: Vec<f32>,
    up: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    window: Vec<f32>,
    gate: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    staging: Vec<AtomicU32>,
    q8: Vec<u8>,
    q8_k: Vec<u8>,
    memory: MemoryUsage,
    /// Per-dimension factor from one rotation frequency to the next.
    theta_step: [f32; 2],
    dim: usize,
    /// Steps end before the logits.
    pub(crate) hidden_only: bool,
}

impl Lfm3State {
    pub(crate) fn new(
        w: &Lfm3Weights<'_>,
        opts: &SessionOptions,
        batch: usize,
    ) -> Result<Self, InferenceError> {
        let l = Layout::new(&w.cfg, opts, batch, w.has_k_quant())?;
        let step = |theta: f32| {
            let e = (-2.0 / w.cfg.head_dim as f64) * math::ln_f64(f64::from(theta));
            compute::math::expf(e as f32)
        };
        Ok(Self {
            kv: KvStorage::alloc(opts.kv_type, l.kv)?,
            banks: [alloc_f32(l.bank)?, alloc_f32(l.bank)?],
            current: 0,
            dim: w.cfg.dim,
            hidden_only: false,
            x: alloc_f32(l.x)?,
            a: alloc_f32(l.x)?,
            b: alloc_f32(l.x)?,
            wide: alloc_f32(l.wide)?,
            up: alloc_f32(l.hidden)?,
            k: alloc_f32(l.kv_rows)?,
            v: alloc_f32(l.kv_rows)?,
            window: alloc_f32(l.window)?,
            gate: alloc_f32(l.gate)?,
            logits: alloc_f32(w.cfg.vocab_size)?,
            scores: alloc_f32(l.scores)?,
            staging: alloc_atomics(l.staging)?,
            q8: alloc_u8(l.q8)?,
            q8_k: alloc_u8(l.q8_k)?,
            memory: usage(&l.plan),
            theta_step: [step(w.cfg.rope_theta), step(w.cfg.rope_theta_sliding)],
        })
    }

    pub(crate) fn kv_mut(&mut self) -> &mut KvStorage {
        &mut self.kv
    }

    pub(crate) fn set_context(&mut self, scores: Vec<f32>, plan: &SessionPlan) {
        self.scores = scores;
        self.memory = usage(plan);
    }

    pub(crate) fn memory(&self) -> MemoryUsage {
        self.memory
    }

    pub(crate) fn kv(&self) -> &KvStorage {
        &self.kv
    }

    /// `(kv cache, convolution state)` bytes.
    pub(crate) fn state_bytes(&self) -> (u64, u64) {
        (self.kv.bytes(), (self.banks[0].len() * 2 * 4) as u64)
    }

    pub(crate) fn reset(&mut self) {
        self.banks[self.current].fill(0.0);
    }

    pub(crate) fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// As for Qwen3.5: no recurrent state, the current convolution bank and
    /// the logits.
    pub(crate) fn saved_state(&mut self) -> [&mut [f32]; 3] {
        [&mut [], &mut self.banks[self.current], &mut self.logits]
    }

    /// What the logits of the last step come from.
    pub(crate) fn hidden(&self) -> &[f32] {
        // The first row, see the end of `forward`.
        &self.a[..self.dim]
    }

    pub(crate) fn snapshot(&self, out: &mut [f32]) -> bool {
        let bank = &self.banks[self.current];
        let fits = out.len() == bank.len();
        if fits {
            out.copy_from_slice(bank);
        }
        fits
    }

    pub(crate) fn restore(&mut self, from: &[f32]) -> bool {
        let bank = &mut self.banks[self.current];
        let fits = from.len() == bank.len();
        if fits {
            bank.copy_from_slice(from);
        }
        fits
    }

    /// Runs `tokens` at positions `pos..`; `want_logits` for the last of them.
    /// `media` is the first position of its rows, and the rows, used instead
    /// of the tokens there.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &mut self,
        w: &Lfm3Weights<'_>,
        tokens: &[u32],
        pos: usize,
        ctx: usize,
        want_logits: bool,
        media: Option<(usize, &[f32])>,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let cfg = &w.cfg;
        let (c, d) = (tokens.len(), cfg.dim);
        for (i, (row, &t)) in self.x.chunks_exact_mut(d).zip(tokens).enumerate() {
            let given = media.and_then(|(at, rows)| {
                let from = (pos + i).checked_sub(at)?.checked_mul(d)?;
                rows.get(from..from.checked_add(d)?)
            });
            match given {
                Some(given) => row.copy_from_slice(given),
                None => w.token_embd.dequantize_row(t as usize, row),
            }
            exec.record(OpKind::Embedding);
        }
        let (mut conv_slot, mut kv_slot) = (0, 0);
        for (i, layer) in w.layers.iter().enumerate() {
            if !hook(i) {
                return Err(InferenceError::Cancelled);
            }
            norm_rows(
                pool,
                exec,
                &mut self.a,
                &self.x,
                &layer.op_norm,
                c,
                cfg.rms_eps,
            );
            // `a` in, `b` out.
            match &layer.op {
                Op::Conv(op) => {
                    self.convolve(op, cfg, conv_slot, c, exec, pool)?;
                    conv_slot += 1;
                }
                Op::Attention(op) => {
                    self.attend(w, op, kv_slot, c, pos, ctx, exec, pool)?;
                    kv_slot += 1;
                }
            }
            norm_rows(
                pool,
                exec,
                &mut self.a,
                &self.b,
                &layer.op_post_norm,
                c,
                cfg.rms_eps,
            );
            add(pool, &mut self.x[..c * d], &self.a, d);

            norm_rows(
                pool,
                exec,
                &mut self.a,
                &self.x,
                &layer.ffn_norm,
                c,
                cfg.rms_eps,
            );
            let h = cfg.hidden_dim;
            let input = &self.a[..c * d];
            let q = quantize(
                exec,
                input,
                c,
                &[&layer.ffn_gate, &layer.ffn_up],
                &mut self.q8,
                &mut self.q8_k,
            )?;
            for (m, out) in [
                (&layer.ffn_gate, &mut self.wide),
                (&layer.ffn_up, &mut self.up),
            ] {
                matmul_pooled(
                    exec,
                    pool,
                    m,
                    input,
                    q.q8,
                    q.q8_k,
                    c,
                    h,
                    &mut out[..c * h],
                    &self.staging,
                );
            }
            silu_mul_rows(pool, exec, &mut self.wide[..c * h], &self.up[..c * h], h);
            project(
                exec,
                pool,
                &layer.ffn_down,
                &self.wide[..c * h],
                c,
                &mut self.b[..c * d],
                &mut self.q8,
                &mut self.q8_k,
                &self.staging,
            )?;
            norm_rows(
                pool,
                exec,
                &mut self.a,
                &self.b,
                &layer.ffn_post_norm,
                c,
                cfg.rms_eps,
            );
            add(pool, &mut self.x[..c * d], &self.a, d);
        }
        if want_logits {
            let last = &self.x[(c - 1) * d..c * d];
            exec.rmsnorm(&mut self.a[..d], last, &w.output_norm, cfg.rms_eps);
            if !self.hidden_only {
                project(
                    exec,
                    pool,
                    w.head(),
                    &self.a[..d],
                    1,
                    &mut self.logits,
                    &mut self.q8,
                    &mut self.q8_k,
                    &self.staging,
                )?;
            }
        }
        self.current ^= 1;
        Ok(())
    }

    /// `[b | c | x] = in_proj(a)`, then `out_proj(c * conv(b * x))`.
    fn convolve(
        &mut self,
        op: &ConvWeights<'_>,
        cfg: &Lfm3Config,
        slot: usize,
        c: usize,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
    ) -> Result<(), InferenceError> {
        let d = cfg.dim;
        let keep = (cfg.conv_width - 1) * d;
        project(
            exec,
            pool,
            &op.in_proj,
            &self.a[..c * d],
            c,
            &mut self.wide[..c * 3 * d],
            &mut self.q8,
            &mut self.q8_k,
            &self.staging,
        )?;
        let (now, next) = {
            let [first, second] = &mut self.banks;
            if self.current == 0 {
                (&*first, second)
            } else {
                (&*second, first)
            }
        };
        let window = &mut self.window[..keep + c * d];
        window[..keep].copy_from_slice(&now[slot * keep..(slot + 1) * keep]);
        for (row, gated) in window[keep..]
            .chunks_exact_mut(d)
            .zip(self.wide.chunks_exact(3 * d))
        {
            let (b, x) = (&gated[..d], &gated[2 * d..]);
            for ((o, b), x) in row.iter_mut().zip(b).zip(x) {
                *o = b * x;
            }
        }
        next[slot * keep..(slot + 1) * keep].copy_from_slice(&window[c * d..]);
        let wide: &[f32] = &self.wide;
        let window: &[f32] = window;
        // Rows are independent: a row a task.
        pool.run_chunked(&mut self.a[..c * d], d, &|t, out| {
            out.fill(0.0);
            for (row, kernel) in window[t * d..]
                .chunks_exact(d)
                .zip(op.kernel.chunks_exact(d))
            {
                for ((o, s), k) in out.iter_mut().zip(row).zip(kernel) {
                    *o += s * k;
                }
            }
            let gate = &wide[(3 * t + 1) * d..(3 * t + 2) * d];
            for (o, g) in out.iter_mut().zip(gate) {
                *o *= g;
            }
        });
        project(
            exec,
            pool,
            &op.out_proj,
            &self.a[..c * d],
            c,
            &mut self.b[..c * d],
            &mut self.q8,
            &mut self.q8_k,
            &self.staging,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &mut self,
        w: &Lfm3Weights<'_>,
        op: &AttnWeights<'_>,
        slot: usize,
        c: usize,
        pos: usize,
        ctx: usize,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
    ) -> Result<(), InferenceError> {
        let cfg = &w.cfg;
        let head = cfg.head_dim;
        let span = cfg.n_heads * head;
        let kv_dim = cfg.n_kv_heads * head;
        let input = &self.a[..c * cfg.dim];
        let quantized = quantize(
            exec,
            input,
            c,
            &[&op.q, &op.k, &op.v, &op.gate],
            &mut self.q8,
            &mut self.q8_k,
        )?;
        // Queries before their norm go to `wide`; they end up in `b`.
        for (m, rows, out) in [
            (&op.q, span, &mut self.wide),
            (&op.k, kv_dim, &mut self.up),
            (&op.v, kv_dim, &mut self.v),
            (&op.gate, cfg.n_heads, &mut self.gate),
        ] {
            matmul_pooled(
                exec,
                pool,
                m,
                input,
                quantized.q8,
                quantized.q8_k,
                c,
                rows,
                &mut out[..c * rows],
                &self.staging,
            );
        }
        let mut rope = [0.0f32; MAX_HEAD_DIM];
        let rope = &mut rope[..head];
        for t in 0..c {
            let exact =
                matches!(&self.kv, KvStorage::Managed(m) if m.rope_table(slot, pos + t, rope));
            if exact {
            } else if op.sliding {
                rope_table(pos + t, self.theta_step[1], &[], rope);
            } else {
                rope_table(pos + t, self.theta_step[0], &w.rope_freqs, rope);
            }
            for (from, to, norm, dim) in [
                (&self.wide, &mut self.b, &op.q_norm, span),
                (&self.up, &mut self.k, &op.k_norm, kv_dim),
            ] {
                let rows = t * dim..(t + 1) * dim;
                for (o, i) in to[rows.clone()]
                    .chunks_exact_mut(head)
                    .zip(from[rows].chunks_exact(head))
                {
                    exec.rmsnorm(o, i, norm, cfg.rms_eps);
                    rotate(o, rope);
                    exec.record(OpKind::Rope);
                }
            }
        }
        let stride = 2 * ctx * kv_dim;
        let g = AttnGeometry {
            n_heads: cfg.n_heads,
            group: cfg.n_heads / cfg.n_kv_heads,
            head_dim: head,
            d: span,
            k_base: slot * stride,
            v_base: slot * stride + ctx * kv_dim,
            head_stride: ctx * head,
            base_pos: pos,
            scale: 1.0 / compute::math::sqrtf(head as f32),
        };
        let window = if op.sliding { cfg.window } else { usize::MAX };
        let mut run = Attention {
            exec,
            pool,
            g: &g,
            c,
            ctx,
            kv_dim,
            slot,
            window,
            q: &mut self.b,
            k: &self.k,
            v: &self.v,
            scores: &mut self.scores,
            staging: &self.staging,
        };
        match &mut self.kv {
            KvStorage::Managed(m) => {
                for _ in 0..c * cfg.n_heads {
                    exec.record(OpKind::AttentionHead);
                }
                let done =
                    crate::managed::store(m, slot, pos, c, &self.k, &self.v).and_then(|()| {
                        crate::managed::attend(m, slot, pos, c, g.scale, run.q, exec.kernel(), pool)
                    });
                done.map_err(|_| InferenceError::ContextMemory)?;
            }
            KvStorage::F32(kv) => run.run::<F32Layout>(kv),
            KvStorage::F16(kv) => run.run::<F16Layout>(kv),
            KvStorage::Q8_0(kv) => run.run::<Q8Layout>(kv),
        }
        let gates: &[f32] = &self.gate;
        pool.run_chunked(&mut self.b[..c * span], span, &|t, row| {
            let gates = &gates[t * cfg.n_heads..(t + 1) * cfg.n_heads];
            for (head, &g) in row.chunks_exact_mut(head).zip(gates) {
                let open = 1.0 / (1.0 + compute::math::expf(-g));
                for v in head {
                    *v *= open;
                }
            }
        });
        let (from, to) = (&mut self.wide, &mut self.b);
        from[..c * span].copy_from_slice(&to[..c * span]);
        project(
            exec,
            pool,
            &op.out,
            &from[..c * span],
            c,
            &mut to[..c * cfg.dim],
            &mut self.q8,
            &mut self.q8_k,
            &self.staging,
        )
    }
}

/// Largest head that `attend` has room to rotate; a wider one is not loaded.
const MAX_HEAD_DIM: usize = 512;

struct Attention<'r, 'e> {
    exec: &'r CpuExecutor<'e, dyn Backend + 'e>,
    pool: &'r dyn WorkerPool,
    g: &'r AttnGeometry,
    c: usize,
    ctx: usize,
    kv_dim: usize,
    slot: usize,
    window: usize,
    q: &'r mut [f32],
    k: &'r [f32],
    v: &'r [f32],
    scores: &'r mut [f32],
    staging: &'r [AtomicU32],
}

impl Attention<'_, '_> {
    fn run<L: KvLayout>(&mut self, kv: &mut [L::Elem]) {
        let g = self.g;
        store_kv_rows::<L>(
            kv,
            self.k,
            self.v,
            g.base_pos,
            self.c,
            self.ctx,
            self.kv_dim,
            self.kv_dim / g.head_dim,
            g.head_dim,
            self.slot,
        );
        for _ in 0..self.c {
            self.exec.record(OpKind::KvStore);
        }
        if g.base_pos + self.c <= self.window {
            // Nothing has left the window yet.
            attention_forward::<L>(
                self.exec,
                self.pool,
                g,
                self.c,
                self.q,
                kv,
                self.scores,
                self.staging,
                &mut [],
            );
        } else {
            self.run_window::<L>(kv);
        }
    }

    /// Each token reads the last `window` positions, so tokens of a chunk do
    /// not share a start and run one by one, spread over the pool.
    fn run_window<L: KvLayout>(&mut self, kv: &[L::Elem]) {
        let g = self.g;
        let pairs = self.c * g.n_heads;
        let slot_len = self.window + g.head_dim;
        let slots = self
            .pool
            .workers()
            .clamp(1, ATTN_MAX_SLOTS)
            .min(pairs)
            .min(self.scores.len() / slot_len)
            .max(1);
        for _ in 0..pairs {
            self.exec.record(OpKind::AttentionHead);
        }
        let kernel = self.exec.kernel();
        let (q, staging, window) = (&*self.q, self.staging, self.window);
        let next = AtomicUsize::new(0);
        let work = |scratch: &mut [f32]| {
            let (scores, out) = scratch.split_at_mut(window);
            loop {
                let p = next.fetch_add(1, Ordering::Relaxed);
                if p >= pairs {
                    break;
                }
                let (t, head) = (p / g.n_heads, p % g.n_heads);
                let end = g.base_pos + t + 1;
                let start = end.saturating_sub(window);
                let len = end - start;
                let at = (head / g.group) * g.head_stride + start * g.head_dim;
                let q_at = t * g.d + head * g.head_dim;
                L::attention_head(
                    kernel,
                    &q[q_at..q_at + g.head_dim],
                    &kv[L::slot_range(g.k_base + at, len * g.head_dim)],
                    &kv[L::slot_range(g.v_base + at, len * g.head_dim)],
                    len,
                    g.head_dim,
                    g.scale,
                    &mut scores[..len],
                    &mut out[..g.head_dim],
                );
                for (slot, v) in staging[q_at..].iter().zip(&out[..g.head_dim]) {
                    slot.store(v.to_bits(), Ordering::Relaxed);
                }
            }
        };
        if slots == 1 {
            work(&mut self.scores[..slot_len]);
        } else {
            self.pool.run_chunked(
                &mut self.scores[..slots * slot_len],
                slot_len,
                &|_, scratch| work(scratch),
            );
        }
        for (o, s) in self.q[..self.c * g.d].iter_mut().zip(self.staging) {
            *o = f32::from_bits(s.load(Ordering::Relaxed));
        }
    }
}

fn usage(plan: &SessionPlan) -> MemoryUsage {
    MemoryUsage {
        kv_cache_bytes: plan.state_bytes(),
        scratch_bytes: plan.scratch_bytes(),
    }
}

fn norm_rows(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    rows: usize,
    eps: f32,
) {
    let len = rows * weight.len();
    rmsnorm_rows(pool, exec, &mut out[..len], &x[..len], weight, eps);
}

/// `to += from` over rows of `cols`, a row a task.
fn add(pool: &dyn WorkerPool, to: &mut [f32], from: &[f32], cols: usize) {
    if pool.workers() > 1 && to.len() > cols {
        pool.run_chunked(to, cols, &|t, to| {
            for (a, b) in to.iter_mut().zip(&from[t * cols..]) {
                *a += b;
            }
        });
    } else {
        for (a, b) in to.iter_mut().zip(from) {
            *a += b;
        }
    }
}

/// Quantizes `rows` rows once for all of `matrices`.
fn quantize<'q>(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    rows: usize,
    matrices: &[&WeightMatrix<'_>],
    q8: &'q mut [u8],
    q8_k: &'q mut [u8],
) -> Result<crate::QuantizedRows<'q>, InferenceError> {
    quantize_activation_rows(
        exec,
        x,
        x.len() / rows,
        rows,
        matrices.iter().any(|m| needs_q8(m.ty())),
        matrices.iter().any(|m| needs_q8_k(m.ty())),
        q8,
        q8_k,
    )
}

#[allow(clippy::too_many_arguments)]
fn project(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    m: &WeightMatrix<'_>,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
    q8: &mut [u8],
    q8_k: &mut [u8],
    staging: &[AtomicU32],
) -> Result<(), InferenceError> {
    let q = quantize(exec, x, rows, &[m], q8, q8_k)?;
    matmul_pooled(exec, pool, m, x, q.q8, q.q8_k, rows, m.rows(), out, staging);
    Ok(())
}

/// Cosines, then sines, of one position. `divisors` is empty or one per pair.
fn rope_table(pos: usize, step: f32, divisors: &[f32], rope: &mut [f32]) {
    let (cos, sin) = rope.split_at_mut(rope.len() / 2);
    let mut theta = pos as f32;
    for (i, (c, s)) in cos.iter_mut().zip(sin).enumerate() {
        (*s, *c) = math::sin_cos_f32(theta / divisors.get(i).copied().unwrap_or(1.0));
        theta *= step;
    }
}

/// Rotates the pairs `(i, i + half)`.
fn rotate(v: &mut [f32], rope: &[f32]) {
    let half = v.len() / 2;
    let (cos, sin) = rope.split_at(half);
    let (re, im) = v.split_at_mut(half);
    for (((a, b), c), s) in re.iter_mut().zip(im).zip(cos).zip(sin) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
}
