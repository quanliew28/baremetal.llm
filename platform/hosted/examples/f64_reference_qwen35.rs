//! Phase 21 Q2d: f64 reference forward for Qwen3.5 (Gated DeltaNet recurrent
//! layers + gated full-attention layers).
//!
//! The reference is independent of the inference engine's executors: it reads
//! the GGUF tensors through `model-format`, decodes weights to exact f64
//! values (F32/F16/Q4_0/Q4_K/Q5_K/Q6_K), does no activation quantization and
//! performs every arithmetic operation in f64 (including exp, softplus,
//! sigmoid, RMSNorm, softmax, DeltaNet recurrence and RoPE). Matrix-vector
//! products are parallel over rows with `platform_hosted::ThreadPool`
//! (std::thread-backed).
//!
//! It also has an `--engine scalar|aarch64` evidence mode that runs the same
//! prompt/forced token sequence through `inference_core::Session` (F32 KV,
//! one inline worker) and reports logits at the same token ids, so the f64
//! reference and both engine backends can be compared with one tool.
//!
//! Usage:
//!   f64_reference_qwen35 --model M \
//!       --prompt-tokens 12162,5028,264,854 \
//!       --forced-tokens 11,1017,... --steps 32 \
//!       --logit-ids 11,303,... --workers 4 --out out.json \
//!       [--trace-out layers.bin]
//!   f64_reference_qwen35 --model M --prompt-tokens ... --steps 1 \
//!       --logit-ids 11 --engine scalar --out engine.json

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::f16::f16_to_f32;
use compute::{
    get_scale_min_k4, GgmlType, WeightMatrix, K_SCALE_SIZE, Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K,
};
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits, Qwen35Config};
use platform_api::{InlinePool, WorkerPool};
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// --------------------------------------------------------------------- args

#[derive(Debug)]
struct Args {
    model: PathBuf,
    prompt_tokens: Vec<u32>,
    forced_tokens: Vec<u32>,
    steps: usize,
    logit_ids: Vec<u32>,
    workers: usize,
    out: PathBuf,
    trace_out: Option<PathBuf>,
    engine: Option<String>,
}

fn parse_csv_u32(s: &str) -> Vec<u32> {
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<u32>()
                .unwrap_or_else(|_| panic!("invalid token/id {x:?}"))
        })
        .collect()
}

fn parse_args() -> Args {
    let mut args = std::env::args().skip(1);
    let mut model: Option<PathBuf> = None;
    let mut prompt_tokens = Vec::new();
    let mut forced_tokens = Vec::new();
    let mut steps = 1usize;
    let mut logit_ids = Vec::new();
    let mut workers = 1usize;
    let mut out: Option<PathBuf> = None;
    let mut trace_out = None;
    let mut engine = None;
    while let Some(a) = args.next() {
        let mut next = || {
            args.next()
                .unwrap_or_else(|| panic!("missing value for {a}"))
        };
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(next())),
            "--prompt-tokens" | "--prompt-ids" => prompt_tokens = parse_csv_u32(&next()),
            "--forced-tokens" | "--forced-ids" => forced_tokens = parse_csv_u32(&next()),
            "--steps" => steps = next().parse().expect("steps"),
            "--logit-ids" | "--ids" => logit_ids = parse_csv_u32(&next()),
            "--workers" => workers = next().parse().expect("workers"),
            "--out" => out = Some(PathBuf::from(next())),
            "--trace-out" => trace_out = Some(PathBuf::from(next())),
            "--engine" => engine = Some(next()),
            other => panic!("unknown argument {other}"),
        }
    }
    let model = model.expect("--model is required");
    let out = out.expect("--out is required");
    assert!(!prompt_tokens.is_empty(), "--prompt-tokens is required");
    assert!(steps >= 1, "--steps must be >= 1");
    assert!(
        forced_tokens.len() + 1 >= steps,
        "--forced-tokens must hold at least steps - 1 tokens"
    );
    assert!(!logit_ids.is_empty(), "--logit-ids is required");
    Args {
        model,
        prompt_tokens,
        forced_tokens,
        steps,
        logit_ids,
        workers: workers.max(1),
        out,
        trace_out,
        engine,
    }
}

// ---------------------------------------------------------- f64 arithmetic

fn f64_of_f32_le(bytes: &[u8]) -> f64 {
    f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn f64_of_f16_le(bytes: &[u8]) -> f64 {
    f64::from(f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])))
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn rmsnorm_f64(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), weight.len());
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let scale = 1.0 / (ss / n as f64 + eps).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| v * scale * w).collect()
}

fn l2_norm_f64(v: &mut [f64], eps: f64) {
    let ss: f64 = v.iter().map(|&x| x * x).sum();
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn apply_rope_f64(v: &mut [f64], pos: usize, rope_dims: usize, theta_scale: f64) {
    let half = rope_dims / 2;
    let mut theta = pos as f64;
    for i in 0..half {
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * cos_t - x1 * sin_t;
        v[i + half] = x0 * sin_t + x1 * cos_t;
        theta *= theta_scale;
    }
}

fn conv_silu_f64(
    data: &mut [f64],
    state: &mut [f64],
    weights: &[f64],
    channels: usize,
    kernel: usize,
) {
    let prev = kernel - 1;
    assert_eq!(weights.len(), channels * kernel);
    assert!(state.len() >= channels * prev);
    for c in 0..channels {
        let w = &weights[c * kernel..(c + 1) * kernel];
        let hist = &mut state[c * prev..(c + 1) * prev];
        let xin = data[c];
        let mut sum = 0f64;
        for j in 0..prev {
            sum += hist[j] * w[j];
        }
        sum += xin * w[prev];
        if prev > 0 {
            for j in 0..prev - 1 {
                hist[j] = hist[j + 1];
            }
            hist[prev - 1] = xin;
        }
        data[c] = silu_f64(sum);
    }
}

#[allow(clippy::too_many_arguments)]
fn delta_net_step_f64(
    state: &mut [f64],
    q: &[f64],
    k: &[f64],
    v: &[f64],
    beta: f64,
    gate: f64,
    delta: &mut [f64],
    out: &mut [f64],
) {
    let s = v.len();
    assert_eq!(state.len(), s * s);
    assert!(q.len() >= s && k.len() >= s && delta.len() >= s && out.len() >= s);
    let decay = gate.exp();
    for e in state.iter_mut() {
        *e *= decay;
    }
    for j in 0..s {
        let row = &state[j * s..(j + 1) * s];
        let mut sum = 0f64;
        for i in 0..s {
            sum += row[i] * k[i];
        }
        delta[j] = (v[j] - sum) * beta;
    }
    for j in 0..s {
        let d = delta[j];
        let row = &mut state[j * s..(j + 1) * s];
        for i in 0..s {
            row[i] += k[i] * d;
        }
    }
    let scale = 1.0 / (s as f64).sqrt();
    for j in 0..s {
        let row = &state[j * s..(j + 1) * s];
        let mut sum = 0f64;
        for i in 0..s {
            sum += row[i] * q[i];
        }
        out[j] = sum * scale;
    }
}

// ------------------------------------------------------ exact f64 dequant

fn dot_row_f64(ty: GgmlType, row: &[u8], cols: usize, x: &[f64]) -> f64 {
    assert_eq!(x.len(), cols);
    match ty {
        GgmlType::F32 => {
            let mut s = 0f64;
            for (c, &xv) in x.iter().enumerate() {
                s += f64_of_f32_le(&row[c * 4..c * 4 + 4]) * xv;
            }
            s
        }
        GgmlType::F16 => {
            let mut s = 0f64;
            for (c, &xv) in x.iter().enumerate() {
                s += f64_of_f16_le(&row[c * 2..c * 2 + 2]) * xv;
            }
            s
        }
        GgmlType::Q8_0 => {
            let mut s = 0f64;
            for (b, blk) in row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let base = b * QK;
                for j in 0..QK {
                    let v = d * f64::from(blk[2 + j] as i8);
                    s += v * x[base + j];
                }
            }
            s
        }
        GgmlType::Q4_1 => {
            let values = dequant_row_f64(ty, row, cols);
            values.iter().zip(x).map(|(w, x)| w * x).sum()
        }
        GgmlType::Q4_0 => {
            let mut s = 0f64;
            for (b, blk) in row.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let base = b * QK;
                for j in 0..QK / 2 {
                    let q = blk[2 + j];
                    let lo = d * f64::from((q & 0x0F) as i8 - 8);
                    let hi = d * f64::from((q >> 4) as i8 - 8);
                    s += lo * x[base + j];
                    s += hi * x[base + j + QK / 2];
                }
            }
            s
        }
        GgmlType::Q4_K => {
            let mut s = 0f64;
            for (b, blk) in row.chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let dmin = f64_of_f16_le(&blk[2..4]);
                let scales = &blk[4..4 + K_SCALE_SIZE];
                let qs = &blk[4 + K_SCALE_SIZE..];
                let xb = &x[b * QK_K..(b + 1) * QK_K];
                let mut is = 0usize;
                for chunk in 0..QK_K / 64 {
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * f64::from(sc);
                    let m1 = dmin * f64::from(m);
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * f64::from(sc);
                    let m2 = dmin * f64::from(m);
                    let xc = &xb[chunk * 64..chunk * 64 + 64];
                    for l in 0..32 {
                        let v1 = d1 * f64::from(q[l] & 0x0F) - m1;
                        let v2 = d2 * f64::from(q[l] >> 4) - m2;
                        s += v1 * xc[l];
                        s += v2 * xc[32 + l];
                    }
                    is += 2;
                }
            }
            s
        }
        GgmlType::Q5_K => {
            let mut s = 0f64;
            for (b, blk) in row.chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let dmin = f64_of_f16_le(&blk[2..4]);
                let scales = &blk[4..4 + K_SCALE_SIZE];
                let qh = &blk[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
                let qs = &blk[4 + K_SCALE_SIZE + QK_K / 8..];
                let xb = &x[b * QK_K..(b + 1) * QK_K];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in 0..QK_K / 64 {
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * f64::from(sc);
                    let m1 = dmin * f64::from(m);
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * f64::from(sc);
                    let m2 = dmin * f64::from(m);
                    let xc = &xb[chunk * 64..chunk * 64 + 64];
                    for l in 0..32 {
                        let lo = (q[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi = (q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                        let v1 = d1 * f64::from(lo) - m1;
                        let v2 = d2 * f64::from(hi) - m2;
                        s += v1 * xc[l];
                        s += v2 * xc[32 + l];
                    }
                    is += 2;
                    if chunk + 1 < QK_K / 64 {
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
            }
            s
        }
        GgmlType::Q6_K => {
            let mut s = 0f64;
            for (b, blk) in row.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[Q6_K_BLOCK_BYTES - 2..]);
                let ql = &blk[..QK_K / 2];
                let qh = &blk[QK_K / 2..QK_K / 2 + QK_K / 4];
                let scales = &blk[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
                let xb = &x[b * QK_K..(b + 1) * QK_K];
                for half in 0..2 {
                    let qlh = &ql[half * 64..half * 64 + 64];
                    let qhh = &qh[half * 32..half * 32 + 32];
                    let sch = &scales[half * 8..half * 8 + 8];
                    let xh = &xb[half * 128..half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((qlh[l] & 0x0F) | ((qhh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                        let s1 = d * f64::from(sch[is] as i8);
                        let s2 = d * f64::from(sch[is + 2] as i8);
                        let s3 = d * f64::from(sch[is + 4] as i8);
                        let s4 = d * f64::from(sch[is + 6] as i8);
                        s += (s1 * f64::from(q1)) * xh[l];
                        s += (s2 * f64::from(q2)) * xh[l + 32];
                        s += (s3 * f64::from(q3)) * xh[l + 64];
                        s += (s4 * f64::from(q4)) * xh[l + 96];
                    }
                }
            }
            s
        }
        GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
            panic!("f64 reference does not support {ty:?}")
        }
        GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4 => {
            panic!("{ty:?} is an internal repack layout, not GGUF data")
        }
    }
}

fn dequant_row_f64(ty: GgmlType, row: &[u8], cols: usize) -> Vec<f64> {
    let mut out = vec![0f64; cols];
    match ty {
        GgmlType::F32 => {
            for (c, o) in out.iter_mut().enumerate() {
                *o = f64_of_f32_le(&row[c * 4..c * 4 + 4]);
            }
        }
        GgmlType::F16 => {
            for (c, o) in out.iter_mut().enumerate() {
                *o = f64_of_f16_le(&row[c * 2..c * 2 + 2]);
            }
        }
        GgmlType::Q8_0 => {
            for (b, blk) in row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                for j in 0..QK {
                    out[b * QK + j] = d * f64::from(blk[2 + j] as i8);
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, blk) in row.chunks_exact(Q4_1_BLOCK_BYTES).enumerate() {
                let (d, min) = (f64_of_f16_le(&blk[..2]), f64_of_f16_le(&blk[2..4]));
                for j in 0..QK / 2 {
                    let q = blk[4 + j];
                    out[b * QK + j] = d * f64::from(q & 0x0F) + min;
                    out[b * QK + j + QK / 2] = d * f64::from(q >> 4) + min;
                }
            }
        }
        GgmlType::Q4_0 => {
            for (b, blk) in row.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                for j in 0..QK / 2 {
                    let q = blk[2 + j];
                    out[b * QK + j] = d * f64::from((q & 0x0F) as i8 - 8);
                    out[b * QK + j + QK / 2] = d * f64::from((q >> 4) as i8 - 8);
                }
            }
        }
        GgmlType::Q4_K => {
            for (b, blk) in row.chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let dmin = f64_of_f16_le(&blk[2..4]);
                let scales = &blk[4..4 + K_SCALE_SIZE];
                let qs = &blk[4 + K_SCALE_SIZE..];
                let mut is = 0usize;
                for chunk in 0..QK_K / 64 {
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * f64::from(sc);
                    let m1 = dmin * f64::from(m);
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * f64::from(sc);
                    let m2 = dmin * f64::from(m);
                    let base = b * QK_K + chunk * 64;
                    for l in 0..32 {
                        out[base + l] = d1 * f64::from(q[l] & 0x0F) - m1;
                        out[base + 32 + l] = d2 * f64::from(q[l] >> 4) - m2;
                    }
                    is += 2;
                }
            }
        }
        GgmlType::Q5_K => {
            for (b, blk) in row.chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[..2]);
                let dmin = f64_of_f16_le(&blk[2..4]);
                let scales = &blk[4..4 + K_SCALE_SIZE];
                let qh = &blk[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
                let qs = &blk[4 + K_SCALE_SIZE + QK_K / 8..];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in 0..QK_K / 64 {
                    let q = &qs[chunk * 32..chunk * 32 + 32];
                    let (sc, m) = get_scale_min_k4(is, scales);
                    let d1 = d * f64::from(sc);
                    let m1 = dmin * f64::from(m);
                    let (sc, m) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * f64::from(sc);
                    let m2 = dmin * f64::from(m);
                    let base = b * QK_K + chunk * 64;
                    for l in 0..32 {
                        let lo = (q[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi = (q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                        out[base + l] = d1 * f64::from(lo) - m1;
                        out[base + 32 + l] = d2 * f64::from(hi) - m2;
                    }
                    is += 2;
                    if chunk + 1 < QK_K / 64 {
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            for (b, blk) in row.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
                let d = f64_of_f16_le(&blk[Q6_K_BLOCK_BYTES - 2..]);
                let ql = &blk[..QK_K / 2];
                let qh = &blk[QK_K / 2..QK_K / 2 + QK_K / 4];
                let scales = &blk[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
                for half in 0..2 {
                    let qlh = &ql[half * 64..half * 64 + 64];
                    let qhh = &qh[half * 32..half * 32 + 32];
                    let sch = &scales[half * 8..half * 8 + 8];
                    let oh = b * QK_K + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((qlh[l] & 0x0F) | ((qhh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                        out[oh + l] = d * f64::from(sch[is] as i8) * f64::from(q1);
                        out[oh + l + 32] = d * f64::from(sch[is + 2] as i8) * f64::from(q2);
                        out[oh + l + 64] = d * f64::from(sch[is + 4] as i8) * f64::from(q3);
                        out[oh + l + 96] = d * f64::from(sch[is + 6] as i8) * f64::from(q4);
                    }
                }
            }
        }
        GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
            panic!("f64 reference does not support {ty:?}")
        }
        GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4 => {
            panic!("{ty:?} is an internal repack layout, not GGUF data")
        }
    }
    out
}

// ------------------------------------------------------- parallel matvec

fn matvec_f64(
    w: &WeightMatrix<'_>,
    x: &[f64],
    rows: std::ops::Range<usize>,
    pool: &ThreadPool,
) -> Vec<f64> {
    assert_eq!(x.len(), w.cols());
    let n = rows.len();
    assert!(rows.end <= w.rows());
    if n == 0 {
        return Vec::new();
    }
    let slots: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let workers = pool.workers().max(1);
    let tasks = if workers == 1 {
        1
    } else {
        n.min(workers * 4).max(1)
    };
    pool.run(tasks, &|task| {
        let start = rows.start + n * task / tasks;
        let end = rows.start + n * (task + 1) / tasks;
        for r in start..end {
            let v = dot_row_f64(w.ty(), w.row(r), w.cols(), x);
            slots[r - rows.start].store(v.to_bits(), Ordering::Relaxed);
        }
    });
    slots
        .into_iter()
        .map(|a| f64::from_bits(a.load(Ordering::Relaxed)))
        .collect()
}

fn matvec_all_f64(w: &WeightMatrix<'_>, x: &[f64], pool: &ThreadPool) -> Vec<f64> {
    matvec_f64(w, x, 0..w.rows(), pool)
}

// ------------------------------------------------------------- ref model

fn load_matrix<'a>(g: &Gguf<'a>, name: &str, rows: usize, cols: usize) -> WeightMatrix<'a> {
    let t = g
        .tensor(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    assert_eq!(t.n_dims, 2, "tensor {name} dims");
    assert_eq!(t.dims[0] as usize, cols, "tensor {name} cols");
    assert_eq!(t.dims[1] as usize, rows, "tensor {name} rows");
    t.as_matrix()
        .unwrap_or_else(|| panic!("invalid matrix {name}"))
}

fn load_f32_vec(g: &Gguf<'_>, name: &str, len: usize) -> Vec<f64> {
    let t = g
        .tensor(name)
        .unwrap_or_else(|| panic!("missing vector {name}"));
    assert_eq!(t.ty, GgmlType::F32, "vector {name} type");
    assert!(t.n_dims >= 1 && t.n_dims <= 4, "vector {name} dims");
    let total = (0..t.n_dims as usize)
        .map(|i| t.dims[i] as usize)
        .product::<usize>();
    assert_eq!(total, len, "vector {name} length");
    assert_eq!(t.data.len(), len * 4, "vector {name} bytes");
    (0..len)
        .map(|i| f64_of_f32_le(&t.data[i * 4..i * 4 + 4]))
        .collect()
}

struct RecWeights<'a> {
    qkv_gate: WeightMatrix<'a>,
    conv: Vec<f64>,
    ssm_a: Vec<f64>,
    dt_bias: Vec<f64>,
    beta_alpha: WeightMatrix<'a>,
    ssm_norm: Vec<f64>,
    ssm_out: WeightMatrix<'a>,
}

struct AttnWeights<'a> {
    q: WeightMatrix<'a>,
    k: WeightMatrix<'a>,
    v: WeightMatrix<'a>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    out: WeightMatrix<'a>,
}

enum LayerKind<'a> {
    Recurrent(RecWeights<'a>),
    Attention(AttnWeights<'a>),
}

struct RefLayer<'a> {
    attn_norm: Vec<f64>,
    post_attention_norm: Vec<f64>,
    ffn_gate: WeightMatrix<'a>,
    ffn_up: WeightMatrix<'a>,
    ffn_down: WeightMatrix<'a>,
    kind: LayerKind<'a>,
}

struct RefModel<'a> {
    cfg: Qwen35Config,
    token_embd: WeightMatrix<'a>,
    output: WeightMatrix<'a>,
    output_norm: Vec<f64>,
    layers: Vec<RefLayer<'a>>,
}

impl<'a> RefModel<'a> {
    fn load(g: &'a Gguf<'a>, cfg: Qwen35Config) -> Self {
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let vocab = cfg.vocab_size;
        let state = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let kernel = cfg.ssm.conv_kernel;
        let key_dim = groups * state;
        let conv_channels = 2 * key_dim + inner;
        let qkvz_rows = conv_channels + inner;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_full_rows = 2 * cfg.n_heads * cfg.head_dim;

        let token_embd = load_matrix(g, "token_embd.weight", vocab, d);
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            load_matrix(g, "output.weight", vocab, d)
        };
        let output_norm = load_f32_vec(g, "output_norm.weight", d);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}.");
            let attn_norm = load_f32_vec(g, &format!("{p}attn_norm.weight"), d);
            let post_attention_norm = load_f32_vec(g, &format!("{p}post_attention_norm.weight"), d);
            let ffn_gate = load_matrix(g, &format!("{p}ffn_gate.weight"), h, d);
            let ffn_up = load_matrix(g, &format!("{p}ffn_up.weight"), h, d);
            let ffn_down = load_matrix(g, &format!("{p}ffn_down.weight"), d, h);
            let kind = if cfg.recurrent[i] {
                let qkv_gate = load_matrix(g, &format!("{p}attn_qkv_gate.weight"), qkvz_rows, d);
                let conv =
                    load_f32_vec(g, &format!("{p}ssm_conv1d.weight"), kernel * conv_channels);
                let ssm_a = load_f32_vec(g, &format!("{p}ssm_a"), v_heads);
                let dt_bias = load_f32_vec(g, &format!("{p}ssm_dt.bias"), v_heads);
                let beta_alpha =
                    load_matrix(g, &format!("{p}ssm_beta_alpha.weight"), 2 * v_heads, d);
                let ssm_norm = load_f32_vec(g, &format!("{p}ssm_norm.weight"), state);
                let ssm_out = load_matrix(g, &format!("{p}ssm_out.weight"), d, inner);
                LayerKind::Recurrent(RecWeights {
                    qkv_gate,
                    conv,
                    ssm_a,
                    dt_bias,
                    beta_alpha,
                    ssm_norm,
                    ssm_out,
                })
            } else {
                let q = load_matrix(g, &format!("{p}attn_q.weight"), q_full_rows, d);
                let k = load_matrix(g, &format!("{p}attn_k.weight"), kv_dim, d);
                let v = load_matrix(g, &format!("{p}attn_v.weight"), kv_dim, d);
                let q_norm = load_f32_vec(g, &format!("{p}attn_q_norm.weight"), cfg.head_dim);
                let k_norm = load_f32_vec(g, &format!("{p}attn_k_norm.weight"), cfg.head_dim);
                let out = load_matrix(
                    g,
                    &format!("{p}attn_output.weight"),
                    d,
                    cfg.n_heads * cfg.head_dim,
                );
                LayerKind::Attention(AttnWeights {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    out,
                })
            };
            layers.push(RefLayer {
                attn_norm,
                post_attention_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
            });
        }
        RefModel {
            cfg,
            token_embd,
            output,
            output_norm,
            layers,
        }
    }
}

struct LayerState {
    rec: Vec<f64>,
    conv: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
}

struct RefState {
    layers: Vec<LayerState>,
}

impl RefState {
    fn new(cfg: &Qwen35Config, max_pos: usize) -> Self {
        let state = cfg.ssm.state_size;
        let key_dim = cfg.ssm.groups * state;
        let conv_channels = 2 * key_dim + cfg.ssm.inner;
        let prev = cfg.ssm.conv_kernel.saturating_sub(1);
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let layers = (0..cfg.n_layers)
            .map(|i| {
                if cfg.recurrent[i] {
                    LayerState {
                        rec: vec![0f64; cfg.ssm.v_heads * state * state],
                        conv: vec![0f64; conv_channels * prev],
                        k: Vec::new(),
                        v: Vec::new(),
                    }
                } else {
                    LayerState {
                        rec: Vec::new(),
                        conv: Vec::new(),
                        k: vec![0f64; max_pos * kv_dim],
                        v: vec![0f64; max_pos * kv_dim],
                    }
                }
            })
            .collect();
        Self { layers }
    }
}

// --------------------------------------------------------------- trace

struct TraceStore {
    map: HashMap<String, (usize, Vec<f64>)>,
}

impl TraceStore {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }

    fn push(&mut self, name: &str, row: usize, data: &[f64]) {
        let entry = self
            .map
            .entry(name.to_string())
            .or_insert_with(|| (row, Vec::new()));
        assert_eq!(entry.0, row, "trace row mismatch for {name}");
        entry.1.extend_from_slice(data);
    }

    fn write(&self, path: &Path, model: &RefModel<'_>) {
        let mut out: Vec<u8> = Vec::new();
        let write_capture = |name: &str, out: &mut Vec<u8>| {
            if let Some((row, data)) = self.map.get(name) {
                assert!(*row > 0 && data.len() % *row == 0);
                let ne0 = *row as u32;
                let ne1 = (data.len() / *row) as u32;
                out.extend_from_slice(&(name.len() as u32).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&ne0.to_le_bytes());
                out.extend_from_slice(&ne1.to_le_bytes());
                for &v in data {
                    out.extend_from_slice(&(v as f32).to_le_bytes());
                }
            }
        };
        for (l, layer) in model.layers.iter().enumerate() {
            write_capture(&format!("attn_norm-{l}"), &mut out);
            if matches!(&layer.kind, LayerKind::Recurrent(_)) {
                write_capture(&format!("linear_attn_qkvz-{l}"), &mut out);
                write_capture(&format!("beta_alpha-{l}"), &mut out);
                write_capture(&format!("final_output-{l}"), &mut out);
            }
            write_capture(&format!("attn_residual-{l}"), &mut out);
            write_capture(&format!("l_out-{l}"), &mut out);
        }
        write_capture("result_norm", &mut out);
        std::fs::write(path, &out).expect("write trace file");
    }
}

fn trace_push(trace: &mut Option<TraceStore>, name: &str, row: usize, data: &[f64]) {
    if let Some(tr) = trace.as_mut() {
        tr.push(name, row, data);
    }
}

impl RefModel<'_> {
    fn forward_token(
        &self,
        tok: u32,
        pos: usize,
        state: &mut [LayerState],
        pool: &ThreadPool,
        trace: &mut Option<TraceStore>,
    ) -> Vec<f64> {
        let cfg = &self.cfg;
        let d = cfg.dim;
        let state_size = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let kernel = cfg.ssm.conv_kernel;
        let key_dim = groups * state_size;
        let conv_channels = 2 * key_dim + inner;
        let eps = f64::from(cfg.rms_eps);
        let theta_scale = if cfg.rope_dims == 0 {
            1.0
        } else {
            f64::from(cfg.rope_theta).powf(-2.0 / cfg.rope_dims as f64)
        };
        let mut x = dequant_row_f64(self.token_embd.ty(), self.token_embd.row(tok as usize), d);
        for (l, layer) in self.layers.iter().enumerate() {
            let st = &mut state[l];
            let xb = rmsnorm_f64(&x, &layer.attn_norm, eps);
            if trace.is_some() {
                trace_push(trace, &format!("attn_norm-{l}"), d, &xb);
            }
            match &layer.kind {
                LayerKind::Recurrent(r) => {
                    let mut proj = matvec_all_f64(&r.qkv_gate, &xb, pool);
                    let ba = matvec_all_f64(&r.beta_alpha, &xb, pool);
                    if trace.is_some() {
                        trace_push(trace, &format!("linear_attn_qkvz-{l}"), proj.len(), &proj);
                        trace_push(trace, &format!("beta_alpha-{l}"), ba.len(), &ba);
                    }
                    conv_silu_f64(
                        &mut proj[..conv_channels],
                        &mut st.conv,
                        &r.conv,
                        conv_channels,
                        kernel,
                    );
                    for h in 0..groups {
                        l2_norm_f64(&mut proj[h * state_size..(h + 1) * state_size], eps);
                    }
                    for h in 0..groups {
                        let base = key_dim + h * state_size;
                        l2_norm_f64(&mut proj[base..base + state_size], eps);
                    }
                    let mut mix = vec![0f64; inner];
                    let mut delta = vec![0f64; state_size];
                    for h in 0..v_heads {
                        let g = h % groups;
                        let beta = sigmoid_f64(ba[h]);
                        let alpha = ba[v_heads + h];
                        let gate = softplus_f64(alpha + r.dt_bias[h]) * r.ssm_a[h];
                        let q_h = &proj[g * state_size..(g + 1) * state_size];
                        let k_h = &proj[key_dim + g * state_size..key_dim + (g + 1) * state_size];
                        let v_off = 2 * key_dim + h * state_size;
                        let v_h = &proj[v_off..v_off + state_size];
                        let s_h = &mut st.rec
                            [h * state_size * state_size..(h + 1) * state_size * state_size];
                        let out_h = &mut mix[h * state_size..(h + 1) * state_size];
                        delta_net_step_f64(s_h, q_h, k_h, v_h, beta, gate, &mut delta, out_h);
                    }
                    let z = &proj[conv_channels..conv_channels + inner];
                    for h in 0..v_heads {
                        let base = h * state_size;
                        let normed = rmsnorm_f64(&mix[base..base + state_size], &r.ssm_norm, eps);
                        for i in 0..state_size {
                            mix[base + i] = normed[i] * silu_f64(z[base + i]);
                        }
                    }
                    if trace.is_some() {
                        trace_push(trace, &format!("final_output-{l}"), inner, &mix);
                    }
                    let out = matvec_all_f64(&r.ssm_out, &mix, pool);
                    for i in 0..d {
                        x[i] += out[i];
                    }
                }
                LayerKind::Attention(a) => {
                    let hd = cfg.head_dim;
                    let nh = cfg.n_heads;
                    let nkv = cfg.n_kv_heads;
                    let kv_dim = nkv * hd;
                    let q_full_rows = 2 * nh * hd;
                    let q = matvec_all_f64(&a.q, &xb, pool);
                    let mut k = matvec_all_f64(&a.k, &xb, pool);
                    let v = matvec_all_f64(&a.v, &xb, pool);
                    assert_eq!(q.len(), q_full_rows);
                    let mut qn = vec![0f64; nh * hd];
                    for h in 0..nh {
                        let off = h * 2 * hd;
                        let normed = rmsnorm_f64(&q[off..off + hd], &a.q_norm, eps);
                        let dst = &mut qn[h * hd..(h + 1) * hd];
                        dst.copy_from_slice(&normed);
                        apply_rope_f64(dst, pos, cfg.rope_dims, theta_scale);
                    }
                    for kvh in 0..nkv {
                        let off = kvh * hd;
                        let mut kh = rmsnorm_f64(&k[off..off + hd], &a.k_norm, eps);
                        apply_rope_f64(&mut kh, pos, cfg.rope_dims, theta_scale);
                        k[off..off + hd].copy_from_slice(&kh);
                    }
                    let base = pos * kv_dim;
                    st.k[base..base + kv_dim].copy_from_slice(&k);
                    st.v[base..base + kv_dim].copy_from_slice(&v);
                    let group = nh / nkv;
                    let scale = 1.0 / (hd as f64).sqrt();
                    let mut attn_out = vec![0f64; nh * hd];
                    for h in 0..nh {
                        let kvh = h / group;
                        let qh = &qn[h * hd..(h + 1) * hd];
                        let kv_len = pos + 1;
                        let mut scores = vec![0f64; kv_len];
                        let mut max = f64::NEG_INFINITY;
                        for (t, score) in scores.iter_mut().enumerate() {
                            let kb = t * kv_dim + kvh * hd;
                            let kr = &st.k[kb..kb + hd];
                            let mut s = 0f64;
                            for dd in 0..hd {
                                s += qh[dd] * kr[dd];
                            }
                            *score = s * scale;
                            if *score > max {
                                max = *score;
                            }
                        }
                        let mut sum = 0f64;
                        for score in scores.iter_mut() {
                            *score = (*score - max).exp();
                            sum += *score;
                        }
                        for score in scores.iter_mut() {
                            *score /= sum;
                        }
                        let out_head = &mut attn_out[h * hd..(h + 1) * hd];
                        for (t, &p) in scores.iter().enumerate() {
                            let vb = t * kv_dim + kvh * hd;
                            let vr = &st.v[vb..vb + hd];
                            for dd in 0..hd {
                                out_head[dd] += p * vr[dd];
                            }
                        }
                        let gate_off = h * 2 * hd + hd;
                        for dd in 0..hd {
                            out_head[dd] *= sigmoid_f64(q[gate_off + dd]);
                        }
                    }
                    let out = matvec_all_f64(&a.out, &attn_out, pool);
                    for i in 0..d {
                        x[i] += out[i];
                    }
                }
            }
            if trace.is_some() {
                trace_push(trace, &format!("attn_residual-{l}"), d, &x);
            }
            let xb2 = rmsnorm_f64(&x, &layer.post_attention_norm, eps);
            let gate = matvec_all_f64(&layer.ffn_gate, &xb2, pool);
            let up = matvec_all_f64(&layer.ffn_up, &xb2, pool);
            let mut act = gate;
            for (i, a) in act.iter_mut().enumerate() {
                *a = silu_f64(*a) * up[i];
            }
            let down = matvec_all_f64(&layer.ffn_down, &act, pool);
            for i in 0..d {
                x[i] += down[i];
            }
            if trace.is_some() {
                trace_push(trace, &format!("l_out-{l}"), d, &x);
            }
        }
        x
    }

    fn compute_logits(
        &self,
        x: &[f64],
        ids: &[u32],
        pool: &ThreadPool,
        trace: &mut Option<TraceStore>,
    ) -> Vec<f64> {
        let d = self.cfg.dim;
        let eps = f64::from(self.cfg.rms_eps);
        let xb = rmsnorm_f64(x, &self.output_norm, eps);
        if trace.is_some() {
            trace_push(trace, "result_norm", d, &xb);
        }
        let n = ids.len();
        let slots: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let workers = pool.workers().max(1);
        let tasks = if workers == 1 {
            1
        } else {
            n.min(workers * 4).max(1)
        };
        pool.run(tasks, &|task| {
            let start = n * task / tasks;
            let end = n * (task + 1) / tasks;
            for idx in start..end {
                let id = ids[idx] as usize;
                assert!(id < self.output.rows(), "logit id out of range");
                let v = dot_row_f64(
                    self.output.ty(),
                    self.output.row(id),
                    self.output.cols(),
                    &xb,
                );
                slots[idx].store(v.to_bits(), Ordering::Relaxed);
            }
        });
        slots
            .into_iter()
            .map(|a| f64::from_bits(a.load(Ordering::Relaxed)))
            .collect()
    }

    fn run(&self, args: &Args) -> (Vec<Vec<f64>>, Option<TraceStore>) {
        let max_pos = args.prompt_tokens.len() + args.steps + 1;
        let mut state = RefState::new(&self.cfg, max_pos);
        let pool = ThreadPool::new(args.workers);
        let mut trace = if args.trace_out.is_some() {
            Some(TraceStore::new())
        } else {
            None
        };
        let vocab = self.cfg.vocab_size;
        let n_prompt = args.prompt_tokens.len();
        let mut x = Vec::new();
        for (pos, &tok) in args.prompt_tokens.iter().enumerate() {
            assert!((tok as usize) < vocab, "prompt token out of range");
            x = self.forward_token(tok, pos, &mut state.layers, &pool, &mut trace);
        }
        let mut rows = Vec::with_capacity(args.steps);
        rows.push(self.compute_logits(&x, &args.logit_ids, &pool, &mut trace));
        for s in 1..args.steps {
            let tok = args.forced_tokens[s - 1];
            assert!((tok as usize) < vocab, "forced token out of range");
            let pos = n_prompt + s - 1;
            x = self.forward_token(tok, pos, &mut state.layers, &pool, &mut trace);
            rows.push(self.compute_logits(&x, &args.logit_ids, &pool, &mut trace));
        }
        (rows, trace)
    }
}

// -------------------------------------------------------------- engine mode

fn run_engine(g: &Gguf<'_>, args: &Args, backend_name: &str) -> Vec<Vec<f64>> {
    let model = Model::load(g).expect("load qwen35 model");
    let scalar = Scalar;
    let aarch = Aarch64::new(detect_cpu_features());
    let backend: &dyn compute::Backend = match backend_name {
        "scalar" => &scalar,
        "aarch64" => &aarch,
        other => panic!("unknown --engine backend {other:?}"),
    };
    let pool = InlinePool;
    let mut hook = NoHook;
    let needed = args.prompt_tokens.len() + args.steps + 1;
    let mut session = Session::new(
        &model,
        SessionOptions {
            kv_type: KvType::F32,
            context_len: needed,
            max_bytes: u64::MAX,
        },
    )
    .expect("qwen35 session");
    session
        .prefill(&args.prompt_tokens, backend, &pool, &mut hook)
        .expect("qwen35 prefill");
    let mut rows = Vec::with_capacity(args.steps);
    for s in 0..args.steps {
        let logits = session.logits();
        let mut row = Vec::with_capacity(args.logit_ids.len());
        for &id in &args.logit_ids {
            assert!((id as usize) < logits.len(), "logit id out of range");
            row.push(f64::from(logits[id as usize]));
        }
        rows.push(row);
        if s + 1 < args.steps {
            let tok = args.forced_tokens[s];
            session
                .decode(tok, backend, &pool, &mut hook)
                .expect("qwen35 decode");
        }
    }
    rows
}

// --------------------------------------------------------------------- io

fn write_json(path: &Path, mode: &str, args: &Args, rows: &[Vec<f64>]) {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"mode\": \"{mode}\",");
    let _ = writeln!(s, "  \"steps\": {},", args.steps);
    let _ = write!(s, "  \"ids\": [");
    for (i, id) in args.logit_ids.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{id}");
    }
    s.push_str("],\n  \"logits\": [\n");
    for (si, row) in rows.iter().enumerate() {
        s.push_str("    [");
        for (i, v) in row.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{v:.17e}");
        }
        s.push(']');
        if si + 1 < rows.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ]\n}\n");
    std::fs::write(path, s).expect("write output json");
}

fn main() {
    let args = parse_args();
    let started = Instant::now();
    let bytes = std::fs::read(&args.model).expect("read model");
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse gguf");
    if let Some(backend) = &args.engine {
        let rows = run_engine(&gguf, &args, backend);
        let mode = format!("engine-{backend}");
        write_json(&args.out, &mode, &args, &rows);
        eprintln!(
            "f64_reference_qwen35: mode={mode} steps={} ids={} elapsed={:.2}s",
            args.steps,
            args.logit_ids.len(),
            started.elapsed().as_secs_f64()
        );
        return;
    }
    let cfg = Qwen35Config::from_gguf(&gguf).expect("qwen35 config");
    let model = RefModel::load(&gguf, cfg);
    let (rows, trace) = model.run(&args);
    if let (Some(path), Some(trace)) = (&args.trace_out, &trace) {
        trace.write(path, &model);
    }
    write_json(&args.out, "f64-reference", &args, &rows);
    eprintln!(
        "f64_reference_qwen35: mode=f64-reference steps={} ids={} workers={} elapsed={:.2}s",
        args.steps,
        args.logit_ids.len(),
        args.workers,
        started.elapsed().as_secs_f64()
    );
}
