//! H-N6 evidence tool: compare the f32 engine and pinned-llama.cpp reference
//! logits for the worst large-model parity step against an f64 forward
//! reference. The f64 reference uses the same quantized weight values and
//! (by default) the same Q8_0 activation quantization as the engine, but
//! accumulates block products, scaling and all layer arithmetic in f64.
//!
//! Usage (release recommended; models are git-ignored):
//!   cargo run --release -p platform-hosted --example f64_reference -- \
//!       smollm2-135m-q8_0 [quant|dequant]

#[path = "../../../tests/support/json.rs"]
mod json;

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::f16::f16_to_f32;
use compute::{read_f32, GgmlType, WeightMatrix, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK};
use inference_core::{Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits, LlamaConfig};
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::path::PathBuf;
use std::vec::Vec;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scale_f64(block: &[u8]) -> f64 {
    f64::from(f16_to_f32(u16::from_le_bytes([block[0], block[1]])))
}

fn matvec_f64(w: &WeightMatrix<'_>, x: &[f64], quant_act: bool) -> Vec<f64> {
    assert_eq!(x.len(), w.cols());
    let cols = w.cols();
    let mut out = vec![0f64; w.rows()];
    match w.ty() {
        GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4 => {
            unreachable!("the f64 reference reads GGUF layouts only")
        }
        GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0
        | GgmlType::Q4_1 => {
            panic!("f64 reference does not support K-quant types in step Q2a")
        }
        GgmlType::F32 => {
            for (r, o) in out.iter_mut().enumerate() {
                let row = w.row(r);
                let mut s = 0f64;
                for (c, &xv) in x.iter().enumerate() {
                    s += f64::from(read_f32(row, c)) * xv;
                }
                *o = s;
            }
        }
        GgmlType::F16 => {
            for (r, o) in out.iter_mut().enumerate() {
                let row = w.row(r);
                let mut s = 0f64;
                for (h, &xv) in row.chunks_exact(2).zip(x) {
                    s += f64::from(f16_to_f32(u16::from_le_bytes([h[0], h[1]]))) * xv;
                }
                *o = s;
            }
        }
        GgmlType::Q8_0 => {
            let xq = if quant_act {
                let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut q = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
                backend_scalar::quantize_row_q8_0(&xf, &mut q);
                Some(q)
            } else {
                None
            };
            for (r, o) in out.iter_mut().enumerate() {
                let row = w.row(r);
                let mut acc = 0f64;
                for b in 0..cols / QK {
                    let wb = &row[b * Q8_0_BLOCK_BYTES..];
                    let dw = scale_f64(wb);
                    if let Some(xq) = &xq {
                        let xb = &xq[b * Q8_0_BLOCK_BYTES..];
                        let mut isum = 0i64;
                        for j in 0..QK {
                            isum += i64::from(wb[2 + j] as i8) * i64::from(xb[2 + j] as i8);
                        }
                        acc += (isum as f64) * dw * scale_f64(xb);
                    } else {
                        for j in 0..QK {
                            acc += dw * f64::from(wb[2 + j] as i8) * x[b * QK + j];
                        }
                    }
                }
                *o = acc;
            }
        }
        GgmlType::Q4_0 => {
            let xq = if quant_act {
                let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut q = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
                backend_scalar::quantize_row_q8_0(&xf, &mut q);
                Some(q)
            } else {
                None
            };
            for (r, o) in out.iter_mut().enumerate() {
                let row = w.row(r);
                let mut acc = 0f64;
                for b in 0..cols / QK {
                    let wb = &row[b * Q4_0_BLOCK_BYTES..];
                    let dw = scale_f64(wb);
                    if let Some(xq) = &xq {
                        let xb = &xq[b * Q8_0_BLOCK_BYTES..];
                        let mut isum = 0i64;
                        for j in 0..QK / 2 {
                            let q = wb[2 + j];
                            let lo = i64::from((q & 0x0F) as i8 - 8);
                            let hi = i64::from((q >> 4) as i8 - 8);
                            isum += lo * i64::from(xb[2 + j] as i8)
                                + hi * i64::from(xb[2 + j + QK / 2] as i8);
                        }
                        acc += (isum as f64) * dw * scale_f64(xb);
                    } else {
                        for j in 0..QK / 2 {
                            let q = wb[2 + j];
                            let lo = f64::from((q & 0x0F) as i8 - 8);
                            let hi = f64::from((q >> 4) as i8 - 8);
                            acc += dw * lo * x[b * QK + j];
                            acc += dw * hi * x[b * QK + j + QK / 2];
                        }
                    }
                }
                *o = acc;
            }
        }
    }
    out
}

fn dequant_row_f64(w: &WeightMatrix<'_>, r: usize) -> Vec<f64> {
    let row = w.row(r);
    vec_from_row(w.ty(), w.cols(), row)
}

fn vec_from_row(ty: GgmlType, cols: usize, row: &[u8]) -> Vec<f64> {
    let mut out = vec![0f64; cols];
    match ty {
        GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4 => {
            unreachable!("the f64 reference reads GGUF layouts only")
        }
        GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0
        | GgmlType::Q4_1 => {
            panic!("f64 reference does not support K-quant types in step Q2a")
        }
        GgmlType::F32 => {
            for (c, o) in out.iter_mut().enumerate() {
                *o = f64::from(read_f32(row, c));
            }
        }
        GgmlType::F16 => {
            for (o, h) in out.iter_mut().zip(row.chunks_exact(2)) {
                *o = f64::from(f16_to_f32(u16::from_le_bytes([h[0], h[1]])));
            }
        }
        GgmlType::Q8_0 => {
            for (b, chunk) in row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let d = scale_f64(chunk);
                for j in 0..QK {
                    out[b * QK + j] = d * f64::from(chunk[2 + j] as i8);
                }
            }
        }
        GgmlType::Q4_0 => {
            for (b, chunk) in row.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
                let d = scale_f64(chunk);
                for j in 0..QK / 2 {
                    let q = chunk[2 + j];
                    out[b * QK + j] = d * f64::from((q & 0x0F) as i8 - 8);
                    out[b * QK + j + QK / 2] = d * f64::from((q >> 4) as i8 - 8);
                }
            }
        }
    }
    out
}

fn load_matrix<'a>(g: &'a Gguf<'a>, name: &str) -> WeightMatrix<'a> {
    g.tensor(name)
        .and_then(|t| t.as_matrix())
        .unwrap_or_else(|| panic!("missing/invalid matrix {name}"))
}

fn load_norm(g: &Gguf<'_>, name: &str, n: usize) -> Vec<f64> {
    let t = g.tensor(name).expect("norm tensor");
    let mut v = vec![0f32; n];
    compute::copy_f32_le(t.data, &mut v);
    v.into_iter().map(f64::from).collect()
}

struct RefLayer<'a> {
    attn_norm: Vec<f64>,
    attn_q: WeightMatrix<'a>,
    attn_k: WeightMatrix<'a>,
    attn_v: WeightMatrix<'a>,
    attn_output: WeightMatrix<'a>,
    ffn_norm: Vec<f64>,
    ffn_gate: WeightMatrix<'a>,
    ffn_up: WeightMatrix<'a>,
    ffn_down: WeightMatrix<'a>,
}

struct RefModel<'a> {
    cfg: LlamaConfig,
    token_embd: WeightMatrix<'a>,
    output: WeightMatrix<'a>,
    output_norm: Vec<f64>,
    layers: Vec<RefLayer<'a>>,
}

impl<'a> RefModel<'a> {
    fn load(g: &'a Gguf<'a>, cfg: LlamaConfig) -> Self {
        let mut layers = Vec::new();
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}.");
            layers.push(RefLayer {
                attn_norm: load_norm(g, &format!("{p}attn_norm.weight"), cfg.dim),
                attn_q: load_matrix(g, &format!("{p}attn_q.weight")),
                attn_k: load_matrix(g, &format!("{p}attn_k.weight")),
                attn_v: load_matrix(g, &format!("{p}attn_v.weight")),
                attn_output: load_matrix(g, &format!("{p}attn_output.weight")),
                ffn_norm: load_norm(g, &format!("{p}ffn_norm.weight"), cfg.dim),
                ffn_gate: load_matrix(g, &format!("{p}ffn_gate.weight")),
                ffn_up: load_matrix(g, &format!("{p}ffn_up.weight")),
                ffn_down: load_matrix(g, &format!("{p}ffn_down.weight")),
            });
        }
        let token_embd = load_matrix(g, "token_embd.weight");
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            load_matrix(g, "output.weight")
        };
        RefModel {
            cfg,
            output_norm: load_norm(g, "output_norm.weight", cfg.dim),
            token_embd,
            output,
            layers,
        }
    }

    fn rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64;
        let scale = 1.0 / (ss + eps).sqrt();
        x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
    }

    fn rope(v: &mut [f64], pos: usize, head_dim: usize, theta_scale: f64) {
        let mut theta = pos as f64;
        for i in 0..head_dim / 2 {
            let (s, c) = theta.sin_cos();
            let x0 = v[2 * i];
            let x1 = v[2 * i + 1];
            v[2 * i] = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
            theta *= theta_scale;
        }
    }

    fn forward(&self, tokens: &[u32], quant_act: bool) -> Vec<f64> {
        let cfg = self.cfg;
        let d = cfg.dim;
        let head_dim = cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * head_dim;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let n = tokens.len();
        let theta_scale = f64::from(cfg.rope_theta).powf(-2.0 / head_dim as f64);
        let attn_scale = 1.0 / (head_dim as f64).sqrt();
        let eps = f64::from(cfg.rms_eps);
        let mut k_cache = vec![vec![0f64; n * kv_dim]; cfg.n_layers];
        let mut v_cache = vec![vec![0f64; n * kv_dim]; cfg.n_layers];
        let mut last_logits = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = dequant_row_f64(&self.token_embd, tok as usize);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let xb = Self::rmsnorm(&x, &layer.attn_norm, eps);
                let mut q = matvec_f64(&layer.attn_q, &xb, quant_act);
                let mut k = matvec_f64(&layer.attn_k, &xb, quant_act);
                let v = matvec_f64(&layer.attn_v, &xb, quant_act);
                for head in 0..cfg.n_heads {
                    Self::rope(
                        &mut q[head * head_dim..(head + 1) * head_dim],
                        pos,
                        head_dim,
                        theta_scale,
                    );
                }
                for head in 0..cfg.n_kv_heads {
                    Self::rope(
                        &mut k[head * head_dim..(head + 1) * head_dim],
                        pos,
                        head_dim,
                        theta_scale,
                    );
                }
                let slot = pos * kv_dim;
                k_cache[layer_idx][slot..slot + kv_dim].copy_from_slice(&k);
                v_cache[layer_idx][slot..slot + kv_dim].copy_from_slice(&v);

                let mut attn = vec![0f64; d];
                for head in 0..cfg.n_heads {
                    let kv_head = head / group;
                    let head_off = kv_head * head_dim;
                    let qh = &q[head * head_dim..(head + 1) * head_dim];
                    let mut scores = vec![0f64; pos + 1];
                    let mut max = f64::NEG_INFINITY;
                    for (t, score) in scores.iter_mut().enumerate() {
                        let k_off = t * kv_dim + head_off;
                        let kr = &k_cache[layer_idx][k_off..k_off + head_dim];
                        let mut s = 0f64;
                        for dd in 0..head_dim {
                            s += qh[dd] * kr[dd];
                        }
                        *score = s * attn_scale;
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
                    let out_head = &mut attn[head * head_dim..(head + 1) * head_dim];
                    for (t, &p) in scores.iter().enumerate() {
                        let v_off = t * kv_dim + head_off;
                        let vr = &v_cache[layer_idx][v_off..v_off + head_dim];
                        for dd in 0..head_dim {
                            out_head[dd] += p * vr[dd];
                        }
                    }
                }
                let proj = matvec_f64(&layer.attn_output, &attn, quant_act);
                for i in 0..d {
                    x[i] += proj[i];
                }
                let xb2 = Self::rmsnorm(&x, &layer.ffn_norm, eps);
                let mut gate = matvec_f64(&layer.ffn_gate, &xb2, quant_act);
                let up = matvec_f64(&layer.ffn_up, &xb2, quant_act);
                for i in 0..gate.len() {
                    let g = gate[i];
                    gate[i] = g / (1.0 + (-g).exp()) * up[i];
                }
                let down = matvec_f64(&layer.ffn_down, &gate, quant_act);
                for i in 0..d {
                    x[i] += down[i];
                }
            }
            if pos + 1 == n {
                let xb = Self::rmsnorm(&x, &self.output_norm, eps);
                last_logits = matvec_f64(&self.output, &xb, quant_act);
            }
        }
        last_logits
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let case = args
        .first()
        .expect("usage: f64_reference <case> [quant|dequant]");
    let quant_act = args.get(1).map(String::as_str) != Some("dequant");
    let root = repo_root();
    let model_path = root.join(format!("models/{case}.gguf"));
    let vec_text =
        std::fs::read_to_string(root.join(format!("tests/vectors/{case}.json"))).expect("vector");
    let doc = json::parse(&vec_text).expect("parse vector json");
    let prompt_tokens: Vec<u32> = doc
        .get("prompt_tokens")
        .and_then(|x| x.as_arr())
        .expect("prompt_tokens")
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let generated: Vec<u32> = doc
        .get("generated")
        .and_then(|x| x.as_arr())
        .expect("generated")
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let want_top: Vec<Vec<(u32, f32)>> = doc
        .get("top_logits")
        .and_then(|x| x.as_arr())
        .expect("top_logits")
        .iter()
        .map(|step| {
            step.as_arr()
                .unwrap()
                .iter()
                .map(|pair| {
                    let p = pair.as_arr().unwrap();
                    (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap() as f32)
                })
                .collect()
        })
        .collect();

    let bytes = std::fs::read(&model_path).expect("read model");
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse gguf");
    let cfg = LlamaConfig::from_gguf(&gguf).expect("config");
    let model = Model::load(&gguf).expect("model");
    let pool = ThreadPool::new(4);
    let scalar = Scalar;
    let aarch64 = Aarch64::new(detect_cpu_features());
    let opts = SessionOptions {
        kv_type: inference_core::KvType::F32,
        context_len: model.config.max_seq_len,
        max_bytes: u64::MAX,
    };
    let mut s_scalar = Session::new(&model, opts).expect("session");
    let mut s_aarch = Session::new(&model, opts).expect("session");
    s_scalar
        .prefill(&prompt_tokens, &scalar, &pool, &mut NoHook)
        .expect("prefill scalar");
    s_aarch
        .prefill(&prompt_tokens, &aarch64, &pool, &mut NoHook)
        .expect("prefill aarch64");

    // (step, token, llama, scalar, aarch64, max_pair_diff)
    let mut rows = Vec::new();
    for (step, tops) in want_top.iter().enumerate() {
        for &(id, want) in tops {
            let sv = s_scalar.logits()[id as usize];
            let av = s_aarch.logits()[id as usize];
            let d_s = (sv - want).abs();
            let d_a = (av - want).abs();
            rows.push((step, id, want, sv, av, d_s.max(d_a)));
        }
        if step + 1 < want_top.len() {
            let next = generated[step];
            s_scalar
                .decode(next, &scalar, &pool, &mut NoHook)
                .expect("decode scalar");
            s_aarch
                .decode(next, &aarch64, &pool, &mut NoHook)
                .expect("decode aarch64");
        }
    }
    let worst = rows
        .iter()
        .copied()
        .max_by(|a, b| a.5.total_cmp(&b.5))
        .expect("rows");
    let (w_step, w_id, w_llama, w_s, w_a, _) = worst;
    println!(
        "case={case} mode={} worst top-logit diff: step={w_step} token={w_id} llama={w_llama:.6} scalar={w_s:.6} aarch64={w_a:.6} |scalar-llama|={:.6} |aarch64-llama|={:.6}",
        if quant_act { "quantized-ops" } else { "dequantized" },
        (w_s - w_llama).abs(),
        (w_a - w_llama).abs()
    );

    let ref_model = RefModel::load(&gguf, cfg);
    let mut seq = prompt_tokens.clone();
    seq.extend_from_slice(&generated[..w_step.min(generated.len())]);
    let f64_logits = ref_model.forward(&seq, quant_act);
    println!(
        "f64 reference at step {w_step} (sequence {} tokens):",
        seq.len()
    );
    for &(id, want) in &want_top[w_step] {
        let f = f64_logits[id as usize];
        let row = rows
            .iter()
            .find(|r| r.0 == w_step && r.1 == id)
            .expect("row");
        let sv = row.3;
        let av = row.4;
        println!(
            "  token {id:>6}: llama={want:>10.6} scalar={sv:>10.6} aarch64={av:>10.6} f64={f:>10.6} |scalar-f64|={:.6} |aarch64-f64|={:.6} |llama-f64|={:.6}",
            (f64::from(sv) - f).abs(),
            (f64::from(av) - f).abs(),
            (f64::from(want) - f).abs()
        );
    }
}
