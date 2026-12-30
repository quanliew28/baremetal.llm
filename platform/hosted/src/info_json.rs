//! `bmllm info --json`: a machine-readable manifest of the platform and, when a
//! model is given, the GGUF container (header, metadata and tensors) plus a
//! best-effort decode of the model config and tokenizer.
//!
//! Dependency-free JSON (RFC 8259): one object on one line, deterministic —
//! metadata and tensors stay in file order, and large arrays (for example the
//! tokenizer vocabulary) are summarised by element type and length rather than
//! dumped in full. The config and tokenizer blocks are best-effort: a GGUF
//! whose architecture this engine does not load still yields a full container
//! manifest, with `"config": null` and a `"config_error"` string.

use std::fmt::Write;

use inference_core::Model;
use model_format::{Gguf, Limits, MetaValue, TensorInfo};
use platform_api::ModelStore;
use platform_hosted::{platform_info, FileModelStore};
use tokenizer::Tokenizer;

/// Prints the manifest for an optional model path and returns.
pub fn print(model: Option<&str>) -> Result<(), String> {
    println!("{}", render(model)?);
    Ok(())
}

fn render(model: Option<&str>) -> Result<String, String> {
    let mut out = String::new();
    out.push('{');
    write_key(&mut out, "bmllm_version");
    push_str(&mut out, crate::RELEASE_VERSION);
    out.push(',');
    write_key(&mut out, "platform");
    platform_object(&mut out);
    if let Some(path) = model {
        out.push(',');
        write_key(&mut out, "model");
        model_object(&mut out, path)?;
    }
    out.push('}');
    Ok(out)
}

fn platform_object(out: &mut String) {
    let info = platform_info();
    out.push('{');
    write_key(out, "device");
    push_str(out, info.device);
    out.push(',');
    write_key(out, "boot_env");
    push_str(out, info.boot_env.as_str());
    out.push(',');
    write_key(out, "cpu_count");
    let _ = write!(out, "{}", info.cpu_count);
    out.push(',');
    write_key(out, "ram_total_bytes");
    match info.ram_total_bytes {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
    out.push(',');
    write_key(out, "cpu_features");
    let f = info.cpu_features;
    let _ = write!(
        out,
        "{{\"neon\":{},\"fp16\":{},\"dotprod\":{},\"i8mm\":{},\"sve\":{}}}",
        f.neon, f.fp16, f.dotprod, f.i8mm, f.sve
    );
    out.push('}');
}

fn model_object(out: &mut String, path: &str) -> Result<(), String> {
    let store = FileModelStore::from_file(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let bytes = store
        .bytes(0)
        .ok_or_else(|| "model store is empty".to_string())?;
    let gguf =
        Gguf::parse(bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    out.push('{');
    write_key(out, "path");
    push_str(out, path);
    out.push(',');
    write_key(out, "gguf_version");
    let _ = write!(out, "{}", gguf.version);
    out.push(',');
    write_key(out, "gguf_alignment");
    let _ = write!(out, "{}", gguf.alignment);
    out.push(',');
    write_key(out, "architecture");
    push_str(out, architecture(&gguf));
    out.push(',');
    write_key(out, "metadata_count");
    let _ = write!(out, "{}", gguf.metadata().len());
    out.push(',');
    write_key(out, "tensor_count");
    let _ = write!(out, "{}", gguf.tensors().len());
    out.push(',');
    write_key(out, "metadata");
    metadata_array(out, &gguf);
    out.push(',');
    write_key(out, "tensors");
    tensors_array(out, &gguf);
    out.push(',');
    write_key(out, "config");
    match Model::load(&gguf) {
        Ok(model) => config_object(out, &model),
        Err(e) => {
            out.push_str("null,");
            write_key(out, "config_error");
            push_str(out, &format!("{e:?}"));
        }
    }
    out.push(',');
    write_key(out, "tokenizer");
    match Tokenizer::from_gguf(&gguf) {
        Ok(tok) => tokenizer_object(out, &gguf, &tok),
        Err(_) => out.push_str("null"),
    }
    out.push('}');
    Ok(())
}

fn metadata_array(out: &mut String, gguf: &Gguf<'_>) {
    out.push('[');
    for (i, &(key, value)) in gguf.metadata().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        write_key(out, "key");
        push_str(out, key);
        out.push(',');
        push_typed_value(out, value);
        out.push('}');
    }
    out.push(']');
}

/// Writes `"type":<tag>,"value":<v>` for a scalar, or
/// `"type":"array","elem_type":<tag>,"len":<n>` for an array (the elements are
/// summarised, never dumped).
fn push_typed_value(out: &mut String, v: MetaValue<'_>) {
    match v {
        MetaValue::U8(n) => int_kv(out, "u8", i128::from(n)),
        MetaValue::I8(n) => int_kv(out, "i8", i128::from(n)),
        MetaValue::U16(n) => int_kv(out, "u16", i128::from(n)),
        MetaValue::I16(n) => int_kv(out, "i16", i128::from(n)),
        MetaValue::U32(n) => int_kv(out, "u32", i128::from(n)),
        MetaValue::I32(n) => int_kv(out, "i32", i128::from(n)),
        MetaValue::U64(n) => int_kv(out, "u64", i128::from(n)),
        MetaValue::I64(n) => int_kv(out, "i64", i128::from(n)),
        MetaValue::F32(x) => float_kv(out, "f32", f64::from(x)),
        MetaValue::F64(x) => float_kv(out, "f64", x),
        MetaValue::Bool(b) => {
            let _ = write!(out, "\"type\":\"bool\",\"value\":{b}");
        }
        MetaValue::Str(s) => {
            out.push_str("\"type\":\"str\",\"value\":");
            push_str(out, s);
        }
        MetaValue::Array(a) => {
            let _ = write!(
                out,
                "\"type\":\"array\",\"elem_type\":\"{}\",\"len\":{}",
                value_type_name(a.elem_type),
                a.len
            );
        }
    }
}

fn int_kv(out: &mut String, ty: &str, n: i128) {
    let _ = write!(out, "\"type\":\"{ty}\",\"value\":{n}");
}

fn float_kv(out: &mut String, ty: &str, x: f64) {
    let _ = write!(out, "\"type\":\"{ty}\",\"value\":");
    push_f64(out, x);
}

fn tensors_array(out: &mut String, gguf: &Gguf<'_>) {
    out.push('[');
    for (i, t) in gguf.tensors().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        write_key(out, "name");
        push_str(out, t.name);
        out.push(',');
        write_key(out, "type");
        push_str(out, &format!("{:?}", t.ty));
        out.push(',');
        write_key(out, "n_dims");
        let _ = write!(out, "{}", t.n_dims);
        out.push(',');
        write_key(out, "dims");
        push_dims(out, t);
        out.push('}');
    }
    out.push(']');
}

fn push_dims(out: &mut String, t: &TensorInfo<'_>) {
    out.push('[');
    let n = (t.n_dims as usize).min(t.dims.len());
    for (i, d) in t.dims.iter().take(n).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d}");
    }
    out.push(']');
}

fn config_object(out: &mut String, model: &Model) {
    let c = &model.config;
    let _ = write!(
        out,
        "{{\"vocab_size\":{},\"dim\":{},\"hidden_dim\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"max_seq_len\":{},",
        c.vocab_size, c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim, c.max_seq_len
    );
    out.push_str("\"rope_theta\":");
    push_f64(out, f64::from(c.rope_theta));
    out.push_str(",\"rms_eps\":");
    push_f64(out, f64::from(c.rms_eps));
    let _ = write!(
        out,
        ",\"tied_embeddings\":{},\"weight_bytes\":{}}}",
        c.tied_embeddings,
        model.weight_bytes()
    );
}

fn tokenizer_object(out: &mut String, gguf: &Gguf<'_>, tok: &Tokenizer) {
    let model = match gguf.get("tokenizer.ggml.model") {
        Some(MetaValue::Str(s)) => s,
        _ => "unknown",
    };
    out.push('{');
    out.push_str("\"model\":");
    push_str(out, model);
    let _ = write!(out, ",\"vocab_size\":{},", tok.vocab_size());
    out.push_str("\"bos\":");
    push_opt_u32(out, tok.bos);
    out.push_str(",\"eos\":");
    push_opt_u32(out, tok.eos);
    out.push_str(",\"unk\":");
    push_opt_u32(out, tok.unk);
    let _ = write!(out, ",\"add_bos\":{}}}", tok.add_bos);
}

fn architecture<'a>(gguf: &Gguf<'a>) -> &'a str {
    match gguf.get("general.architecture") {
        Some(MetaValue::Str(s)) => s,
        _ => "unknown",
    }
}

/// GGUF metadata value-type ids (RFC-free: the on-disk numbering).
fn value_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "str",
        9 => "array",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "unknown",
    }
}

fn push_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Finite floats as the shortest round-trip decimal (`-0.0` as `0`); anything
/// non-finite as JSON `null`, as RFC 8259 has no NaN or infinity.
fn push_f64(out: &mut String, x: f64) {
    if x.is_finite() {
        if x == 0.0 {
            out.push('0');
        } else {
            let _ = write!(out, "{x}");
        }
    } else {
        out.push_str("null");
    }
}

fn write_key(out: &mut String, key: &str) {
    push_str(out, key);
    out.push(':');
}

/// A JSON string, escaped per RFC 8259 (matches `benchmark::json`).
fn push_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
