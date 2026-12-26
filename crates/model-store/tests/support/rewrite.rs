//! Changes one thing in a synthetic GGUF: a metadata value or a tensor.

use super::{align_up, encode_meta_value, push_str};
use model_format::{Gguf, Limits, MetaValue};

pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<u8>,
}

fn type_id(v: &MetaValue<'_>) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::Str(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

/// `bytes` with each key of `set` replaced or added and `edit` applied to the
/// tensor list.
pub fn rewrite(
    bytes: &[u8],
    set: &[(&str, MetaValue<'_>)],
    edit: impl FnOnce(&mut Vec<Tensor>),
) -> Vec<u8> {
    let g = Gguf::parse(bytes, &Limits::default()).unwrap();
    let mut meta: Vec<(&str, MetaValue<'_>)> = g.metadata().to_vec();
    for &(key, value) in set {
        match meta.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => meta.push((key, value)),
        }
    }
    let mut tensors: Vec<Tensor> = g
        .tensors()
        .iter()
        .map(|t| Tensor {
            name: t.name.to_string(),
            dims: t.dims[..t.n_dims as usize].to_vec(),
            ty: t.ty.id(),
            data: t.data.to_vec(),
        })
        .collect();
    edit(&mut tensors);

    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        push_str(&mut out, key);
        out.extend_from_slice(&type_id(&value).to_le_bytes());
        encode_meta_value(&mut out, value);
    }
    let mut offset = 0usize;
    for t in &tensors {
        push_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        offset = align_up(offset + t.data.len(), 32);
    }
    out.resize(align_up(out.len(), 32), 0);
    for t in &tensors {
        out.extend_from_slice(&t.data);
        out.resize(align_up(out.len(), 32), 0);
    }
    out
}
