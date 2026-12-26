//! `inspect` and `Model::load` give the same answer, one test per
//! architecture: each case damages one thing in a small synthetic model.

mod support;

use compute::GgmlType;
use inference_core::{InferenceError, Model};
use model_format::{Gguf, Limits, MetaValue};
use model_store::{inspect_bytes, InspectLimits};
use support::rewrite::{rewrite, Tensor};
use support::{synthetic_granite, synthetic_lfm3, synthetic_model, synthetic_qwen35};

/// Why `Model::load` refuses, or `None`.
fn load_reason(bytes: &[u8]) -> Option<&'static str> {
    let gguf = match Gguf::parse(bytes, &Limits::default()) {
        Ok(g) => g,
        Err(e) => return Some(e.reason()),
    };
    match Model::load(&gguf) {
        Ok(_) => None,
        Err(InferenceError::Model(e)) => Some(e.reason()),
        Err(e) => panic!("unexpected {e:?}"),
    }
}

fn same(case: &str, bytes: &[u8], expected: Option<&str>) {
    let info =
        inspect_bytes(bytes, &InspectLimits::default()).unwrap_or_else(|e| panic!("{case}: {e:?}"));
    assert_eq!(load_reason(bytes), expected, "{case}: load");
    assert_eq!(info.unsupported_reason, expected, "{case}: inspect");
    assert_eq!(info.supported, expected.is_none(), "{case}");
}

fn set(base: &[u8], key: &str, value: MetaValue<'_>) -> Vec<u8> {
    rewrite(base, &[(key, value)], |_| {})
}

fn edit(base: &[u8], f: impl FnOnce(&mut Vec<Tensor>)) -> Vec<u8> {
    rewrite(base, &[], f)
}

fn without(base: &[u8], name: &str) -> Vec<u8> {
    edit(base, |t| t.retain(|t| t.name != name))
}

fn halved_type(base: &[u8], name: &str) -> Vec<u8> {
    edit(base, |t| {
        let t = t.iter_mut().find(|t| t.name == name).unwrap();
        t.ty = GgmlType::F16.id();
        t.data.truncate(t.data.len() / 2);
    })
}

fn misshapen(base: &[u8], name: &str) -> Vec<u8> {
    edit(base, |t| {
        let t = t.iter_mut().find(|t| t.name == name).unwrap();
        t.dims[0] *= 2;
        t.data.extend_from_within(..);
    })
}

/// Cases every architecture has: the sizes under `prefix` and the tensors.
fn common(base: &[u8], prefix: &str, sizes: &[(&str, u32)]) {
    same("good", base, None);
    for &(suffix, value) in sizes {
        let key = format!("{prefix}.{suffix}");
        same(&key, &set(base, &key, MetaValue::U32(value)), Some(&key));
    }
    same(
        "missing tensor",
        &without(base, "blk.0.ffn_up.weight"),
        Some("missing tensor"),
    );
    same(
        "tensor shape",
        &misshapen(base, "output_norm.weight"),
        Some("bad tensor shape"),
    );
    same(
        "norm type",
        &halved_type(base, "output_norm.weight"),
        Some("tensor type not supported by this engine"),
    );
}

#[test]
fn llama() {
    let base = synthetic_model();
    common(
        &base,
        "llama",
        &[
            ("context_length", (1 << 24) + 1),
            ("embedding_length", (1 << 16) + 1),
            ("feed_forward_length", (1 << 18) + 1),
            ("attention.head_count", 1025),
            ("attention.head_count_kv", 1025),
        ],
    );
    same(
        "no layers",
        &set(&base, "llama.block_count", MetaValue::U32(0)),
        Some("zero dimension"),
    );

    let scaling = "llama.rope.scaling.type";
    let not_computed =
        "llama.rope.scaling.type is not computed (only none, or linear with factor 1)";
    for name in ["yarn", "llama3"] {
        same(
            name,
            &set(&base, scaling, MetaValue::Str(name)),
            Some(not_computed),
        );
    }
    for name in ["none", "linear"] {
        same(name, &set(&base, scaling, MetaValue::Str(name)), None);
    }
    for key in ["llama.rope.scaling.factor", "llama.rope.scale_linear"] {
        same(key, &set(&base, key, MetaValue::F32(1.0)), None);
        same(
            key,
            &set(&base, key, MetaValue::F32(0.5)),
            Some("llama.rope.scaling.factor other than 1 is not computed"),
        );
    }
    for key in ["llama.attention.key_length", "llama.attention.value_length"] {
        same(key, &set(&base, key, MetaValue::U32(4)), None);
        same(
            key,
            &set(&base, key, MetaValue::U32(8)),
            Some("llama.attention.key_length or value_length differs from embedding_length / head_count"),
        );
    }
    let window = "llama.attention.sliding_window";
    same("window 0", &set(&base, window, MetaValue::U32(0)), None);
    same(
        "window",
        &set(&base, window, MetaValue::U32(16)),
        Some("llama.attention.sliding_window is not computed"),
    );
    same(
        "window pattern",
        &set(
            &base,
            "llama.attention.sliding_window_pattern",
            MetaValue::Bool(true),
        ),
        Some("llama.attention.sliding_window_pattern is not computed"),
    );
}

#[test]
fn granitemoe_refuses_what_is_not_computed() {
    let base = synthetic_granite();
    let string = |v| MetaValue::Str(v);
    let key = "granitemoe.rope.scaling.type";
    for kind in ["none", "linear"] {
        same(kind, &set(&base, key, string(kind)), None);
    }
    same(
        "yarn",
        &set(&base, key, string("yarn")),
        Some("granitemoe.rope.scaling.type is not computed (only none, or linear with factor 1)"),
    );
    for suffix in ["rope.scaling.factor", "rope.scale_linear"] {
        let key = format!("granitemoe.{suffix}");
        same(&key, &set(&base, &key, MetaValue::F32(1.0)), None);
        same(
            &key,
            &set(&base, &key, MetaValue::F32(4.0)),
            Some("granitemoe.rope.scaling.factor other than 1 is not computed"),
        );
    }
    let key = "granitemoe.attention.sliding_window";
    same("no window", &set(&base, key, MetaValue::U32(0)), None);
    same(
        "window",
        &set(&base, key, MetaValue::U32(256)),
        Some("granitemoe.attention.sliding_window is not computed"),
    );
    same(
        "window pattern",
        &set(
            &base,
            "granitemoe.attention.sliding_window_pattern",
            MetaValue::U32(1),
        ),
        Some("granitemoe.attention.sliding_window_pattern is not computed"),
    );
}

#[test]
fn granitemoe() {
    let base = synthetic_granite();
    common_granite(&base);
    same(
        "experts",
        &set(&base, "granitemoe.expert_count", MetaValue::U32(1025)),
        Some("granitemoe.expert_count"),
    );
    same(
        "expert stack",
        &without(&base, "blk.1.ffn_up_exps.weight"),
        Some("missing tensor"),
    );
    same(
        "shared expert without tensors",
        &set(
            &base,
            "granitemoe.expert_shared_feed_forward_length",
            MetaValue::U32(32),
        ),
        Some("missing tensor"),
    );
}

fn common_granite(base: &[u8]) {
    same("good", base, None);
    for (suffix, value) in [
        ("context_length", (1 << 24) + 1),
        ("embedding_length", (1 << 16) + 1),
        ("feed_forward_length", (1 << 18) + 1),
        ("expert_shared_feed_forward_length", (1 << 18) + 1),
        ("attention.head_count", 1025),
        ("attention.head_count_kv", 1025),
    ] {
        let key = format!("granitemoe.{suffix}");
        same(&key, &set(base, &key, MetaValue::U32(value)), Some(&key));
    }
    same(
        "tensor shape",
        &misshapen(base, "output_norm.weight"),
        Some("bad tensor shape"),
    );
    same(
        "norm type",
        &halved_type(base, "output_norm.weight"),
        Some("tensor type not supported by this engine"),
    );
}

#[test]
fn qwen35() {
    for mtp in [false, true] {
        let base = synthetic_qwen35(mtp);
        same("good", &base, None);
        same(
            "layers",
            &set(&base, "qwen35.block_count", MetaValue::U32(5000)),
            Some("qwen35.block_count"),
        );
        same(
            "missing tensor",
            &without(&base, "blk.0.ffn_up.weight"),
            Some("missing tensor"),
        );
        same(
            "norm type",
            &halved_type(&base, "output_norm.weight"),
            Some("tensor type not supported by this engine"),
        );
    }
}

#[test]
fn lfm3() {
    let base = synthetic_lfm3();
    common(
        &base,
        "lfm3",
        &[
            ("context_length", (1 << 24) + 1),
            ("attention.sliding_window", (1 << 24) + 1),
            ("attention.key_length", 514),
        ],
    );
}

#[test]
fn another_architecture() {
    let base = set(
        &synthetic_model(),
        "general.architecture",
        MetaValue::Str("mamba"),
    );
    same("mamba", &base, Some("unsupported architecture"));
}
