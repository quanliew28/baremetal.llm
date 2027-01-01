//! Sessions on managed context memory against the full KV cache, on the real
//! models of every architecture. Release builds only; missing models are
//! skipped by name.

use std::path::PathBuf;

use backend_aarch64::Aarch64;
use context_memory::build::build;
use context_memory::config::{ContextConfig, ContextPreset, KvPrecision, RetrievalPolicy};
use context_memory::manager::{Hot, ManagedContext};
use context_memory::page::PageIdentity;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions, PROMPT_END};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};

const MODELS: [&str; 4] = [
    "smollm2-135m-f16.gguf",
    "smollm2-135m-instruct-q4_0.gguf",
    "qwen3.5-0.8b-q4_0.gguf",
    "lfm3/LFM3-Omni-2B-Q4_0.gguf",
];

fn backend() -> Aarch64 {
    Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    })
}

fn with_model(name: &str, f: impl FnOnce(&Model<'_>)) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name);
    if cfg!(debug_assertions) || !path.exists() {
        println!("SKIPPED: {name}");
        return;
    }
    let bytes = std::fs::read(path).unwrap();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    f(&Model::load(&gguf).unwrap());
}

fn options(context_len: usize, kv_type: KvType) -> SessionOptions {
    SessionOptions {
        context_len,
        max_bytes: u64::MAX,
        kv_type,
    }
}

fn managed<'m, 'a>(model: &'m Model<'a>, hot: Hot, kv: KvType, batch: usize) -> Session<'m, 'a> {
    let context = ManagedContext::new(model.manager_spec(kv).unwrap(), hot).unwrap();
    Session::new_managed(model, options(1 << 24, kv), batch, context).unwrap()
}

fn tokens(model: &Model<'_>, n: usize) -> Vec<u32> {
    let vocab = model.config.vocab_size as u32;
    (0..n as u32)
        .map(|i| (i * 397 + 11) % vocab.min(30_000))
        .collect()
}

fn run(s: &mut Session<'_, '_>, tokens: &[u32], decode_last: usize) -> Vec<Vec<f32>> {
    let b = backend();
    let (first, rest) = tokens.split_at(tokens.len() - decode_last);
    let mut out = Vec::new();
    if !first.is_empty() {
        s.prefill(first, &b, &InlinePool, &mut NoHook).unwrap();
        out.push(s.logits().to_vec());
    }
    for &t in rest {
        s.decode(t, &b, &InlinePool, &mut NoHook).unwrap();
        out.push(s.logits().to_vec());
    }
    out
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn dense(window: usize) -> Hot {
    Hot {
        sinks: 0,
        window,
        step: 1,
        dense: true,
    }
}

/// Everything kept: only the rounding of the sums differs from the full cache.
/// Weights in f16 show that plainly. Quantized models round activations to 8
/// bits, which makes much of any rounding: the scalar and the NEON backend
/// already differ by 0.46 on the q4_0 model with the same full cache.
#[test]
fn a_dense_window_equals_the_full_cache() {
    for name in MODELS {
        with_model(name, |model| {
            let toks = tokens(model, 300);
            let full = |kv| {
                let mut s = Session::new_with_prefill_batch(model, options(320, kv), 64).unwrap();
                run(&mut s, &toks, 6)
            };
            let exact = full(KvType::F32);
            for kv in [KvType::F32, KvType::F16, KvType::Q8_0] {
                let got = run(&mut managed(model, dense(320), kv, 64), &toks, 6);
                let (own, old) = (worst(&exact, &got), worst(&exact, &full(kv)));
                println!("{name} {kv:?}: managed {own}, full cache {old} from the F32 cache");
                if name.contains("f16") {
                    assert!(own <= 1e-3 + 1.5 * old, "{name} {kv:?}");
                } else {
                    assert!(own < 2.0, "{name} {kv:?}: {own}");
                }
            }
        });
    }
}

const EXACT: &str = "smollm2-135m-f16.gguf";

fn configured<'m, 'a>(model: &'m Model<'a>, c: &ContextConfig) -> Session<'m, 'a> {
    let spec = model.manager_spec(KvType::F32).unwrap();
    let id = PageIdentity {
        session: 1,
        model: 2,
        sequence: 0,
        rope: 0,
    };
    let g = model.context_geometry(0);
    let (context, _) = build(c, &g, spec, id, None).unwrap();
    Session::new_managed(model, options(1 << 24, KvType::F32), 64, context).unwrap()
}

fn small(preset: ContextPreset) -> ContextConfig {
    let mut c = ContextConfig::preset(preset);
    c.params.requested_tokens = 2048;
    c.params.window = 192;
    c.params.sinks = 4;
    c.params.page_tokens = 32;
    c
}

fn full_logits(model: &Model<'_>, toks: &[u32], decode: usize) -> Vec<Vec<f32>> {
    let mut s = Session::new_with_prefill_batch(model, options(2048, KvType::F32), 64).unwrap();
    run(&mut s, toks, decode)
}

/// Unquantized pages, all of them read, a few frames at a time or at once.
#[test]
fn reading_every_page_equals_the_full_cache() {
    with_model(EXACT, |model| {
        let toks = tokens(model, 900);
        let want = full_logits(model, &toks, 3);
        for (policy, top_k) in [
            (RetrievalPolicy::All, 2),
            (RetrievalPolicy::TopK, 64),
            (RetrievalPolicy::Keys, 64),
        ] {
            let mut c = small(ContextPreset::PagedKv);
            (c.key, c.value) = (KvPrecision::F32, KvPrecision::F32);
            c.retrieval = policy;
            c.params.top_k_pages = top_k;
            c.params.refresh_interval = 1;
            c.params.resident_budget = 1 << 30;
            let mut s = configured(model, &c);
            let got = run(&mut s, &toks, 3);
            let m = s.context_metrics().unwrap();
            let diff = worst(&want, &got);
            println!(
                "{policy:?}: difference {diff}, {} pages, {m:?}",
                m.pages_held
            );
            assert!(m.pages_held > 15 && m.dropped_tokens == 0);
            assert!(diff < 2e-3, "{policy:?}: {diff}");
        }
    });
}

/// Every mode on every architecture, past what it holds: bounded, finite, no
/// page lost to an error, and the same result after a reset.
fn stays_within_its_budget(name: &str, presets: &[ContextPreset]) {
    with_model(name, |model| {
        // One thread: the larger models take a while even for this.
        let toks = tokens(model, if name.contains("smollm2") { 1100 } else { 480 });
        for &preset in presets {
            let mut c = small(preset);
            // LFM3 has layers that read 256 tokens back.
            c.params.window = if name.contains("LFM3") { 256 } else { 160 };
            c.params.requested_tokens = 1 << 20;
            c.params.top_k_pages = 4;
            c.params.prefetch_depth = 4;
            c.params.resident_budget = 40 << 20;
            let mut s = configured(model, &c);
            let first = run(&mut s, &toks, 20);
            let m = s.context_metrics().unwrap();
            println!(
                "{name} {}: {} bytes, {m:?}",
                preset.name(),
                m.resident_bytes()
            );
            assert!(
                m.resident_bytes() <= c.params.resident_budget,
                "{name} {preset:?}"
            );
            assert!(first.iter().flatten().all(|v| v.is_finite()));
            assert_eq!(m.page_errors, 0);
            s.reset();
            let again = run(&mut s, &toks, 20);
            assert_eq!(worst(&first, &again), 0.0, "{name} {preset:?}");
        }
    });
}

const SIMPLE: [ContextPreset; 2] = [ContextPreset::SlidingWindow, ContextPreset::HorizonKv];
const HYBRID: [ContextPreset; 1] = [ContextPreset::Hybrid];

#[test]
fn budget_llama_simple() {
    stays_within_its_budget(MODELS[1], &SIMPLE);
}

#[test]
fn budget_llama_hybrid() {
    stays_within_its_budget(MODELS[1], &HYBRID);
}

#[test]
fn budget_qwen35_simple() {
    stays_within_its_budget(MODELS[2], &SIMPLE);
}

#[test]
fn budget_qwen35_hybrid() {
    stays_within_its_budget(MODELS[2], &HYBRID);
}

#[test]
fn budget_lfm3_simple() {
    stays_within_its_budget(MODELS[3], &SIMPLE);
}

#[test]
fn budget_lfm3_hybrid() {
    stays_within_its_budget(MODELS[3], &HYBRID);
}

/// What left the window has no influence, what is in it has, however the
/// prompt was cut into chunks.
#[test]
fn a_sliding_window_forgets_exactly_what_left_it() {
    with_model(MODELS[0], |model| {
        let hot = Hot {
            sinks: 4,
            window: 96,
            step: 1,
            dense: false,
        };
        let base = tokens(model, 700);
        let layers = model.config.n_layers;
        assert!(layers > 1);
        let mut reference: Option<Vec<Vec<f32>>> = None;
        for batch in [16, 64, 128] {
            let mut s = managed(model, hot, KvType::F32, batch);
            let got = run(&mut s, &base, 3);
            let m = s.context_metrics().unwrap();
            assert_eq!(m.logical_tokens, 700);
            assert!(m.attention_slots < 4 + 96 + 128 + 1);
            assert!(m.dropped_tokens > 500);
            match &reference {
                None => reference = Some(got),
                Some(want) => assert!(worst(want, &got) < 0.02, "chunks of {batch}"),
            }
        }
    });
}

#[test]
fn going_back_and_on_again_changes_nothing() {
    with_model(MODELS[0], |model| {
        let toks = tokens(model, 400);
        let hot = Hot {
            sinks: 4,
            window: 128,
            step: 1,
            dense: false,
        };
        // Other chunks round differently in the last bit. Rows in int8 can tip
        // over a step by that, so they have no useful bound here.
        for (kv, bound) in [(KvType::F32, 1e-4), (KvType::F16, 0.01)] {
            let mut s = managed(model, hot, kv, 64);
            let want = run(&mut s, &toks, 1);
            assert!(s.truncate(390));
            run(&mut s, &tokens(model, 7), 1);
            assert!(s.truncate(390));
            let got = run(&mut s, &toks[390..], 1);
            assert!(worst(&want[want.len() - 1..], &got[got.len() - 1..]) < bound);
            assert!(!s.truncate(100), "those rows are gone");
            assert_eq!(s.position(), 400);
            s.reset();
            let again = run(&mut s, &toks, 1);
            assert_eq!(worst(&want, &again), 0.0);
        }
    });
}

/// Past the point where a table in single precision loses the angle.
#[test]
fn memory_stays_the_same_for_a_long_history() {
    with_model("stories260K-q8_0.gguf", |model| {
        let hot = Hot {
            sinks: 4,
            window: 64,
            step: 1,
            dense: false,
        };
        let mut s = managed(model, hot, KvType::F16, 128);
        let toks: Vec<u32> = tokens(model, 4096).iter().map(|t| t % 500 + 3).collect();
        let empty = s.memory();
        // The window grows with the first tokens, and never again.
        run(&mut s, &toks, 0);
        let before = s.memory();
        assert!(empty.kv_cache_bytes < before.kv_cache_bytes);
        for _ in 0..11 {
            run(&mut s, &toks, 0);
        }
        run(&mut s, &toks[..64], 8);
        assert!(s.logits().iter().all(|v| v.is_finite()));
        assert_eq!(s.position(), 12 * 4096 + 64);
        assert_eq!((before.kv_cache_bytes, before.scratch_bytes), {
            let m = s.memory();
            (m.kv_cache_bytes, m.scratch_bytes)
        });
    });
}

/// The window is allocated later, but the limit holds for all of it now.
#[test]
fn a_window_that_cannot_fit_is_refused_at_the_start() {
    with_model("stories260K-q8_0.gguf", |model| {
        let open = |max_bytes| {
            let opts = SessionOptions {
                context_len: 100_000,
                max_bytes,
                kv_type: KvType::F16,
            };
            let spec = model.manager_spec(KvType::F16).unwrap();
            let hot = inference_core::managed::sliding(4, 2048);
            let context = ManagedContext::new(spec, hot).unwrap();
            Session::new_managed(model, opts, 32, context)
        };
        let s = open(u64::MAX).unwrap();
        let empty = s.memory();
        let whole = empty.kv_cache_bytes
            + empty.scratch_bytes
            + s.managed().unwrap().bytes_to_come(100_000);
        assert!(whole > 2 * (empty.kv_cache_bytes + empty.scratch_bytes));
        assert!(open(whole).is_ok());
        assert!(matches!(
            open(whole - 1).err(),
            Some(inference_core::InferenceError::OutOfMemoryBudget { requested }) if requested == whole
        ));
    });
}

/// The end of a prompt reads every page, in one call or in parts; the steps of
/// the reply keep to the chosen pages.
#[test]
fn the_end_of_a_prompt_reads_every_page() {
    with_model(MODELS[1], |model| {
        let toks = tokens(model, 640);
        let (body, end) = toks.split_at(640 - PROMPT_END);
        let b = backend();
        let part = |s: &mut Session<'_, '_>, t: &[u32], last| {
            s.prefill_part(t, last, &b, &InlinePool, &mut NoHook)
                .unwrap()
        };
        // Both read every page of the body, so that only the end can differ.
        let after_body = |preset| {
            let mut c = small(preset);
            c.params.top_k_pages = 1;
            let mut s = configured(model, &c);
            for t in body.chunks(64) {
                s.set_prompt_rest(0);
                part(&mut s, t, false);
            }
            s
        };
        let mut every = after_body(ContextPreset::PagedKv);
        part(&mut every, end, true);
        assert!(every.context_metrics().unwrap().pages_held > 8);

        let mut whole = after_body(ContextPreset::HorizonKv);
        part(&mut whole, end, true);
        assert!(whole.logits() == every.logits());

        let (first, second) = end.split_at(64);
        for told in [true, false] {
            let mut s = after_body(ContextPreset::HorizonKv);
            if told {
                s.set_prompt_rest(second.len());
            }
            part(&mut s, first, false);
            part(&mut s, second, true);
            assert_eq!(s.logits() == every.logits(), told);
        }

        for s in [&mut every, &mut whole] {
            s.decode(5, &b, &InlinePool, &mut NoHook).unwrap();
        }
        assert!(whole.logits() != every.logits());
    });
}
