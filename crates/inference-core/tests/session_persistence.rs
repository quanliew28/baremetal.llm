//! Saved and restored sessions continue bit for bit, on real models. Release
//! builds only; missing models are skipped by name.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use backend_aarch64::Aarch64;
use context_memory::build::build;
use context_memory::config::{ContextConfig, ContextPreset, StorageBackend};
use context_memory::page::{FilePageStore, PageIdentity, PageStore};
use context_memory::session::{Consent, KeptPageStore, PageHold, SessionVault};
use context_memory::ContextError;
use inference_core::managed_session::{Extras, SessionKey};
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

const SMOLLM: &str = "smollm2-135m-instruct-q4_0.gguf";
const QWEN: &str = "qwen3.5-0.8b-q4_0.gguf";
const LFM3: &str = "lfm3/LFM3-Omni-2B-Q4_0.gguf";

const PRESETS: [ContextPreset; 3] = [
    ContextPreset::SlidingWindow,
    ContextPreset::HorizonKv,
    ContextPreset::Hybrid,
];

/// Files in memory that several handles see, as on one medium.
#[derive(Clone, Default)]
struct MemFs(Arc<Mutex<BTreeMap<String, Vec<u8>>>>);

impl FileStore for MemFs {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: false,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        let prefix = format!("{dir}/");
        let mut out: BTreeMap<String, DirEntry> = BTreeMap::new();
        for (path, data) in self.0.lock().unwrap().iter() {
            let Some(rest) = path.strip_prefix(&prefix) else {
                continue;
            };
            let (name, is_dir) = match rest.split_once('/') {
                Some((name, _)) => (name, true),
                None => (rest, false),
            };
            let size = if is_dir { 0 } else { data.len() as u64 };
            out.insert(
                name.into(),
                DirEntry {
                    name: name.into(),
                    size,
                    is_dir,
                },
            );
        }
        Ok(out.into_values().collect())
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        let files = self.0.lock().unwrap();
        Ok(files.get(path).ok_or(StorageError::NotFound)?.len() as u64)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let files = self.0.lock().unwrap();
        let data = files.get(path).ok_or(StorageError::NotFound)?;
        let from = (offset as usize).min(data.len());
        let n = buf.len().min(data.len() - from);
        buf[..n].copy_from_slice(&data[from..from + n]);
        Ok(n)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        self.0.lock().unwrap().insert(path.into(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        let old = self.0.lock().unwrap().remove(path);
        old.map(drop).ok_or(StorageError::NotFound)
    }

    fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
        Ok(())
    }
}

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

fn key() -> SessionKey {
    SessionKey {
        session: 7,
        model: [1; 32],
        tokenizer: [2; 32],
    }
}

/// Small enough that pages are evicted or merged within a short prompt.
fn config(preset: ContextPreset, window: u32) -> ContextConfig {
    let mut c = ContextConfig::preset(preset);
    c.params.requested_tokens = 2048;
    c.params.window = window;
    c.params.sinks = 4;
    c.params.page_tokens = 16;
    c.params.top_k_pages = 3;
    c.params.refresh_interval = 4;
    c.params.resident_budget = 1 << 30;
    c
}

fn open<'m, 'a>(
    model: &'m Model<'a>,
    c: &ContextConfig,
    store: Option<Box<dyn PageStore>>,
) -> Session<'m, 'a> {
    let spec = model.manager_spec(KvType::F16).unwrap();
    let id = PageIdentity {
        session: 7,
        model: 0x0101,
        sequence: 0,
        rope: 0,
    };
    let (context, _) = build(c, &model.context_geometry(0), spec, id, store).unwrap();
    let options = SessionOptions {
        context_len: 2048,
        max_bytes: u64::MAX,
        kv_type: KvType::F16,
    };
    Session::new_managed(model, options, 64, context).unwrap()
}

fn tokens(model: &Model<'_>, n: usize) -> Vec<u32> {
    let vocab = model.config.vocab_size as u32;
    (0..n as u32)
        .map(|i| (i * 397 + 11) % vocab.min(30_000))
        .collect()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// The greedy tokens and the bits of every step's logits.
fn greedy(s: &mut Session<'_, '_>, k: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let b = backend();
    let (mut out, mut bits) = (Vec::new(), Vec::new());
    for _ in 0..k {
        let t = argmax(s.logits());
        s.decode(t, &b, &InlinePool, &mut NoHook).unwrap();
        out.push(t);
        bits.push(s.logits().iter().map(|v| v.to_bits()).collect());
    }
    (out, bits)
}

fn save(s: &mut Session<'_, '_>, c: &ContextConfig, extras: Extras<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    s.save_to(&key(), c, extras, &mut |b| {
        out.extend_from_slice(b);
        Ok(())
    })
    .unwrap();
    out
}

/// Runs `n` tokens, then three times: save, go on `k` tokens, restore into a
/// new session, go on the same `k` tokens. The restored one carries on.
fn roundtrip(model: &Model<'_>, c: &ContextConfig, n: usize, k: usize) {
    let mut s = open(model, c, None);
    s.prefill(&tokens(model, n), &backend(), &InlinePool, &mut NoHook)
        .unwrap();
    for round in 0..3 {
        let history = [round, 5];
        let extras = Extras {
            sampler: b"rng",
            orbital: b"records",
            history: Some(&history),
        };
        let logits = s.logits().to_vec();
        let saved = save(&mut s, c, extras);
        let position = s.position();
        let want = greedy(&mut s, k);

        let mut t = open(model, c, None);
        let got = t.restore_from(&key(), c, &mut &saved[..]).unwrap();
        assert_eq!(got.sampler, b"rng");
        assert_eq!(got.orbital, b"records");
        assert_eq!(got.history.as_deref(), Some(&history[..]));
        assert_eq!(t.position(), position);
        assert!(logits
            .iter()
            .zip(t.logits())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let again = greedy(&mut t, k);
        assert_eq!(want.0, again.0, "{} round {round}", c.preset.name());
        assert!(
            want.1 == again.1,
            "{} round {round}: logits",
            c.preset.name()
        );
        let m = t.context_metrics().unwrap();
        println!(
            "{} round {round}: {} bytes, position {position}, {} pages, {} dropped",
            c.preset.name(),
            saved.len(),
            m.pages_held,
            m.dropped_tokens
        );
        s = t;
    }
}

fn all_presets(name: &str, window: u32, n: usize, k: usize) {
    with_model(name, |model| {
        for preset in PRESETS {
            roundtrip(model, &config(preset, window), n, k);
        }
    });
}

#[test]
fn smollm_continues_bit_for_bit() {
    all_presets(SMOLLM, 96, 400, 40);
}

#[test]
fn qwen35_continues_bit_for_bit() {
    all_presets(QWEN, 96, 300, 24);
}

/// The window cannot be shorter than the model's own, so the prompt is only
/// long enough to leave it.
fn lfm3_mode(preset: ContextPreset) {
    with_model(LFM3, |model| {
        let own = model.context_geometry(0).sliding_window.unwrap();
        println!("sliding layers of this model read {own} tokens");
        roundtrip(model, &config(preset, own), own as usize + 80, 4);
    });
}

#[test]
fn lfm3_sliding_continues_bit_for_bit() {
    lfm3_mode(PRESETS[0]);
}

#[test]
fn lfm3_horizon_continues_bit_for_bit() {
    lfm3_mode(PRESETS[1]);
}

#[test]
fn lfm3_hybrid_continues_bit_for_bit() {
    lfm3_mode(PRESETS[2]);
}

/// Read-ahead holds pages in flight when the session is saved.
#[test]
fn read_ahead_continues_bit_for_bit() {
    with_model(SMOLLM, |model| {
        for preset in [ContextPreset::HorizonKv, ContextPreset::Hybrid] {
            let mut c = config(preset, 96);
            c.params.prefetch_depth = 6;
            c.params.refresh_interval = 8;
            roundtrip(model, &c, 403, 40);
        }
    });
}

/// A quota that makes pages go, so that the saved state has a page table that
/// does not start at zero.
#[test]
fn evicted_pages_continue_bit_for_bit() {
    with_model(SMOLLM, |model| {
        for preset in [ContextPreset::HorizonKv, ContextPreset::Hybrid] {
            let mut c = config(preset, 96);
            c.params.cold_budget = 1 << 20;
            c.params.resident_budget = 12 << 20;
            roundtrip(model, &c, 600, 40);
        }
    });
}

fn file_session<'m, 'a>(
    model: &'m Model<'a>,
    c: &ContextConfig,
    fs: &MemFs,
    dir: &str,
    hold: &PageHold,
) -> Session<'m, 'a> {
    let pages = FilePageStore::new(fs.clone(), dir, 1 << 30).unwrap();
    let kept = KeptPageStore::new(Box::new(pages), hold.clone());
    open(model, c, Some(Box::new(kept)))
}

#[test]
fn pages_in_files_and_a_vault() {
    with_model(SMOLLM, |model| {
        let mut c = config(ContextPreset::Hybrid, 96);
        c.storage = StorageBackend::File;
        let fs = MemFs::default();
        let consent = Consent::from_user_choice(true).unwrap();
        let mut vault = SessionVault::open(fs.clone(), "vault", 1 << 30, consent).unwrap();
        let dir = vault.page_dir(7).unwrap();
        let hold = PageHold::default();
        let mut s = file_session(model, &c, &fs, &dir, &hold);
        s.prefill(&tokens(model, 400), &backend(), &InlinePool, &mut NoHook)
            .unwrap();

        // Without a hold nothing keeps the pages.
        assert!(matches!(
            s.save_session(&mut vault, &key(), &c, Extras::default(), None),
            Err(ContextError::Invalid(_))
        ));
        let first = s
            .save_session(&mut vault, &key(), &c, Extras::default(), Some(&hold))
            .unwrap();
        let want = greedy(&mut s, 24);
        for _ in 0..3 {
            let hold = PageHold::default();
            let mut t = file_session(model, &c, &fs, &dir, &hold);
            let got = t.load_session(&mut vault, &key(), &c, Some(&hold)).unwrap();
            assert_eq!(got.generation, first.generation);
            assert!(want == greedy(&mut t, 24));
        }

        // A reset takes no page the checkpoint needs.
        s.reset();
        s.load_session(&mut vault, &key(), &c, Some(&hold)).unwrap();
        assert!(want == greedy(&mut s, 24));

        // A second generation, damaged: the first one is restored.
        let second = s
            .save_session(&mut vault, &key(), &c, Extras::default(), Some(&hold))
            .unwrap();
        assert_eq!(second.generation, first.generation + 1);
        for (path, data) in fs.0.lock().unwrap().iter_mut() {
            if path.ends_with("b-00000.part") {
                data.truncate(data.len() / 2);
            }
        }
        let got = s.load_session(&mut vault, &key(), &c, Some(&hold)).unwrap();
        assert_eq!(got.generation, first.generation);
        assert!(want == greedy(&mut s, 24));

        vault.delete(7).unwrap();
        assert!(fs.0.lock().unwrap().is_empty());
    });
}

/// Anything that does not fit, or is damaged, is named and leaves the session
/// empty.
#[test]
fn what_does_not_fit_is_refused_and_leaves_nothing() {
    with_model(SMOLLM, |model| {
        let c = config(ContextPreset::Hybrid, 96);
        let mut s = open(model, &c, None);
        s.prefill(&tokens(model, 300), &backend(), &InlinePool, &mut NoHook)
            .unwrap();
        let saved = save(&mut s, &c, Extras::default());
        let mut t = open(model, &c, None);
        let mut refused = |key: &SessionKey, c: &ContextConfig, bytes: &[u8]| {
            t.prefill(&[1, 2, 3], &backend(), &InlinePool, &mut NoHook)
                .unwrap();
            let e = t.restore_from(key, c, &mut &bytes[..]).unwrap_err();
            assert_eq!(t.position(), 0, "{e}");
            assert_eq!(t.context_metrics().unwrap().logical_tokens, 0);
            e
        };
        let other = |f: fn(&mut SessionKey)| {
            let mut k = key();
            f(&mut k);
            k
        };
        for (k, what) in [
            (other(|k| k.session = 8), "another session"),
            (other(|k| k.model[31] = 0), "another model"),
            (other(|k| k.tokenizer[0] = 0), "another tokenizer"),
        ] {
            assert_eq!(refused(&k, &c, &saved), ContextError::Mismatch(what));
        }
        let mut wider = c;
        wider.params.top_k_pages += 1;
        assert_eq!(
            refused(&key(), &wider, &saved),
            ContextError::Mismatch("another configuration")
        );
        let mut version = saved.clone();
        version[8] = 9;
        assert!(matches!(
            refused(&key(), &c, &version),
            ContextError::Mismatch(_)
        ));
        for i in 0..64 {
            let at = i * (saved.len() - 1) / 63;
            let mut bad = saved.clone();
            bad[at] ^= 0x40;
            refused(&key(), &c, &bad);
            refused(&key(), &c, &saved[..at]);
        }
        // And the whole one still fits.
        t.restore_from(&key(), &c, &mut &saved[..]).unwrap();
        assert_eq!(t.position(), 300);
    });
}
