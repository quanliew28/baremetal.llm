//! The container, the vault under faults, the page hold, and a context saved
//! and restored without a model.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use backend_scalar::Scalar;
use context_memory::build::build;
use context_memory::config::{ArchKind, ContextConfig, ContextPreset, ModelGeometry};
use context_memory::manager::{ManagedContext, ManagerSpec, SlotSpec};
use context_memory::page::{PageIdentity, PageStore, RamPageStore};
use context_memory::rope::{PairLayout, RopeSpec};
use context_memory::session::{
    Consent, Container, KeptPageStore, PageHold, SessionVault, Source, Writer,
};
use context_memory::ContextError;
use platform_api::InlinePool;
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

/// Files in memory, failing from a chosen call on.
#[derive(Clone, Default)]
struct MemFs {
    files: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
    /// Calls left before every call fails.
    left: Option<Arc<Mutex<u64>>>,
}

impl MemFs {
    fn call(&self) -> Result<(), StorageError> {
        let Some(left) = &self.left else {
            return Ok(());
        };
        let mut left = left.lock().unwrap();
        if *left == 0 {
            return Err(StorageError::Device("injected"));
        }
        *left -= 1;
        Ok(())
    }

    /// The same files, with `calls` calls allowed.
    fn failing_after(&self, calls: u64) -> Self {
        Self {
            files: self.files.clone(),
            left: Some(Arc::new(Mutex::new(calls))),
        }
    }

    fn names(&self) -> Vec<String> {
        self.files.lock().unwrap().keys().cloned().collect()
    }
}

impl FileStore for MemFs {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: false,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.call()?;
        let prefix = format!("{dir}/");
        let mut out: BTreeMap<String, DirEntry> = BTreeMap::new();
        for (path, data) in self.files.lock().unwrap().iter() {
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
        self.call()?;
        let files = self.files.lock().unwrap();
        Ok(files.get(path).ok_or(StorageError::NotFound)?.len() as u64)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.call()?;
        let files = self.files.lock().unwrap();
        let data = files.get(path).ok_or(StorageError::NotFound)?;
        let from = (offset as usize).min(data.len());
        let n = buf.len().min(data.len() - from);
        buf[..n].copy_from_slice(&data[from..from + n]);
        Ok(n)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        self.call()?;
        self.files
            .lock()
            .unwrap()
            .insert(path.into(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        self.call()?;
        let old = self.files.lock().unwrap().remove(path);
        old.map(drop).ok_or(StorageError::NotFound)
    }

    fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
        self.call()
    }
}

fn consent() -> Consent {
    Consent::from_user_choice(true).unwrap()
}

fn vault(fs: &MemFs) -> SessionVault<MemFs> {
    SessionVault::open(fs.clone(), "v", 1 << 20, consent())
        .unwrap()
        .with_part_bytes(64)
        .unwrap()
}

fn save(v: &mut SessionVault<MemFs>, id: u64, data: &[u8]) -> Result<u32, ContextError> {
    let report = v.save(id, (0, 0), &mut |sink| {
        data.chunks(37).try_for_each(&mut *sink)
    })?;
    Ok(report.written)
}

fn newest(v: &mut SessionVault<MemFs>, id: u64) -> Option<Vec<u8>> {
    let g = v.generations(id).unwrap().first()?.clone();
    let mut out = vec![0; g.len() as usize];
    v.source(id, &g).unwrap().read(0, &mut out).unwrap();
    Some(out)
}

fn bytes(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i % 251) as u8 ^ seed).collect()
}

#[test]
fn nothing_is_opened_without_consent() {
    assert!(Consent::from_user_choice(false).is_none());
}

#[test]
fn a_save_cut_at_any_call_keeps_the_previous_generation() {
    for existing in 1..=2 {
        let mut calls = 0;
        loop {
            let fs = MemFs::default();
            let mut v = vault(&fs);
            let mut last = Vec::new();
            for i in 0..existing {
                last = bytes(300 + 70 * i, i as u8);
                save(&mut v, 3, &last).unwrap();
            }
            let next = bytes(250, 9);
            let failing = fs.failing_after(calls);
            let cut = SessionVault::open(failing, "v", 1 << 20, consent())
                .and_then(|v| v.with_part_bytes(64))
                .and_then(|mut v| save(&mut v, 3, &next));
            let got = newest(&mut vault(&fs), 3).unwrap();
            if cut.is_ok() {
                assert_eq!(got, next);
                break;
            }
            assert_eq!(got, last, "cut after {calls} calls");
            // And the next save works.
            save(&mut vault(&fs), 3, &next).unwrap();
            assert_eq!(newest(&mut vault(&fs), 3).unwrap(), next);
            calls += 1;
        }
        assert!(calls > 10, "{calls}");
    }
}

#[test]
fn a_truncated_or_changed_file_falls_back() {
    let fs = MemFs::default();
    let mut v = vault(&fs);
    let (old, new) = (bytes(200, 1), bytes(200, 2));
    save(&mut v, 3, &old).unwrap();
    save(&mut v, 3, &new).unwrap();
    let newer: Vec<String> = fs
        .names()
        .into_iter()
        .filter(|n| n.contains("/b"))
        .collect();
    assert!(newer.len() > 2);
    for name in newer {
        let whole = fs.files.lock().unwrap()[&name].clone();
        for len in [0, whole.len() / 2, whole.len() - 1] {
            fs.files
                .lock()
                .unwrap()
                .insert(name.clone(), whole[..len].to_vec());
            assert_eq!(newest(&mut v, 3).unwrap(), old, "{name} cut to {len}");
        }
        let mut changed = whole.clone();
        changed[whole.len() / 2] ^= 1;
        fs.files.lock().unwrap().insert(name.clone(), changed);
        assert_eq!(newest(&mut v, 3).unwrap(), old, "{name} changed");
        fs.files.lock().unwrap().insert(name, whole);
    }
    assert_eq!(newest(&mut v, 3).unwrap(), new);
}

#[test]
fn unchanged_parts_are_not_written_again() {
    let fs = MemFs::default();
    let mut v = vault(&fs);
    let mut data = bytes(640, 0);
    assert_eq!(save(&mut v, 1, &data).unwrap(), 10);
    assert_eq!(save(&mut v, 1, &data).unwrap(), 10, "the other slot");
    assert_eq!(save(&mut v, 1, &data).unwrap(), 0);
    data[100] ^= 1;
    assert_eq!(save(&mut v, 1, &data).unwrap(), 1);
    data.truncate(100);
    save(&mut v, 1, &data).unwrap();
    assert_eq!(newest(&mut v, 1).unwrap(), data);
}

#[test]
fn quota_delete_and_list() {
    let fs = MemFs::default();
    let mut v = vault(&fs);
    save(&mut v, 1, &bytes(400, 1)).unwrap();
    save(&mut v, 2, &bytes(100, 2)).unwrap();
    let mut pages = fs.clone();
    pages
        .write_atomic(
            &format!("{}/p{:016x}.kv", v.page_dir(1).unwrap(), 0),
            b"page",
        )
        .unwrap();
    pages
        .write_atomic("v/s0000000000000001/note", b"x")
        .unwrap();
    let listed = v.list().unwrap();
    assert_eq!(listed.len(), 2);
    assert!(listed[0].bytes > 400 && listed[1].bytes > 100);

    let used = v.used().unwrap();
    let mut tight = SessionVault::open(fs.clone(), "v", used + 100, consent())
        .unwrap()
        .with_part_bytes(64)
        .unwrap();
    assert_eq!(
        save(&mut tight, 2, &bytes(4000, 3)),
        Err(ContextError::Storage(StorageError::QuotaExceeded))
    );
    assert_eq!(newest(&mut tight, 2).unwrap(), bytes(100, 2));
    assert!(tight.used().unwrap() <= used + 100);

    v.delete(1).unwrap();
    // Only what was not the session's own stays.
    assert!(fs
        .names()
        .iter()
        .all(|n| { !n.starts_with("v/s0000000000000001") || n.ends_with("/note") }));
    assert_eq!(v.list().unwrap().len(), 1);
    assert_eq!(newest(&mut v, 2).unwrap(), bytes(100, 2));
}

#[test]
fn a_damaged_container_is_named_and_never_panics() {
    let mut out = Vec::new();
    let mut sink = |b: &[u8]| {
        out.extend_from_slice(b);
        Ok(())
    };
    let mut w = Writer::new(&mut sink).unwrap();
    for (tag, len) in [(*b"HEAD", 40u64), (*b"WIND", 5000)] {
        w.begin(tag, len).unwrap();
        w.put(&bytes(len as usize, 4)).unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
    assert!(Container::open(&mut &out[..]).is_ok());
    for at in 0..out.len() {
        let mut bad = out.clone();
        bad[at] ^= 0x10;
        assert!(Container::open(&mut &bad[..]).is_err(), "byte {at}");
        assert!(Container::open(&mut &out[..at]).is_err(), "length {at}");
    }
}

#[test]
fn held_pages_stay_until_released() {
    let hold = PageHold::default();
    let mut store = KeptPageStore::new(Box::new(RamPageStore::new(300)), hold.clone());
    let mut buf = [0; 100];
    for page in 0..3 {
        store.put_extent(page, &[page as u8; 100]).unwrap();
    }
    hold.set([(0, 2), (0, 0)]);
    store.remove(0).unwrap();
    store.read(0, 0, &mut buf).unwrap();
    // It still counts against the quota.
    assert!(store.put_extent(3, &[3; 100]).is_err());
    assert!(store.put_extent(1, &[9; 100]).is_err(), "other contents");
    // The kept page must not be taken for the one that was refused.
    assert!(store.read(1, 0, &mut buf).is_err());
    store.put_extent(1, &[1; 100]).unwrap();
    store.clear().unwrap();
    store.read(1, 0, &mut buf).unwrap();
    assert_eq!(buf, [1; 100]);
    assert!(store.read(2, 0, &mut buf).is_err());

    hold.set([(0, 0), (0, 0)]);
    store.flush().unwrap();
    assert_eq!(store.stats().bytes_held, 0);
}

// ------------------------------------------------------- a context, no model

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const DIM: usize = 16;
const SLOTS: usize = 3;

fn spec() -> ManagerSpec {
    ManagerSpec {
        heads: HEADS,
        kv_heads: KV_HEADS,
        head_dim: DIM,
        slots: vec![
            SlotSpec {
                window: None,
                rope: 0
            };
            SLOTS
        ],
        ropes: vec![RopeSpec::geometric(PairLayout::Interleaved, DIM, 0.3, &[]).unwrap()],
        native_context: 4096,
        window_key: compute::kv::KvCodec::F16,
        window_value: compute::kv::KvCodec::F16,
    }
}

fn geometry() -> ModelGeometry {
    ModelGeometry {
        arch: ArchKind::Llama,
        attn_layers: SLOTS as u32,
        heads: HEADS as u32,
        kv_heads: KV_HEADS as u32,
        head_dim: DIM as u32,
        rope_dims: DIM as u32,
        native_context: 4096,
        recurrent_bytes: 0,
        sliding_window: None,
        weights_bytes: 0,
        paged_weights: false,
    }
}

fn config(preset: ContextPreset) -> ContextConfig {
    let mut c = ContextConfig::preset(preset);
    c.params.requested_tokens = 4096;
    c.params.window = 40;
    c.params.sinks = 4;
    c.params.page_tokens = 16;
    c.params.top_k_pages = 3;
    c.params.refresh_interval = 4;
    c.params.resident_budget = 1 << 30;
    c
}

fn context(c: &ContextConfig, quota: Option<u64>) -> ManagedContext {
    let id = PageIdentity {
        session: 1,
        model: 2,
        sequence: 0,
        rope: 0,
    };
    let store = quota.map(|q| Box::new(RamPageStore::new(q)) as Box<dyn PageStore>);
    build(c, &geometry(), spec(), id, store).unwrap().0
}

/// Numbers that depend only on where they are used.
fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

/// Runs chunks of `size` up to `to` tokens; returns the bits of every output.
fn run(m: &mut ManagedContext, to: usize, size: usize) -> Vec<u32> {
    let mut out = Vec::new();
    while m.len() < to {
        let base = m.len();
        // The first chunk covers the sinks: shorter ones underflow a count of
        // rows in debug builds (`ManagedContext::attend`).
        let size = if base == 0 { size.max(8) } else { size };
        let count = size.min(to - base);
        let ids: Vec<u32> = (base..base + count).map(|t| t as u32 % 11).collect();
        m.begin(base, &ids).unwrap();
        for slot in 0..SLOTS {
            let seed = (base * SLOTS + slot) as u64;
            let n = count * KV_HEADS * DIM;
            let (k, v) = (noise(seed * 3 + 1, n), noise(seed * 3 + 2, n));
            m.store(slot, base, count, &k, &v).unwrap();
            let mut q = noise(seed * 3, count * HEADS * DIM);
            m.attend(slot, base, count, 0.25, &mut q, &Scalar, &InlinePool)
                .unwrap();
            out.extend(q.iter().map(|v| v.to_bits()));
        }
        m.commit();
    }
    out
}

fn export(m: &mut ManagedContext) -> Vec<u8> {
    let mut out = Vec::new();
    let mut sink = |b: &[u8]| {
        out.extend_from_slice(b);
        Ok(())
    };
    let mut w = Writer::new(&mut sink).unwrap();
    m.export_state(&mut w).unwrap();
    w.finish().unwrap();
    out
}

fn import(m: &mut ManagedContext, saved: &[u8]) -> Result<(), ContextError> {
    let mut src = saved;
    let c = Container::open(&mut src)?;
    m.import_state(&c, &mut src)
}

fn roundtrip(c: &ContextConfig, quota: Option<u64>, size: usize) {
    let name = c.preset.name();
    let mut a = context(c, quota);
    run(&mut a, 205, size);
    for round in 0..3 {
        let saved = export(&mut a);
        let mut b = context(c, quota);
        // Something else was here before.
        run(&mut b, 90, 7);
        import(&mut b, &saved).unwrap();
        assert_eq!(b.len(), a.len());
        let to = a.len() + 33;
        assert!(
            run(&mut a, to, size) == run(&mut b, to, size),
            "{name} {round}"
        );
        let (x, y) = (a.metrics(), b.metrics());
        assert_eq!(
            (x.pages_held, x.dropped_tokens, x.exact_tokens),
            (y.pages_held, y.dropped_tokens, y.exact_tokens),
            "{name} {round}"
        );
        a = b;
    }
}

const PRESETS: [ContextPreset; 4] = [
    ContextPreset::SlidingWindow,
    ContextPreset::PagedKv,
    ContextPreset::HorizonKv,
    ContextPreset::Hybrid,
];

#[test]
fn a_restored_context_continues_bit_for_bit() {
    for preset in PRESETS {
        for size in [1, 24] {
            roundtrip(&config(preset), None, size);
        }
    }
}

#[test]
fn also_with_pages_evicted_and_read_ahead() {
    for preset in [ContextPreset::HorizonKv, ContextPreset::Hybrid] {
        let mut c = config(preset);
        // Fewer extents than the run seals.
        roundtrip(&c, Some(6 * 3 * 2200), 1);
        c.params.prefetch_depth = 5;
        c.params.refresh_interval = 8;
        roundtrip(&c, None, 1);
    }
}

/// The quota above does make pages go.
#[test]
fn the_quota_used_above_evicts() {
    let mut m = context(&config(ContextPreset::HorizonKv), Some(6 * 3 * 2200));
    run(&mut m, 304, 8);
    let got = m.metrics();
    // 18 pages were sealed.
    assert!(got.pages_held < 18 && got.dropped_tokens > 0, "{got:?}");
}

#[test]
fn going_back_works_as_before_the_save() {
    let c = config(ContextPreset::SlidingWindow);
    let mut a = context(&c, None);
    run(&mut a, 300, 1);
    assert!(a.truncate(296));
    let saved = export(&mut a);
    let mut b = context(&c, None);
    import(&mut b, &saved).unwrap();
    for len in [100, 250, 270, 296] {
        assert_eq!(a.truncate(len), b.truncate(len), "{len}");
        assert_eq!(a.len(), b.len());
    }
    let to = a.len() + 20;
    assert!(run(&mut a, to, 1) == run(&mut b, to, 1));
}

#[test]
fn another_shape_is_refused_and_damage_never_panics() {
    let c = config(ContextPreset::Hybrid);
    let mut a = context(&c, None);
    run(&mut a, 150, 16);
    let saved = export(&mut a);
    let mut other = config(ContextPreset::Hybrid);
    other.params.window = 48;
    assert!(matches!(
        import(&mut context(&other, None), &saved),
        Err(ContextError::Mismatch(_))
    ));
    let sliding = config(ContextPreset::SlidingWindow);
    let tiers = import(&mut context(&sliding, None), &saved);
    assert!(matches!(tiers, Err(ContextError::Mismatch(_))), "{tiers:?}");
    let mut b = context(&c, None);
    for at in (0..saved.len()).step_by(61) {
        let mut bad = saved.clone();
        bad[at] = bad[at].wrapping_add(1);
        assert!(import(&mut b, &bad).is_err());
        assert!(import(&mut b, &saved[..at]).is_err());
    }
}
