//! Page format, page stores and frames, with a file store that fails on
//! request.

use std::collections::BTreeMap;

use compute::kv::KvCodec;
use context_memory::page::*;
use context_memory::ContextError;
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

#[derive(Debug, Default)]
struct MemFs {
    files: BTreeMap<String, Vec<u8>>,
    calls: u64,
    /// Every `fail_every`-th call fails.
    fail_every: u64,
    /// Longest read answered at once; 0 = no limit.
    short: usize,
    full: bool,
    /// A failing write still replaces the file.
    fail_after_write: bool,
}

impl MemFs {
    fn call(&mut self) -> Result<(), StorageError> {
        self.calls += 1;
        if self.fail_every != 0 && self.calls.is_multiple_of(self.fail_every) {
            return Err(StorageError::Device("injected"));
        }
        Ok(())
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
        Ok(self
            .files
            .iter()
            .filter_map(|(p, d)| {
                let name = p.strip_prefix(&prefix)?;
                (!name.contains('/')).then(|| DirEntry {
                    name: name.into(),
                    size: d.len() as u64,
                    is_dir: false,
                })
            })
            .collect())
    }
    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.call()?;
        self.files
            .get(path)
            .map(|d| d.len() as u64)
            .ok_or(StorageError::NotFound)
    }
    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.call()?;
        let d = self.files.get(path).ok_or(StorageError::NotFound)?;
        let at = (offset as usize).min(d.len());
        let mut n = buf.len().min(d.len() - at);
        if self.short != 0 {
            n = n.min(self.short);
        }
        buf[..n].copy_from_slice(&d[at..at + n]);
        Ok(n)
    }
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        let failed = self.call();
        if self.full {
            return Err(StorageError::QuotaExceeded);
        }
        if failed.is_ok() || self.fail_after_write {
            self.files.insert(path.into(), data.to_vec());
        }
        failed
    }
    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        self.call()?;
        self.files
            .remove(path)
            .map(|_| ())
            .ok_or(StorageError::NotFound)
    }
    fn create_dir_all(&mut self, _dir: &str) -> Result<(), StorageError> {
        self.call()
    }
}

const ID: PageIdentity = PageIdentity {
    session: 0x1122_3344_5566_7788,
    model: 99,
    sequence: 3,
    rope: 7,
};

fn layout() -> PageLayout {
    PageLayout {
        slots: 2,
        kv_heads: 2,
        head_dim: 16,
        page_tokens: 16,
        key: KvCodec::Q8 { group: 8 },
        value: KvCodec::Q4 { group: 8 },
    }
}

fn page(l: &PageLayout, slot: u16, n: u64, valid: u16) -> Vec<u8> {
    let mut b = vec![0u8; l.page_bytes()];
    for (i, v) in b.iter_mut().enumerate().skip(PAGE_HEADER_BYTES) {
        *v = (i as u64 * 7 + n * 13 + u64::from(slot)) as u8;
    }
    seal_page(l, &ID, slot, n, 16 + n * 16, valid, &mut b);
    b
}

fn extent(l: &PageLayout, n: u64) -> Vec<u8> {
    (0..l.slots).flat_map(|s| page(l, s, n, 16)).collect()
}

#[test]
fn layout_ranges_cover_the_payload_in_order() {
    for key in [
        KvCodec::F32,
        KvCodec::F16,
        KvCodec::Q8 { group: 32 },
        KvCodec::Q4 { group: 32 },
    ] {
        let l = PageLayout {
            key,
            value: KvCodec::F16,
            head_dim: 40,
            ..layout()
        };
        let mut at = 0;
        for h in 0..2 {
            assert_eq!(l.key_range(h).start, at);
            assert_eq!(l.key_range(h).len(), 16 * key.row_bytes(40));
            assert_eq!(l.value_range(h).start, l.key_range(h).end);
            at = l.value_range(h).end;
        }
        assert_eq!(at, l.payload_bytes());
        assert_eq!(l.extent_bytes(), 2 * (PAGE_HEADER_BYTES + at));
        assert!(l.key_range(2).is_empty() && l.value_range(2).is_empty());
    }
    let bad = PageLayout {
        key: KvCodec::Q8 { group: 0 },
        ..layout()
    };
    assert_eq!(bad.payload_bytes(), 0);
    assert!(open_page(&bad, &ID, 0, 0, &[0; 72]).is_err());
}

#[test]
fn a_sealed_page_opens_with_its_facts_and_a_partial_one_too() {
    let l = layout();
    for valid in [0, 1, 5, 16] {
        let b = page(&l, 1, 4, valid);
        let (info, payload) = open_page(&l, &ID, 1, 4, &b).unwrap();
        assert_eq!(
            info,
            PageInfo {
                slot: 1,
                page: 4,
                first_token: 80,
                valid
            }
        );
        assert_eq!(payload, &b[PAGE_HEADER_BYTES..]);
    }
}

#[test]
fn a_seal_that_breaks_a_precondition_cannot_be_opened() {
    let l = layout();
    let mut b = page(&l, 0, 0, 16);
    seal_page(&l, &ID, 0, 0, 16, 17, &mut b);
    assert!(open_page(&l, &ID, 0, 0, &b).is_err());
    let mut small = [1u8; 10];
    seal_page(&l, &ID, 0, 0, 16, 1, &mut small);
    assert_eq!(small, [0; 10]);
}

#[test]
fn every_flipped_bit_of_header_and_payload_is_found() {
    let l = layout();
    let good = page(&l, 0, 2, 16);
    for bit in 0..good.len() * 8 {
        let mut b = good.clone();
        b[bit / 8] ^= 1 << (bit % 8);
        assert!(
            matches!(open_page(&l, &ID, 0, 2, &b), Err(ContextError::Corrupt(_))),
            "bit {bit}"
        );
    }
    for len in [0, 1, PAGE_HEADER_BYTES, good.len() - 1] {
        assert!(open_page(&l, &ID, 0, 2, &good[..len]).is_err());
    }
}

#[test]
fn an_intact_page_of_something_else_is_a_mismatch() {
    let l = layout();
    let b = page(&l, 0, 2, 16);
    let others = [
        PageIdentity { session: 1, ..ID },
        PageIdentity { model: 1, ..ID },
        PageIdentity { sequence: 1, ..ID },
        PageIdentity { rope: 1, ..ID },
    ];
    let mismatch = |r: Result<_, ContextError>| matches!(r, Err(ContextError::Mismatch(_)));
    for id in others {
        assert!(mismatch(open_page(&l, &id, 0, 2, &b)));
    }
    assert!(mismatch(open_page(&l, &ID, 1, 2, &b)));
    assert!(mismatch(open_page(&l, &ID, 0, 3, &b)));
    // Same size, other head layout.
    let other = PageLayout {
        kv_heads: 1,
        page_tokens: 32,
        ..l
    };
    assert_eq!(other.page_bytes(), l.page_bytes());
    assert!(mismatch(open_page(&other, &ID, 0, 2, &b)));
}

#[test]
fn swapped_truncated_and_damaged_extents_are_found_after_a_read() {
    let l = layout();
    let mut s = FilePageStore::new(MemFs::default(), "kv", u64::MAX).unwrap();
    for n in 0..2 {
        s.put_extent(n, &extent(&l, n)).unwrap();
    }
    let (a, b) = ("kv/p0000000000000000.kv", "kv/p0000000000000001.kv");
    let files = &mut s.file_store().files;
    let (va, vb) = (files[a].clone(), files[b].clone());
    files.insert(a.into(), vb);
    files.insert(b.into(), va);
    let mut buf = vec![0; l.page_bytes()];
    s.read(0, l.page_bytes(), &mut buf).unwrap();
    assert!(matches!(
        open_page(&l, &ID, 1, 0, &buf),
        Err(ContextError::Mismatch(_))
    ));
    s.file_store()
        .files
        .get_mut(a)
        .unwrap()
        .truncate(l.page_bytes() + 3);
    assert!(matches!(
        s.read(0, l.page_bytes(), &mut buf),
        Err(ContextError::Corrupt(_))
    ));
    assert_eq!(
        s.read(9, 0, &mut buf),
        Err(ContextError::Storage(StorageError::NotFound))
    );
    assert!(s.read(1, usize::MAX, &mut buf).is_err());
}

#[test]
fn short_reads_are_completed() {
    let l = layout();
    let mut s = FilePageStore::new(MemFs::default(), "kv", u64::MAX).unwrap();
    let e = extent(&l, 0);
    s.put_extent(0, &e).unwrap();
    s.file_store().short = 7;
    let mut buf = vec![0; e.len()];
    s.read(0, 0, &mut buf).unwrap();
    assert_eq!(buf, e);
}

/// Both stores behave as a map with a quota.
fn check_store(s: &mut dyn PageStore, l: &PageLayout) {
    let n = l.extent_bytes() as u64;
    s.put_extent(0, &extent(l, 0)).unwrap();
    s.put_extent(1, &extent(l, 1)).unwrap();
    s.put_extent(1, &extent(l, 1)).unwrap();
    assert_eq!(
        s.put_extent(2, &extent(l, 2)),
        Err(ContextError::Storage(StorageError::QuotaExceeded))
    );
    assert_eq!(s.stats().bytes_held, 2 * n);
    s.remove(0).unwrap();
    assert!(s.remove(0).is_err());
    s.put_extent(2, &extent(l, 2)).unwrap();
    let mut buf = vec![0; l.page_bytes()];
    s.read(2, l.page_bytes(), &mut buf).unwrap();
    assert_eq!(buf, page(l, 1, 2, 16));
    assert!(s.read(2, l.page_bytes() + 1, &mut buf).is_err());
    s.flush().unwrap();
    let st = s.stats();
    assert_eq!((st.writes, st.reads, st.dropped_extents), (4, 1, 1));
    assert_eq!(st.bytes_written, 4 * n);
    assert_eq!(st.bytes_read, l.page_bytes() as u64);
    s.clear().unwrap();
    assert_eq!(s.stats().bytes_held, 0);
    assert!(s.read(2, 0, &mut buf).is_err());
}

#[test]
fn ram_and_file_stores_keep_their_quota() {
    let l = layout();
    let quota = 2 * l.extent_bytes() as u64;
    let mut ram = RamPageStore::new(quota);
    assert_eq!(ram.kind(), StorageKind::Ram);
    check_store(&mut ram, &l);
    let mut file = FilePageStore::new(MemFs::default(), "s/kv", quota).unwrap();
    assert_eq!(file.kind(), StorageKind::File);
    check_store(&mut file, &l);
}

#[test]
fn clear_removes_only_extent_names_and_reopening_counts_them() {
    let l = layout();
    let mut fs = MemFs::default();
    let keep = [
        "kv/notes.txt",
        "kv/p123.kv",
        "kv/p000000000000000G.kv",
        "kv/p0000000000000000.kv.tmp",
        "other/p0000000000000000.kv",
    ];
    for k in keep {
        fs.files.insert(k.into(), vec![1; 5]);
    }
    fs.files
        .insert("kv/p00000000000000ff.kv".into(), vec![0; 9]);
    let mut s = FilePageStore::new(fs, "kv", 100_000).unwrap();
    assert_eq!(s.stats().bytes_held, 9);
    s.put_extent(3, &extent(&l, 3)).unwrap();
    assert!(s.file_store().files.contains_key("kv/p0000000000000003.kv"));
    s.clear().unwrap();
    let left: Vec<_> = s.file_store().files.keys().cloned().collect();
    let mut want: Vec<String> = keep.iter().map(|k| k.to_string()).collect();
    want.sort();
    assert_eq!(left, want);
}

#[test]
fn a_full_medium_is_reported_and_leaves_the_old_extent() {
    let l = layout();
    let mut s = FilePageStore::new(MemFs::default(), "kv", u64::MAX).unwrap();
    s.put_extent(0, &extent(&l, 0)).unwrap();
    s.file_store().full = true;
    assert_eq!(
        s.put_extent(0, &extent(&l, 1)),
        Err(ContextError::Storage(StorageError::QuotaExceeded))
    );
    assert_eq!(s.stats().bytes_held, l.extent_bytes() as u64);
    let mut buf = vec![0; l.extent_bytes()];
    s.read(0, 0, &mut buf).unwrap();
    assert_eq!(buf, extent(&l, 0));
}

#[test]
fn accounting_follows_a_write_that_failed_after_replacing() {
    let mut s = FilePageStore::new(MemFs::default(), "kv", u64::MAX).unwrap();
    let fs = s.file_store();
    fs.fail_after_write = true;
    fs.fail_every = fs.calls + 1;
    assert!(s.put_extent(0, &[1; 40]).is_err());
    assert_eq!(s.stats().bytes_held, 40);
}

/// Whatever call fails, the store says so or succeeds, its bytes match the
/// files afterwards and nothing outside its names is touched.
#[test]
fn an_error_at_every_nth_call_is_reported_and_accounted() {
    let l = layout();
    for every in 1..25 {
        let mut fs = MemFs {
            fail_every: every,
            ..MemFs::default()
        };
        fs.files.insert("kv/keep".into(), vec![0; 3]);
        let Ok(mut s) = FilePageStore::new(fs, "kv", u64::MAX) else {
            continue;
        };
        let mut buf = vec![0; l.page_bytes()];
        for n in 0..6 {
            let _ = s.put_extent(n, &extent(&l, n));
            if s.read(n, 0, &mut buf).is_ok() {
                assert_eq!(buf, page(&l, 0, n, 16));
            }
            if n % 3 == 2 {
                let _ = s.remove(n - 1);
            }
            let held = s.stats().bytes_held;
            let real: usize = s
                .file_store()
                .files
                .iter()
                .filter(|(p, _)| p.ends_with(".kv"))
                .map(|(_, d)| d.len())
                .sum();
            assert_eq!(held, real as u64, "every {every}, page {n}");
        }
        let _ = s.clear();
        assert!(s.file_store().files.contains_key("kv/keep"));
    }
}

#[test]
fn the_write_budget_is_per_token_covered() {
    // 1000 bytes per extent of 100 tokens is 10 MB per million tokens.
    let mut s = FilePageStore::new(MemFs::default(), "kv", u64::MAX)
        .unwrap()
        .with_write_budget(10_000_000, 100);
    s.put_extent(0, &[0; 1000]).unwrap();
    assert_eq!(
        s.put_extent(0, &[0; 1]),
        // Not a full store: dropping old pages would not help.
        Err(ContextError::Unsupported("the write budget is used up"))
    );
    s.put_extent(1, &[0; 999]).unwrap();
    s.put_extent(1, &[0; 1]).unwrap();
    assert!(s.put_extent(1, &[0; 1]).is_err());
    assert_eq!(s.stats().bytes_written, 2000);
}

#[test]
fn frames_replace_the_least_recently_used_and_never_a_pinned_one() {
    let mut p = FramePool::new(2, 4).unwrap();
    let load = |v: u8| {
        move |b: &mut [u8]| {
            b.fill(v);
            Ok(())
        }
    };
    let a = p.get_or_load(0, 1, load(1)).unwrap();
    let b = p.get_or_load(1, 1, load(2)).unwrap();
    assert_ne!(a, b);
    assert_eq!(p.lookup(0, 1), Some(a));
    let c = p.get_or_load(0, 2, load(3)).unwrap();
    assert_eq!((c, p.lookup(1, 1)), (b, None));
    p.pin(a).unwrap();
    p.pin(a).unwrap();
    for n in 3..6 {
        assert_eq!(p.get_or_load(0, n, load(9)).unwrap(), b);
    }
    assert_eq!(p.data(a), [1; 4]);
    p.pin(b).unwrap();
    assert_eq!(
        p.get_or_load(0, 9, load(0)),
        Err(ContextError::Invalid("every frame is pinned"))
    );
    assert!(p.remove(0, 1).is_err());
    p.unpin(a).unwrap();
    assert!(p.get_or_load(0, 9, load(0)).is_err());
    p.unpin(a).unwrap();
    assert!(p.unpin(a).is_err());
    let failed = p.get_or_load(0, 9, |_| Err(ContextError::Corrupt("no")));
    assert!(failed.is_err());
    assert_eq!((p.lookup(0, 9), p.lookup(0, 1)), (None, None));
    assert_eq!(p.data(a), [] as [u8; 0]);
    assert!(p.pin(a).is_err() && p.pin(7).is_err());
    p.clear();
    p.get_or_load(0, 1, load(1)).unwrap();
    assert!(FramePool::new(0, 4).is_err());
    assert!(FramePool::new(usize::MAX, 2).is_err());
}
