//! The prefetch ring, alone and against a simple model.

use context_memory::page::{PageStore, RamPageStore, StorageKind, StoreStats};
use context_memory::prefetch::{Prefetcher, Request};
use context_memory::ContextError;
use storage_api::StorageError;

const PAGE: usize = 8;

/// A RAM store whose reads fail while `failing`.
#[derive(Debug)]
struct Flaky {
    ram: RamPageStore,
    failing: bool,
    reads: Vec<(u64, usize)>,
}

impl Flaky {
    fn new(pages: u64) -> Self {
        let mut ram = RamPageStore::new(u64::MAX);
        for p in 0..pages {
            ram.put_extent(p, &extent(p, 0)).unwrap();
        }
        Self {
            ram,
            failing: false,
            reads: Vec::new(),
        }
    }
}

/// Two slots; every byte says which page, slot and version it is.
fn extent(page: u64, version: u8) -> Vec<u8> {
    (0..2 * PAGE)
        .map(|i| (page as u8) << 3 | ((i / PAGE) as u8) << 2 | version)
        .collect()
}

impl PageStore for Flaky {
    fn kind(&self) -> StorageKind {
        StorageKind::Ram
    }
    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError> {
        self.ram.put_extent(page, bytes)
    }
    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError> {
        self.reads.push((page, offset));
        if self.failing {
            return Err(StorageError::Device("injected").into());
        }
        self.ram.read(page, offset, buf)
    }
    fn remove(&mut self, page: u64) -> Result<(), ContextError> {
        self.ram.remove(page)
    }
    fn flush(&mut self) -> Result<(), ContextError> {
        Ok(())
    }
    fn clear(&mut self) -> Result<(), ContextError> {
        self.ram.clear()
    }
    fn stats(&self) -> StoreStats {
        self.ram.stats()
    }
}

fn expect(p: &mut Prefetcher, slot: u16, page: u64, version: u8) {
    let got = p.take(slot, page).unwrap().unwrap().to_vec();
    assert_eq!(
        got,
        extent(page, version)[usize::from(slot) * PAGE..][..PAGE]
    );
}

#[test]
fn reads_in_request_order_within_the_bound() {
    let mut s = Flaky::new(4);
    let mut p = Prefetcher::new(3, PAGE).unwrap();
    assert_eq!(p.request(1, 2), Request::Queued);
    assert_eq!(p.request(0, 0), Request::Queued);
    assert_eq!(p.request(1, 2), Request::Duplicate);
    assert_eq!(p.request(1, 1), Request::Queued);
    assert_eq!(p.request(0, 3), Request::Full);
    assert!(p.take(1, 2).is_none());
    assert_eq!(p.poll(&mut s, 2), 2);
    assert_eq!(s.reads, [(2, PAGE), (0, 0)]);
    assert_eq!(p.pending(), 1);
    assert_eq!(p.request(1, 2), Request::Duplicate);
    expect(&mut p, 1, 2, 0);
    assert!(p.take(1, 2).is_none());
    assert_eq!(p.request(0, 3), Request::Queued);
    assert_eq!(p.poll(&mut s, 10), 2);
    expect(&mut p, 1, 1, 0);
    expect(&mut p, 0, 3, 0);
    expect(&mut p, 0, 0, 0);
    assert_eq!((p.hits(), p.poll(&mut s, 1)), (4, 0));
}

#[test]
fn a_stale_buffer_is_never_returned() {
    let mut s = Flaky::new(3);
    let mut p = Prefetcher::new(2, PAGE).unwrap();
    p.request(0, 0);
    p.request(0, 1);
    p.poll(&mut s, 1);
    p.cancel_all();
    assert!(p.take(0, 0).is_none() && p.take(0, 1).is_none());
    assert_eq!((p.pending(), p.poll(&mut s, 5)), (0, 0));
    // The whole ring is free again.
    assert_eq!(p.request(0, 2), Request::Queued);
    assert_eq!(p.request(0, 0), Request::Queued);
    s.put_extent(0, &extent(0, 1)).unwrap();
    p.poll(&mut s, 5);
    expect(&mut p, 0, 0, 1);
    p.forget(2);
    assert!(p.take(0, 2).is_none());
}

#[test]
fn a_failed_read_is_reported_once_and_cancel_discards_it() {
    let mut s = Flaky::new(2);
    let mut p = Prefetcher::new(1, PAGE).unwrap();
    s.failing = true;
    p.request(0, 1);
    p.poll(&mut s, 1);
    assert!(matches!(
        p.take(0, 1),
        Some(Err(ContextError::Storage(StorageError::Device(_))))
    ));
    assert!(p.take(0, 1).is_none());
    p.request(0, 1);
    p.poll(&mut s, 1);
    p.cancel_all();
    assert!(p.take(0, 1).is_none());
    s.failing = false;
    assert_eq!(p.request(0, 1), Request::Queued);
    p.poll(&mut s, 1);
    expect(&mut p, 0, 1, 0);
    // Asking again after a failure reads again.
    s.failing = true;
    p.request(0, 0);
    p.poll(&mut s, 1);
    s.failing = false;
    assert_eq!(p.request(0, 0), Request::Queued);
    p.poll(&mut s, 1);
    expect(&mut p, 0, 0, 0);
}

#[test]
fn reads_after_the_store_is_cleared_fail() {
    let mut s = Flaky::new(2);
    let mut p = Prefetcher::new(2, PAGE).unwrap();
    p.request(0, 1);
    s.clear().unwrap();
    p.poll(&mut s, 1);
    assert!(matches!(p.take(0, 1), Some(Err(_))));
    assert!(Prefetcher::new(0, PAGE).is_err());
    assert!(Prefetcher::new(usize::MAX, 2).is_err());
}

#[test]
fn random_operations_agree_with_a_simple_model() {
    #[derive(Clone, Copy, PartialEq)]
    enum Want {
        Queued,
        Read(u8),
        Failed,
    }
    const RING: usize = 4;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut s = Flaky::new(5);
    let mut version = [0u8; 5];
    let mut p = Prefetcher::new(RING, PAGE).unwrap();
    // In request order.
    let mut model: Vec<((u16, u64), Want)> = Vec::new();
    for step in 0..50_000 {
        let key = (next(2) as u16, next(5));
        let at = model.iter().position(|e| e.0 == key);
        match next(12) {
            0..=3 => {
                let want = match at {
                    Some(i) if model[i].1 == Want::Failed => {
                        model.remove(i);
                        model.push((key, Want::Queued));
                        Request::Queued
                    }
                    Some(_) => Request::Duplicate,
                    None if model.len() == RING => Request::Full,
                    None => {
                        model.push((key, Want::Queued));
                        Request::Queued
                    }
                };
                assert_eq!(p.request(key.0, key.1), want, "step {step}");
            }
            4..=5 => {
                let reads = next(3) as usize;
                s.failing = next(4) == 0;
                let mut made = 0;
                for (k, w) in &mut model {
                    if *w == Want::Queued && made < reads {
                        made += 1;
                        *w = if s.failing {
                            Want::Failed
                        } else {
                            Want::Read(version[k.1 as usize])
                        };
                    }
                }
                assert_eq!(p.poll(&mut s, reads), made, "step {step}");
            }
            6..=8 => match at.map(|i| (i, model[i].1)) {
                Some((i, Want::Read(v))) => {
                    model.remove(i);
                    expect(&mut p, key.0, key.1, v);
                }
                Some((i, Want::Failed)) => {
                    model.remove(i);
                    assert!(matches!(p.take(key.0, key.1), Some(Err(_))));
                }
                _ => assert!(p.take(key.0, key.1).is_none(), "step {step}"),
            },
            9 => {
                p.cancel_all();
                model.clear();
            }
            10 => {
                let page = key.1;
                version[page as usize] ^= 1;
                s.put_extent(page, &extent(page, version[page as usize]))
                    .unwrap();
                p.forget(page);
                model.retain(|e| e.0 .1 != page);
            }
            _ => assert_eq!(
                p.pending(),
                model.iter().filter(|e| e.1 == Want::Queued).count()
            ),
        }
    }
}
