//! The piecewise load gives the bytes and the identity the one-call load does.

use model_store::staged::{Copying, Hashing, PIECE};
use model_store::{MemoryBudget, ModelError};
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

struct Mem(Vec<(String, Vec<u8>)>, usize);

impl FileStore for Mem {
    fn info(&mut self) -> StoreInfo {
        unimplemented!()
    }
    fn list(&mut self, _: &str) -> Result<Vec<DirEntry>, StorageError> {
        unimplemented!()
    }
    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        let file = self.0.iter().find(|f| f.0 == path);
        file.map(|f| f.1.len() as u64).ok_or(StorageError::NotFound)
    }
    fn read_at(&mut self, path: &str, at: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let file = self.0.iter().find(|f| f.0 == path);
        let data = &file.ok_or(StorageError::NotFound)?.1[at as usize..];
        let n = buf.len().min(data.len());
        buf[..n].copy_from_slice(&data[..n]);
        self.1 = self.1.max(n);
        Ok(n)
    }
    fn write_atomic(&mut self, _: &str, _: &[u8]) -> Result<(), StorageError> {
        unimplemented!()
    }
    fn remove(&mut self, _: &str) -> Result<(), StorageError> {
        unimplemented!()
    }
    fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
        unimplemented!()
    }
}

fn bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
}

fn sha(data: &[u8]) -> String {
    let mut h = benchmark::sha256::Sha256::new();
    h.update(data);
    benchmark::sha256::hex(&h.finalize())
}

fn budget() -> MemoryBudget {
    MemoryBudget::new(1 << 30, 0)
}

#[test]
fn a_file_comes_in_pieces_aligned_and_checked() {
    let data = bytes(3 * PIECE + 17);
    let mut store = Mem(
        vec![
            ("m.gguf".into(), data.clone()),
            ("m.gguf.sha256".into(), sha(&data).into_bytes()),
        ],
        0,
    );
    let paths = ["m.gguf".to_string()];
    let mut work = Copying::new(&mut store, &paths, budget()).unwrap();
    store.1 = 0;
    let mut steps = 1;
    while !work.step(&mut store).unwrap() {
        steps += 1;
        assert_eq!(work.progress().1, data.len() as u64);
    }
    assert_eq!((steps, store.1), (4, PIECE));
    let copied = work.finish().unwrap();
    let got = copied.shards.shards()[0].bytes();
    assert_eq!(got, data);
    assert_eq!(got.as_ptr() as usize % model_store::ALIGN, 0);
    assert_eq!(copied.identity.as_str(), sha(&data));

    let mut hashing = Hashing::new(&mut store, &paths).unwrap();
    let mut steps = 0;
    let (identity, integrity) = loop {
        steps += 1;
        if let Some(done) = hashing.step(&[&data]).unwrap() {
            break done;
        }
    };
    assert_eq!(steps, 4);
    assert_eq!(identity, copied.identity);
    assert_eq!(integrity, copied.integrity);
}

#[test]
fn a_wrong_sidecar_a_small_budget_and_a_vanished_file_end_it() {
    let data = bytes(2 * PIECE);
    let mut store = Mem(
        vec![
            ("m.gguf".into(), data),
            ("m.gguf.sha256".into(), "0".repeat(64).into_bytes()),
        ],
        0,
    );
    let paths = ["m.gguf".to_string()];
    let mut work = Copying::new(&mut store, &paths, budget()).unwrap();
    assert!(!work.step(&mut store).unwrap());
    assert!(matches!(
        work.step(&mut store),
        Err(ModelError::ChecksumMismatch { .. })
    ));
    assert!(matches!(
        Copying::new(&mut store, &paths, MemoryBudget::new(PIECE as u64, 0)),
        Err(ModelError::OutOfBudget { .. })
    ));
    let mut work = Copying::new(&mut store, &paths, budget()).unwrap();
    store.0.clear();
    assert!(work.step(&mut store).is_err());
    // Not all in: nothing is given out.
    assert!(work.finish().is_err());
}
