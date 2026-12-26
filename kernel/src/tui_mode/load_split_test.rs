//! `bmllm.load_split_test=1` (QEMU): the built-in model, as a file in memory,
//! copied and hashed the way a shared model is, a turn at a time. The flight
//! recorder measures the longest turn.

use super::*;
use flight_recorder::{Recorder, Service};
use model_store::staged::Copying;
use storage_api::{DirEntry, StorageError, StoreInfo};

const PATH: &str = "m.gguf";
const TURN_NS: u64 = 8_000_000;

struct OneFile(&'static [u8]);

impl FileStore for OneFile {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: true,
        }
    }
    fn list(&mut self, _: &str) -> Result<Vec<DirEntry>, StorageError> {
        Err(StorageError::NotFound)
    }
    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        match path == PATH {
            true => Ok(self.0.len() as u64),
            false => Err(StorageError::NotFound),
        }
    }
    fn read_at(&mut self, _: &str, at: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let rest = usize::try_from(at).ok().and_then(|at| self.0.get(at..));
        let rest = rest.ok_or(StorageError::NotFound)?;
        let n = buf.len().min(rest.len());
        buf[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }
    fn write_atomic(&mut self, _: &str, _: &[u8]) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
    fn remove(&mut self, _: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
    fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
}

pub(super) fn run(bytes: &'static [u8], clock: &dyn Clock) -> bool {
    let mut store = OneFile(bytes);
    let paths = [String::from(PATH)];
    let budget = MemoryBudget::new(crate::board::heap::stats().free_bytes as u64, 0);
    let gaps = Box::new(Recorder::new());
    gaps.start();
    let free = crate::board::heap::stats().free_bytes;
    let mut given_up = match Copying::new(&mut store, &paths, budget) {
        Ok(copy) => copy,
        Err(error) => {
            println!("BMLLM: TUI LOAD_SPLIT_TEST FAIL {error}");
            return false;
        }
    };
    // Cancelled part way: the room comes back.
    let _ = given_up.step(&mut store);
    drop(given_up);
    let released = crate::board::heap::stats().free_bytes == free;

    let start = clock.now_ns();
    let Ok(mut copy) = Copying::new(&mut store, &paths, budget) else {
        return false;
    };
    let mut turns = 0u32;
    gaps.served(Service::MainLoop, clock.now_ns() / 1_000);
    loop {
        let until = clock.now_ns().saturating_add(TURN_NS);
        let done = loop {
            match copy.step(&mut store) {
                Ok(done) if done || clock.now_ns() >= until => break done,
                Ok(_) => {}
                Err(error) => {
                    println!("BMLLM: TUI LOAD_SPLIT_TEST FAIL {error}");
                    return false;
                }
            }
        };
        turns += 1;
        gaps.served(Service::MainLoop, clock.now_ns() / 1_000);
        if done {
            break;
        }
    }
    let ms = clock.now_ns().saturating_sub(start) / 1_000_000;
    let longest = gaps
        .gap_us(Service::MainLoop, clock.now_ns() / 1_000)
        .map_or(0, |(longest, _)| longest);
    let same = copy
        .finish()
        .is_ok_and(|copied| copied.shards.shards()[0].bytes() == bytes);
    println!(
        "BMLLM: TUI LOAD_SPLIT_TEST {} bytes={} turns={turns} longest_turn_us={longest} ms={ms} same_bytes={same} released={released}",
        if same && released { "PASS" } else { "FAIL" },
        bytes.len()
    );
    same && released
}
