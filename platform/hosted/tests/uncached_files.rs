//! Uncached page files are read from the disk again, cached ones are not. In a
//! test binary of its own: the byte counters are those of the whole process.
#![cfg(target_os = "macos")]

use platform_hosted::disk_io::disk_bytes;
use platform_hosted::FsFileStore;
use storage_api::FileStore;

const BYTES: usize = 8 << 20;

/// Disk bytes read by four passes of odd-sized, unaligned reads.
fn passes(mut store: FsFileStore, name: &str) -> u64 {
    let data: Vec<u8> = (0..BYTES).map(|i| (i * 31 % 251) as u8).collect();
    store.write_atomic(name, &data).unwrap();
    let mut buf = vec![0u8; 50_000];
    let before = disk_bytes().unwrap().0;
    for _ in 0..4 {
        let mut at = 72;
        while at + buf.len() <= BYTES {
            let n = store.read_at(name, at as u64, &mut buf).unwrap();
            assert_eq!(&buf[..n], &data[at..at + n]);
            assert!(n > 0);
            at += n;
        }
    }
    disk_bytes().unwrap().0 - before
}

#[test]
fn uncached_reads_reach_the_disk() {
    let dir = std::env::temp_dir().join(format!("bmllm-uncached-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cached = passes(FsFileStore::new(&dir), "cached");
    let uncached = passes(FsFileStore::new(&dir).uncached(), "uncached");
    std::fs::remove_dir_all(&dir).unwrap();
    println!("cached {cached}, uncached {uncached}");
    assert!(cached < BYTES as u64 / 2, "{cached}");
    assert!(uncached >= 3 * BYTES as u64, "{uncached}");
}
