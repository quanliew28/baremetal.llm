//! A file over 4 GiB on a sparse device in memory. Release builds only.
#![cfg(not(debug_assertions))]

use block_device::{check_request, BlockDevice, BlockError, BlockInfo};
use fs_exfat::{builder, ExFat, ExFatRw};
use std::collections::HashMap;
use storage_api::FileStore;

const BS: usize = 512;

/// Only blocks that are not all zeros are kept.
struct Sparse {
    blocks: u64,
    kept: HashMap<u64, [u8; BS]>,
}

impl BlockDevice for Sparse {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BS as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        for (i, out) in buf.chunks_exact_mut(BS).enumerate() {
            match self.kept.get(&(lba + i as u64)) {
                Some(block) => out.copy_from_slice(block),
                None => out.fill(0),
            }
        }
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        for (i, block) in buf.chunks_exact(BS).enumerate() {
            let at = lba + i as u64;
            if block.iter().all(|&b| b == 0) {
                self.kept.remove(&at);
            } else {
                self.kept.insert(at, block.try_into().unwrap());
            }
        }
        Ok(())
    }
}

#[test]
fn a_file_past_four_gib_is_written_read_and_cut_back() {
    let size = 6u64 << 30;
    let mut device = Sparse {
        blocks: size / BS as u64,
        kept: HashMap::new(),
    };
    builder::build(size, Some(6), &[], |at, bytes: &[u8]| {
        // The builder's metadata is not all whole sectors.
        let mut sectors = vec![0; bytes.len().next_multiple_of(BS)];
        device.read_blocks(at / BS as u64, &mut sectors)?;
        sectors[..bytes.len()].copy_from_slice(bytes);
        device.write_blocks(at / BS as u64, &sectors)
    })
    .unwrap();

    let len = (1u64 << 32) + 3_000_000;
    let mut fs = ExFatRw::mount(device).unwrap();
    let free = fs.info().free_bytes.unwrap();
    // Space only; then real bytes on both sides of the 32-bit boundary.
    fs.create("big.bin").unwrap();
    fs.truncate("big.bin", len).unwrap();
    assert!(free - fs.info().free_bytes.unwrap() >= len);
    // The gap up to here is written as zeros, over 4 GiB of them.
    let mark: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    let at = (1u64 << 32) - 2000;
    fs.write_at("big.bin", at, &mark).unwrap();
    fs.check().unwrap();

    let mut fs = ExFat::mount(fs.into_device()).unwrap();
    assert_eq!(fs.size("big.bin"), Ok(len));
    let mut got = vec![0xAA; 8192];
    assert_eq!(fs.read_at("big.bin", at, &mut got), Ok(8192));
    assert_eq!(&got[..4096], &mark[..]);
    assert!(got[4096..].iter().all(|&b| b == 0));
    assert_eq!(fs.read_at("big.bin", len - 1, &mut got), Ok(1));

    let mut fs = ExFatRw::mount(fs.into_device()).unwrap();
    fs.truncate("big.bin", 10).unwrap();
    fs.remove("big.bin").unwrap();
    assert_eq!(fs.info().free_bytes, Some(free));
    fs.check().unwrap();
}
