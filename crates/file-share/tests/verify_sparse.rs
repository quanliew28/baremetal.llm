//! The largest files a FAT32 disk has, on a device that keeps only the sectors
//! that are not zero. `RamVolume` holds every byte, so 5 GB cannot be tried
//! there on this Mac; on the disk the format itself ends at 4 GiB - 1.
//!
//! About a minute with `--release`; ignored without it.

use block_device::{BlockDevice, BlockError, BlockInfo};
use file_share::disk::{format, DiskVolume};
use file_share::sha256::Sha256;
use file_share::{check, FileError, Volume};
use std::collections::HashMap;

#[derive(Default)]
struct Sparse {
    sectors: HashMap<u64, [u8; 512]>,
    blocks: u64,
}

impl BlockDevice for Sparse {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: 512,
            block_count: self.blocks,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        for (i, out) in (lba..).zip(buf.chunks_exact_mut(512)) {
            out.copy_from_slice(self.sectors.get(&i).unwrap_or(&[0; 512]));
        }
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        for (i, data) in (lba..).zip(buf.chunks_exact(512)) {
            if data.iter().all(|&b| b == 0) {
                self.sectors.remove(&i);
            } else {
                self.sectors.insert(i, data.try_into().unwrap());
                assert!(self.sectors.len() < 1 << 20, "not sparse after all");
            }
        }
        Ok(())
    }
}

const LARGEST: u64 = u32::MAX as u64;
const MARKS: [u64; 6] = [
    0,
    (1 << 31) - 3,
    1 << 31,
    3 << 30,
    LARGEST - 100_000,
    LARGEST - 8,
];

fn piece(at: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0; len];
    for mark in MARKS {
        for i in 0..8u64 {
            if let Some(n) = (mark + i).checked_sub(at).filter(|&n| n < len as u64) {
                out[n as usize] = 0xa0 + i as u8;
            }
        }
    }
    out
}

#[test]
#[cfg_attr(debug_assertions, ignore = "4 GiB twice: run with --release")]
fn a_file_of_4_gib_less_one_and_not_a_byte_more() {
    let mut disk = Sparse {
        blocks: (10u64 << 30) / 512,
        ..Sparse::default()
    };
    format(&mut disk, "BIG").unwrap();
    let mut volume = DiskVolume::mount(Box::new(disk), false)
        .map_err(|e| e.0)
        .unwrap();
    for size in [1u64 << 32, 5 << 30, u64::MAX] {
        assert_eq!(
            volume.create("big", Some(size), false),
            Err(FileError::TooLarge)
        );
    }

    let id = volume.create("big", Some(LARGEST), false).unwrap();
    let mut hash = Sha256::new();
    let mut at = 0;
    while at < LARGEST {
        let len = (LARGEST - at).min(1 << 20) as usize;
        let data = piece(at, len);
        volume.write_at(id, at, &data).unwrap();
        hash.update(&data);
        at += len as u64;
    }
    assert_eq!(volume.write_at(id, at, &[1]), Err(FileError::BadOffset));
    let entry = volume.commit(id, Some(&hash.finish())).unwrap();
    assert_eq!(entry.size, LARGEST);
    for mark in MARKS {
        let mut got = [9; 16];
        let n = volume.read_at("big", mark, &mut got).unwrap();
        assert_eq!(n as u64, (LARGEST - mark).min(16), "at {mark}");
        assert!(got[..n] == piece(mark, n), "at {mark}");
    }
    let mut got = [0; 4];
    for past in [LARGEST, LARGEST + 1, u64::MAX] {
        assert_eq!(volume.read_at("big", past, &mut got), Ok(0));
    }

    // Without a size: the same limit must be found on the way.
    let id = volume.create("unsized", None, false).unwrap();
    let zeros = vec![0; 1 << 20];
    let mut at = 0;
    let error = loop {
        let len = (LARGEST + 1 - at).min(1 << 20) as usize;
        if let Err(error) = volume.write_at(id, at, &zeros[..len]) {
            break error;
        }
        at += len as u64;
        assert!(at <= LARGEST, "took 4 GiB into one FAT32 file");
    };
    assert_eq!(error, FileError::TooLarge);
    volume.abort(id);

    let (mut medium, done) = volume.unmount();
    done.unwrap();
    check(&mut *medium).unwrap();
}
