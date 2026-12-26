use super::fat::{set_u16, set_u32, CLEAN, EOC, MIN_CLUSTERS};
use super::*;
use alloc::{string::ToString, vec};
use block_device::{BlockInfo, Fault, Lba, MemBlockDevice};

const BS: usize = 512;
const FAT: usize = 32;
const FAT_SECTORS: usize = ((MIN_CLUSTERS as usize + 2) * 4).div_ceil(BS);
const DATA: usize = FAT + 2 * FAT_SECTORS;
const SPC: usize = 2;
const SECTORS: usize = DATA + MIN_CLUSTERS as usize * SPC;
const LIVE_PREFIX: usize = (DATA + 64 * SPC) * BS;

fn image() -> Vec<u8> {
    let mut bytes = vec![0; SECTORS * BS];
    bytes[0] = 0xeb;
    bytes[510..512].copy_from_slice(&[0x55, 0xaa]);
    set_u16(&mut bytes, 11, BS as u16);
    bytes[13] = SPC as u8;
    set_u16(&mut bytes, 14, FAT as u16);
    bytes[16] = 2;
    bytes[21] = 0xf8;
    set_u32(&mut bytes, 32, SECTORS as u32);
    set_u32(&mut bytes, 36, FAT_SECTORS as u32);
    set_u32(&mut bytes, 44, 2);
    set_u16(&mut bytes, 48, 1);
    set_u16(&mut bytes, 50, 6);
    for fsinfo in [1, 7] {
        let info = &mut bytes[fsinfo * BS..][..BS];
        set_u32(info, 0, 0x4161_5252);
        set_u32(info, 484, 0x6141_7272);
        set_u32(info, 488, MIN_CLUSTERS - 1);
        set_u32(info, 492, 3);
        set_u32(info, 508, 0xaa55_0000);
    }
    for lba in [FAT, FAT + FAT_SECTORS] {
        set_u32(&mut bytes, lba * BS, 0x0fff_fff8);
        set_u32(&mut bytes, lba * BS + 4, EOC);
        set_u32(&mut bytes, lba * BS + 8, EOC);
    }
    bytes
}

fn mount(bytes: &mut [u8]) -> Fat32<MemBlockDevice<'_>> {
    Fat32::mount(MemBlockDevice::new(bytes, BS as u32)).unwrap()
}

#[test]
fn paths_directories_partial_reads_and_free_space() {
    let mut image = image();
    let mut fs = mount(&mut image);
    let initial_free = fs.info().free_bytes.unwrap();
    fs.create_dir_all("models/nested").unwrap();
    fs.create_dir_all("MODELS/nested").unwrap();
    assert_eq!(fs.create_dir_all("a/../b"), Err(Error::BadPath));
    let path = "models/nested/Qwen3.5-0.8B-Q4_0.gguf";
    let data: Vec<u8> = (0usize..3001)
        .map(|i| (i.wrapping_mul(13) % 251) as u8)
        .collect();
    fs.write_atomic(path, &data).unwrap();
    assert_eq!(fs.list("").unwrap()[0].name, "models");
    assert_eq!(
        fs.list("models/nested").unwrap()[0].name,
        "Qwen3.5-0.8B-Q4_0.gguf"
    );
    assert_eq!(fs.size(path), Ok(3001));
    let mut got = [0; 2100];
    assert_eq!(fs.read_at(path, 507, &mut got), Ok(2100));
    assert_eq!(got, data[507..2607]);
    assert_eq!(fs.read_at(path, 2990, &mut got), Ok(11));
    assert_eq!(got[..11], data[2990..]);
    assert_eq!(fs.read_at(path, u64::MAX, &mut got), Ok(0));
    assert_eq!(fs.read_all(path), Ok(data));
    assert_eq!(
        fs.info().free_bytes,
        Some(initial_free - 5 * (BS * SPC) as u64)
    );
    fs.remove(path).unwrap();
    assert_eq!(fs.remove(path), Err(Error::NotFound));
    assert!(fs.list("models/nested").unwrap().is_empty());
    assert_eq!(
        fs.info().free_bytes,
        Some(initial_free - 2 * (BS * SPC) as u64)
    );
    fs.write_atomic("models/.empty", &[]).unwrap();
    assert_eq!(fs.read_all("models/.empty"), Ok(vec![]));
}

#[test]
fn corrupt_boot_and_cluster_chains_are_bounded() {
    let mut bytes = image();
    for (offset, value) in [(510, 0), (13, 3), (16, 0), (46, 0x80), (39, 0xff)] {
        let saved = bytes[offset];
        bytes[offset] = value;
        assert!(matches!(
            Fat32::mount(MemBlockDevice::new(&mut bytes, BS as u32)),
            Err(Error::Corrupt(_))
        ));
        bytes[offset] = saved;
    }
    let mut fs = mount(&mut bytes);
    fs.write_atomic("loop.gguf", &[1; 2000]).unwrap();
    let first = fs.file("loop.gguf").unwrap().cluster();
    let second = fs.next_cluster(first).unwrap().unwrap();
    for next in [first, second, MIN_CLUSTERS + 2, BAD_CLUSTER, 0] {
        set_u32(&mut bytes, FAT * BS + second as usize * 4, next);
        let mut fs = mount(&mut bytes);
        assert!(matches!(
            fs.read_at("loop.gguf", 0, &mut [0; 1]),
            Err(Error::Corrupt(_))
        ));
    }
    set_u32(&mut bytes, FAT * BS + 8, 2);
    assert!(matches!(
        Fat32::mount(MemBlockDevice::new(&mut bytes, BS as u32)),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn timeout_and_read_only_device_errors() {
    let mut bytes = image();
    let mut device = MemBlockDevice::new(&mut bytes, BS as u32);
    device.inject(Fault::TimeoutAfter { ops: 0 });
    assert!(matches!(
        Fat32::mount(device),
        Err(Error::Device("block device timed out"))
    ));
    let mut fs = mount(&mut bytes);
    fs.write_atomic("sample", b"hello").unwrap();
    fs.device.inject(Fault::TimeoutAfter { ops: 0 });
    assert_eq!(fs.info().free_bytes, None);
    assert_eq!(
        fs.read_at("sample", 0, &mut [0; 1]),
        Err(Error::Device("block device timed out"))
    );
    assert_eq!(
        fs.write_atomic("sample", b"new"),
        Err(Error::Device("block device timed out"))
    );
    let mut device = MemBlockDevice::new(&mut bytes, BS as u32);
    device.set_read_only(true);
    let mut fs = Fat32::mount(device).unwrap();
    assert!(fs.info().read_only);
    assert_eq!(fs.read_all("sample").unwrap(), b"hello");
    assert_eq!(fs.write_atomic("sample", b"new"), Err(Error::ReadOnly));
}

struct CountWrites<'a> {
    device: MemBlockDevice<'a>,
    widths: Vec<u32>,
}

impl BlockDevice for CountWrites<'_> {
    fn info(&self) -> BlockInfo {
        self.device.info()
    }
    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.device.read_blocks(lba, buf)
    }
    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        self.widths.push((buf.len() / BS) as u32);
        self.device.write_blocks(lba, buf)
    }
}

fn duplicate_live(bytes: &[u8]) -> Vec<u8> {
    let mut copy = vec![0; bytes.len()];
    copy[..LIVE_PREFIX].copy_from_slice(&bytes[..LIVE_PREFIX]);
    copy
}

fn every_boundary(initial: &[u8], path: &str, old: Option<&[u8]>, new: &[u8]) {
    let mut clean = duplicate_live(initial);
    let device = CountWrites {
        device: MemBlockDevice::new(&mut clean, BS as u32),
        widths: vec![],
    };
    let mut fs = Fat32::mount(device).unwrap();
    let old_free = fs.info().free_bytes;
    fs.write_atomic(path, new).unwrap();
    let new_free = fs.info().free_bytes;
    let writes = fs.into_device().widths;
    assert!(writes.iter().any(|&count| count > 1));
    for (index, width) in writes.into_iter().enumerate() {
        for blocks_written in 0..=width {
            let mut bytes = duplicate_live(initial);
            let mut fs = mount(&mut bytes);
            fs.device.inject(Fault::TornWrite {
                nth: index as u32 + 1,
                blocks_written,
            });
            assert_eq!(
                fs.write_atomic(path, new),
                Err(Error::Device("block I/O failed")),
                "write {index}, block {blocks_written}"
            );
            let mut fs = mount(&mut bytes);
            let actual = fs.read_all(path);
            if actual.as_deref() == Ok(new) {
                assert_eq!(
                    fs.info().free_bytes,
                    new_free,
                    "write {index}, block {blocks_written}"
                );
            } else {
                let expected = old.ok_or(Error::NotFound);
                assert_eq!(
                    actual.as_deref().map_err(Clone::clone),
                    expected,
                    "write {index}, block {blocks_written}"
                );
                // A newly linked empty directory cluster may remain after a crash.
                let free = fs.info().free_bytes.unwrap();
                assert!(
                    free == old_free.unwrap()
                        || (old.is_none() && free + (SPC * BS) as u64 == old_free.unwrap())
                );
            }
            let device = fs.into_device();
            let bytes = device.bytes();
            assert_eq!(
                &bytes[FAT * BS..(FAT + FAT_SECTORS) * BS],
                &bytes[(FAT + FAT_SECTORS) * BS..DATA * BS]
            );
            assert_ne!(u32_at(bytes, FAT * BS + 4) & CLEAN, 0);
        }
    }
}

#[test]
fn torn_replace_after_every_block_boundary() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    let old = [0x12; 2547];
    let new = [0x45; 4457];
    let path = "records/conversation-with-a-long-filename.01";
    fs.create_dir_all("records").unwrap();
    fs.write_atomic(path, &old).unwrap();
    every_boundary(&bytes, path, Some(&old), &new);
}

#[test]
fn torn_create_across_directory_extension_and_every_block_boundary() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    for i in 0..13 {
        fs.write_atomic(&i.to_string(), &[]).unwrap();
    }
    // Simulate ignored but nonzero bytes past a host-written end marker.
    bytes[DATA * BS + 27 * 32..(DATA + SPC) * BS].fill(0x54);
    let path = "x".repeat(255);
    every_boundary(&bytes, &path, None, &[0x96; 2079]);
}

#[test]
fn random_corruption_never_panics_and_reports_errors() {
    // Deterministic xorshift mutations of the boot sector, FAT and directory.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..64 {
        let mut bytes = image();
        let mut fs = mount(&mut bytes);
        fs.create_dir_all("d").unwrap();
        fs.write_atomic("d/f", &[case as u8; 700]).unwrap();
        let regions = [
            (0usize, BS),
            (FAT * BS, FAT_SECTORS * BS),
            (DATA * BS, SPC * BS),
        ];
        for _ in 0..8 {
            let (start, len) = regions[(next() % 3) as usize];
            let at = start + (next() as usize % len);
            bytes[at] ^= 1 << (next() % 8);
        }
        // Either mount succeeds (and all operations stay bounded) or it
        // returns a typed error; no panic or out-of-bounds access.
        if let Ok(mut fs) = Fat32::mount(MemBlockDevice::new(&mut bytes, BS as u32)) {
            let _ = fs.list("");
            let _ = fs.list("d");
            let _ = fs.size("d/f");
            let _ = fs.read_all("d/f");
            let _ = fs.write_atomic("d/f", &[0x5a; 1500]);
            let _ = fs.remove("d/f");
            let _ = fs.create_dir_all("d/e");
            let _ = fs.info();
        }
    }
}

#[test]
fn out_of_range_directory_and_short_file_chains_are_rejected() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.create_dir_all("sub").unwrap();
    fs.write_atomic("sub/file", &[7; 800]).unwrap();
    let sub = fs.lookup(fs.layout.root, "sub").unwrap().unwrap();
    let file = fs.lookup(sub.cluster(), "file").unwrap().unwrap();
    // Short directory entry points outside the data region.
    let mut bad = bytes.clone();
    set_u32(
        &mut bad,
        sub.slot.lba as usize * BS + sub.slot.offset + 20,
        0,
    );
    set_u32(
        &mut bad,
        sub.slot.lba as usize * BS + sub.slot.offset + 26,
        0x00ff_ffef,
    );
    let mut fs = mount(&mut bad);
    assert!(matches!(fs.list("sub"), Err(Error::Corrupt(_))));
    // File size claims more clusters than its chain contains.
    let mut bad = bytes.clone();
    set_u32(
        &mut bad,
        file.slot.lba as usize * BS + file.slot.offset + 28,
        9000,
    );
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("sub/file", 0, &mut [0; 1]),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(fs.size("sub/file"), Err(Error::Corrupt(_))));
    assert!(matches!(fs.read_all("sub/file"), Err(Error::Corrupt(_))));
}

#[test]
fn malformed_bpb_corpus_is_rejected() {
    let base = image();
    let mut cases: Vec<(usize, Vec<u8>, &str)> = Vec::new();
    let mut push = |off: usize, bytes: Vec<u8>, name: &'static str| cases.push((off, bytes, name));
    push(0, vec![0], "jump byte");
    push(510, vec![0], "signature lo");
    push(511, vec![0], "signature hi");
    push(11, 1024u16.to_le_bytes().to_vec(), "sector size mismatch");
    for spc in [0u8, 3, 4, 128] {
        push(13, vec![spc], "sectors per cluster");
    }
    push(14, 0u16.to_le_bytes().to_vec(), "zero reserved");
    push(14, u16::MAX.to_le_bytes().to_vec(), "reserved past total");
    push(16, vec![0], "zero FAT count");
    push(17, 1u16.to_le_bytes().to_vec(), "root entry count");
    push(19, 1u16.to_le_bytes().to_vec(), "total sectors 16");
    push(21, vec![0xf0], "media byte mismatch");
    push(22, 1u16.to_le_bytes().to_vec(), "FAT size 16");
    push(
        32,
        ((SECTORS + 1) as u32).to_le_bytes().to_vec(),
        "total > device",
    );
    push(
        32,
        (DATA as u32 - 1).to_le_bytes().to_vec(),
        "data start past total",
    );
    push(
        32,
        (DATA as u32 + 100).to_le_bytes().to_vec(),
        "too few clusters",
    );
    push(36, 0u32.to_le_bytes().to_vec(), "zero FAT sectors");
    push(
        40,
        (0x80u16 | 2).to_le_bytes().to_vec(),
        "active FAT out of range",
    );
    push(42, 1u16.to_le_bytes().to_vec(), "extended flags");
    push(44, 0u32.to_le_bytes().to_vec(), "root cluster zero");
    push(44, 1u32.to_le_bytes().to_vec(), "root cluster one");
    push(
        44,
        (MIN_CLUSTERS + 10).to_le_bytes().to_vec(),
        "root cluster past data",
    );
    for (off, value, name) in cases {
        let mut bytes = base.clone();
        bytes[off..off + value.len()].copy_from_slice(&value);
        let r = Fat32::mount(MemBlockDevice::new(&mut bytes, BS as u32));
        assert!(
            matches!(r, Err(Error::Corrupt(_)) | Err(Error::Unsupported)),
            "{name}: {r:?}"
        );
    }
}

#[test]
fn corrupt_long_names_fall_back_or_hide_without_panicking() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.create_dir_all("d").unwrap();
    let path = "long-file-name-for-corruption.bin";
    fs.write_atomic(path, &[3u8; 900]).unwrap();
    let file = fs.lookup(fs.layout.root, path).unwrap().unwrap();
    let slot = file.slot;
    let _ = fs.into_device();
    assert!(slot.offset >= 3 * 32);
    let long0 = slot.lba as usize * BS + slot.offset - 3 * 32;
    // Every long entry variant must leave listing bounded and readable.
    for (what, edit) in [
        ("checksum", 0),
        ("ordinal", 1),
        ("attr", 2),
        ("end marker", 3),
        ("deleted", 4),
    ] {
        let mut bad = bytes.clone();
        let at = match edit {
            0 => {
                bad[long0 + 13] ^= 0x5a;
                long0 + 13
            }
            1 => {
                bad[long0] = 0x55; // ordinal 21, no LAST_LONG
                long0
            }
            2 => {
                bad[long0 + 11] = 0x08; // volume label attr
                long0 + 11
            }
            3 => {
                bad[long0] = 0x00;
                long0
            }
            _ => {
                bad[long0] = 0xe5;
                long0
            }
        };
        assert!(at < bad.len());
        let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
        let listed = fs.list("").unwrap();
        assert!(
            listed.iter().any(|e| e.name.eq_ignore_ascii_case("d")),
            "{what}"
        );
        // The corrupted long name is never trusted; fallback short name or
        // hidden entry is fine, but lookup must not panic.
        let _ = fs.lookup(fs.layout.root, path);
        let _ = fs.read_at(path, 0, &mut [0u8; 16]);
        let _ = fs.remove(path);
    }
    // A short-name fallback is valid ASCII and readable when the long run is
    // inconsistent but the short entry still points at a valid chain.
    let mut bad = bytes.clone();
    bad[long0 + 13] ^= 0x5a;
    let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
    assert!(fs.lookup(fs.layout.root, path).unwrap().is_none());
    assert_eq!(fs.list("").unwrap().len(), 2);
}

#[test]
fn corrupt_directories_and_cross_links_are_bounded() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.create_dir_all("sub").unwrap();
    fs.write_atomic("sub/file.bin", &[7u8; 700]).unwrap();
    let root = fs.layout.root;
    let sub = fs.lookup(root, "sub").unwrap().unwrap();
    let sub_cluster = sub.cluster();
    let sub_slot = sub.slot;
    let base_off = sub_slot.lba as usize * BS + sub_slot.offset;
    let _ = fs.into_device();
    let n_mut = |bytes: &mut [u8], off: usize, v: u32| {
        set_u16(bytes, off + 20, (v >> 16) as u16);
        set_u16(bytes, off + 26, v as u16);
    };
    // Out-of-range / invalid directory start clusters.
    for bad_cluster in [0u32, 1, BAD_CLUSTER, MIN_CLUSTERS + 10] {
        let mut bad = bytes.clone();
        n_mut(&mut bad, base_off, bad_cluster);
        let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
        assert!(matches!(fs.list("sub"), Err(Error::Corrupt(_))));
        assert!(matches!(
            fs.read_all("sub/file.bin"),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            fs.create_dir_all("sub/more"),
            Err(Error::Corrupt(_))
        ));
    }
    // Directory FAT chain loops back to itself.
    let mut bad = bytes.clone();
    set_u32(&mut bad, FAT * BS + sub_cluster as usize * 4, sub_cluster);
    let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
    assert!(matches!(fs.list("sub"), Err(Error::Corrupt(_))));
    assert!(matches!(
        fs.write_atomic("sub/new.bin", &[1; 40]),
        Err(Error::Corrupt(_))
    ));
    // Dirty volume with a directory cross-link fails recovery cleanly.
    let mut dirty = bytes.clone();
    set_u32(&mut dirty, FAT * BS + 4, EOC & !CLEAN);
    n_mut(&mut dirty, base_off, root);
    assert!(matches!(
        Fat32::mount(MemBlockDevice::new(&mut dirty, BS as u32)),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn corrupt_file_entries_and_zero_cluster_edge_cases() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.write_atomic("f.bin", &[9u8; 2500]).unwrap();
    let file = fs.lookup(fs.layout.root, "f.bin").unwrap().unwrap();
    let slot = file.slot;
    let first = file.cluster();
    let second = fs.next_cluster(first).unwrap().unwrap();
    let off = slot.lba as usize * BS + slot.offset;
    let _ = fs.into_device();
    let set_cluster = |bytes: &mut [u8], cluster: u32| {
        set_u16(bytes, off + 20, (cluster >> 16) as u16);
        set_u16(bytes, off + 26, cluster as u16);
    };
    for bad_cluster in [0u32, 1, BAD_CLUSTER, MIN_CLUSTERS + 20] {
        let mut bad = bytes.clone();
        set_cluster(&mut bad, bad_cluster);
        let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
        assert!(matches!(fs.size("f.bin"), Err(Error::Corrupt(_))));
        assert!(matches!(fs.read_all("f.bin"), Err(Error::Corrupt(_))));
        assert!(matches!(
            fs.read_at("f.bin", 0, &mut [0; 1]),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(fs.remove("f.bin"), Err(Error::Corrupt(_))));
    }
    // Zero cluster is valid only for a zero-length file.
    let mut bad = bytes.clone();
    set_cluster(&mut bad, 0);
    let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
    assert!(matches!(fs.size("f.bin"), Err(Error::Corrupt(_))));
    let zero = fs.lookup(fs.layout.root, "f.bin").unwrap().unwrap();
    let zero_off = zero.slot.lba as usize * BS + zero.slot.offset;
    let _ = fs.into_device();
    set_u32(&mut bad, zero_off + 28, 0);
    let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
    assert_eq!(fs.size("f.bin"), Ok(0));
    assert_eq!(fs.read_all("f.bin"), Ok(Vec::new()));
    let _ = fs.into_device();
    // FAT chain with a free/end cluster in the middle of a multi-cluster file.
    for terminator in [0u32, 1, BAD_CLUSTER] {
        let mut bad = bytes.clone();
        set_u32(&mut bad, FAT * BS + second as usize * 4, terminator);
        let mut fs = Fat32::mount(MemBlockDevice::new(&mut bad, BS as u32)).unwrap();
        assert!(matches!(fs.read_all("f.bin"), Err(Error::Corrupt(_))));
        assert!(matches!(fs.size("f.bin"), Err(Error::Corrupt(_))));
    }
}

#[test]
fn corrupt_directory_size_is_rejected_by_size_and_read_all() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.create_dir_all("models").unwrap();
    fs.write_atomic("models/bad.gguf", &[0x5a; 700]).unwrap();
    let dir = fs.lookup(fs.layout.root, "models").unwrap().unwrap();
    let file = fs.lookup(dir.cluster(), "bad.gguf").unwrap().unwrap();
    // Directory entry claims 4 GiB - 1 while only one cluster is linked.
    set_u32(
        &mut bytes,
        file.slot.lba as usize * BS + file.slot.offset + 28,
        0xffff_ffff,
    );
    let mut fs = mount(&mut bytes);
    assert_eq!(
        fs.size("models/bad.gguf"),
        Err(Error::Corrupt("FAT file chain too short"))
    );
    assert_eq!(
        fs.read_all("models/bad.gguf"),
        Err(Error::Corrupt("FAT file chain too short"))
    );
    assert!(matches!(
        fs.read_at("models/bad.gguf", 0, &mut [0; 1]),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn coalesced_reads_split_at_max_request_bytes_and_copy_partial_edges() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.create_dir_all("models").unwrap();
    let data: Vec<u8> = (0usize..300 * 1024 + 123)
        .map(|i| (i.wrapping_mul(73) ^ (i >> 5)) as u8)
        .collect();
    fs.write_atomic("models/big.bin", &data).unwrap();

    let before = fs.io_stats().unwrap();
    let mut got = vec![0u8; data.len()];
    assert_eq!(fs.read_at("models/big.bin", 0, &mut got), Ok(data.len()));
    assert_eq!(got, data);
    let after = fs.io_stats().unwrap();
    assert_eq!(after.max_request_bytes, MAX_REQUEST_BYTES as u64);
    assert!(after.requests - before.requests >= 3);
    assert!(after.bytes - before.bytes >= data.len() as u64);
    assert!(after.cache_hits > before.cache_hits);
    assert!(after.cache_misses > before.cache_misses);

    // Unaligned head and tail around a large middle still read exact bytes.
    let offset = 777usize;
    let mut partial = vec![0u8; 200 * 1024 + 19];
    assert_eq!(
        fs.read_at("models/big.bin", offset as u64, &mut partial),
        Ok(partial.len())
    );
    assert_eq!(&partial[..], &data[offset..offset + partial.len()]);
}

#[test]
fn corrupt_file_chains_return_typed_errors_on_read() {
    let mut base = image();
    let mut fs = mount(&mut base);
    fs.write_atomic("file.bin", &[7u8; 2500]).unwrap();
    let entry = fs.lookup(fs.layout.root, "file.bin").unwrap().unwrap();
    let slot = entry.slot;
    let first = entry.cluster();
    let second = fs.next_cluster(first).unwrap().unwrap();
    let third = fs.next_cluster(second).unwrap().unwrap();
    let _ = fs.into_device();
    let fat_at = |cluster: u32| FAT * BS + cluster as usize * 4;

    // Cyclic chain: last cluster points back at the first.
    let mut bad = base.clone();
    set_u32(&mut bad, fat_at(third), first);
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("file.bin", 0, &mut [0u8; 1]),
        Err(Error::Corrupt(_))
    ));

    // Cross-linked chain: tail points back into a middle cluster.
    let mut bad = base.clone();
    set_u32(&mut bad, fat_at(third), second);
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("file.bin", 0, &mut [0u8; 1]),
        Err(Error::Corrupt(_))
    ));

    // Truncated chain: ends after two clusters but the file needs three.
    let mut bad = base.clone();
    set_u32(&mut bad, fat_at(second), EOC);
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("file.bin", 0, &mut [0u8; 1]),
        Err(Error::Corrupt(_))
    ));

    // Cluster number out of range in a FAT entry.
    let mut bad = base.clone();
    set_u32(&mut bad, fat_at(second), MIN_CLUSTERS + 20);
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("file.bin", 0, &mut [0u8; 1]),
        Err(Error::Corrupt(_))
    ));

    // Directory entry file size claims far more clusters than the chain has.
    let mut bad = base.clone();
    set_u32(&mut bad, slot.lba as usize * BS + slot.offset + 28, 100_000);
    let mut fs = mount(&mut bad);
    assert!(matches!(
        fs.read_at("file.bin", 0, &mut [0u8; 1]),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn write_and_remount_invalidate_fat_cache_and_cursor() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    fs.write_atomic("a.bin", &[1u8; 3000]).unwrap();
    fs.write_atomic("a.bin", &[2u8; 3500]).unwrap();
    assert!(fs.read_cursor.is_none());
    assert!(fs.fat_valid.iter().all(|&valid| !valid));
    assert_eq!(fs.read_all("a.bin").unwrap(), vec![2u8; 3500]);
    let _ = fs.into_device();
    let mut fs = mount(&mut bytes);
    assert!(fs.read_cursor.is_none());
    assert_eq!(fs.read_all("a.bin").unwrap(), vec![2u8; 3500]);
}

#[test]
fn an_open_write_is_read_back() {
    let mut bytes = image();
    let mut fs = mount(&mut bytes);
    let cluster = SPC * BS;
    let data: vec::Vec<u8> = (0..5 * cluster + 700).map(|i| (i % 251) as u8).collect();
    let handle = fs.write_begin("part", false).unwrap();
    // A second writer, so that the first one's chain is not in one piece.
    let other = fs.write_begin("other", false).unwrap();
    let mut buf = vec![0; data.len() + 100];
    assert_eq!(fs.write_read_at(handle, 0, &mut buf), Ok(0));
    let mut written = 0;
    // Pieces that end inside a sector, on one and on a cluster.
    for end in [1, 511, BS, cluster, cluster + 1, 3 * cluster, data.len()] {
        fs.write_append(handle, &data[written..end]).unwrap();
        fs.write_append(other, &[0xee; 1500]).unwrap();
        written = end;
        for from in [
            0,
            1,
            BS - 1,
            BS,
            cluster - 1,
            cluster,
            2 * cluster + 3,
            end - 1,
        ] {
            for length in [0, 1, BS, cluster + 1, buf.len()] {
                let from = from.min(end);
                let want = length.min(end - from);
                let got = fs.write_read_at(handle, from as u64, &mut buf[..length]);
                assert_eq!(got, Ok(want), "{end} {from} {length}");
                assert_eq!(
                    buf[..want],
                    data[from..from + want],
                    "{end} {from} {length}"
                );
            }
        }
        for past in [end as u64, end as u64 + 1, u64::MAX] {
            assert_eq!(fs.write_read_at(handle, past, &mut buf), Ok(0));
        }
    }
    // Reading changed nothing: the file is as it was written.
    fs.write_finish(handle).unwrap();
    assert_eq!(fs.long_read_at("part", 0, &mut buf), Ok(data.len()));
    assert_eq!(buf[..data.len()], data[..]);
    assert_eq!(
        fs.write_read_at(handle, 0, &mut buf),
        Err(LongError::NoWrite)
    );
    fs.write_abort(other).unwrap();
    assert_eq!(
        fs.write_read_at(other, 0, &mut buf),
        Err(LongError::NoWrite)
    );
    // A new write never answers to an old handle, and starts empty.
    let next = fs.write_begin("next", false).unwrap();
    assert!(next != handle && next != other);
    assert_eq!(
        fs.write_read_at(other, 0, &mut buf),
        Err(LongError::NoWrite)
    );
    fs.write_append(next, b"new").unwrap();
    assert_eq!(fs.write_read_at(next, 0, &mut buf), Ok(3));
    assert_eq!(&buf[..3], b"new");
}
