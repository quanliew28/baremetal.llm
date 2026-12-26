extern crate std;

use super::*;
use crate::{check, FileError, Volume, WriteId};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use std::sync::{Arc, Mutex};

/// A disk of any size that keeps only the blocks that are not zero. A clone
/// is the same disk, so a test can look at one that was given away.
#[derive(Clone)]
pub(crate) struct Sparse {
    pub blocks: u64,
    pub data: Arc<Mutex<BTreeMap<u64, [u8; BLOCK]>>>,
}

impl Sparse {
    pub fn new(bytes: u64) -> Self {
        Self {
            blocks: bytes / BLOCK as u64,
            data: Default::default(),
        }
    }

    pub fn formatted(bytes: u64) -> Self {
        let mut disk = Self::new(bytes);
        format(&mut disk, "TEST").unwrap();
        disk
    }

    pub fn medium(&self) -> Medium {
        Box::new(self.clone())
    }

    pub fn block(&self, lba: u64) -> [u8; BLOCK] {
        *self.data.lock().unwrap().get(&lba).unwrap_or(&[0; BLOCK])
    }

    pub fn patch(&self, offset: u64, bytes: &[u8]) {
        let mut data = self.data.lock().unwrap();
        for (i, &byte) in bytes.iter().enumerate() {
            let at = offset + i as u64;
            data.entry(at / BLOCK as u64).or_insert([0; BLOCK])[(at % BLOCK as u64) as usize] =
                byte;
        }
    }

    pub fn u32(&self, offset: u64) -> u32 {
        let block = self.block(offset / BLOCK as u64);
        let at = (offset % BLOCK as u64) as usize;
        u32::from_le_bytes(block[at..at + 4].try_into().unwrap())
    }

    /// Byte offsets of the two FATs, of the data, and the cluster size.
    pub fn layout(&self) -> (u64, u64, u64, u64) {
        let b = self.block(0);
        let u16 = |at| u64::from(u16::from_le_bytes([b[at], b[at + 1]]));
        let reserved = u16(14) * BLOCK as u64;
        let fat = u64::from(self.u32(36)) * BLOCK as u64;
        (
            reserved,
            reserved + fat,
            reserved + 2 * fat,
            u64::from(b[13]) * BLOCK as u64,
        )
    }

    /// The same entry in both FATs.
    pub fn set_fat(&self, cluster: u32, value: u32) {
        let (first, second, ..) = self.layout();
        for fat in [first, second] {
            self.patch(fat + u64::from(cluster) * 4, &value.to_le_bytes());
        }
    }
}

impl BlockDevice for Sparse {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BLOCK as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        for (i, out) in buf.chunks_exact_mut(BLOCK).enumerate() {
            out.copy_from_slice(&self.block(lba + i as u64));
        }
        Ok(())
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let mut data = self.data.lock().unwrap();
        for (i, block) in buf.chunks_exact(BLOCK).enumerate() {
            let lba = lba + i as u64;
            if block.iter().all(|&b| b == 0) {
                data.remove(&lba);
            } else {
                data.insert(lba, block.try_into().unwrap());
            }
        }
        Ok(())
    }
}

fn mount(medium: Medium, read_only: bool) -> DiskVolume {
    DiskVolume::mount(medium, read_only)
        .map_err(|e| e.0)
        .unwrap()
}

pub(crate) fn put(v: &mut dyn Volume, path: &str, data: &[u8]) -> Result<(), FileError> {
    let id = v.create(path, Some(data.len() as u64), true)?;
    for (n, piece) in data.chunks(4096).enumerate() {
        v.write_at(id, n as u64 * 4096, piece)?;
    }
    v.commit(id, None).map(drop)
}

pub(crate) fn get(v: &mut dyn Volume, path: &str) -> Vec<u8> {
    let mut out = vec![0; v.stat(path).unwrap().size as usize];
    assert_eq!(v.read_at(path, 0, &mut out).unwrap(), out.len());
    out
}

pub(crate) fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len).map(|i| (i % 253) as u8 ^ seed).collect()
}

/// Files, a nested directory, one that grew past a cluster, a replaced and a
/// removed file.
pub(crate) fn populate(v: &mut dyn Volume) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    v.mkdir("models").unwrap();
    v.mkdir("models/small").unwrap();
    for i in 0..40u8 {
        let path = format!("models/a-rather-long-file-name-{i}.bin");
        let data = pattern(usize::from(i) * 97, i);
        put(v, &path, &data).unwrap();
        files.insert(path, data);
    }
    for (path, len) in [("models/small/x.gguf", 70_000), ("README.TXT", 0)] {
        put(v, path, &pattern(len, 9)).unwrap();
        files.insert(path.into(), pattern(len, 9));
    }
    let path = "models/a-rather-long-file-name-7.bin";
    put(v, path, &pattern(3000, 1)).unwrap();
    files.insert(path.into(), pattern(3000, 1));
    let path = "models/a-rather-long-file-name-8.bin";
    v.remove(path, false).unwrap();
    files.remove(path);
    files
}

#[test]
fn a_ram_disk_holds_blocks_across_its_pieces() {
    let mut disk = RamDisk::new(3 * PIECE as u64 + 700).unwrap();
    assert_eq!(disk.info().block_count, 3 * 2048 + 1);
    let data = pattern(4 * BLOCK, 3);
    disk.write_blocks(2046, &data).unwrap();
    let mut out = vec![0; data.len()];
    disk.read_blocks(2046, &mut out).unwrap();
    assert_eq!(out, data);
    assert_eq!(
        disk.read_blocks(3 * 2048, &mut out),
        Err(BlockError::OutOfRange)
    );
    assert!(RamDisk::new(u64::MAX).is_none());
}

#[test]
fn format_takes_what_fat32_can_hold() {
    for (bytes, want) in [
        (1 << 20, Err(FormatError::TooSmall)),
        (MIN_DISK - 512, Err(FormatError::TooSmall)),
        (MIN_DISK, Ok(())),
        (261 << 20, Ok(())),
        ((8 << 30) + 512, Ok(())),
        (100 << 30, Ok(())),
        (2000 << 30, Ok(())),
        (2048 << 30, Err(FormatError::TooLarge)),
    ] {
        let mut disk = Sparse::new(bytes);
        assert_eq!(format(&mut disk, "bmllm"), want, "{bytes}");
        if want.is_ok() {
            let (_, _, data, cluster) = disk.layout();
            assert_eq!(data % (64 * 1024).max(cluster), 0, "{bytes}");
            // Only the largest take long to compare FAT by FAT.
            if bytes <= 100 << 30 {
                assert_eq!(check(&mut disk), Ok(()), "{bytes}");
                let v = mount(disk.medium(), false);
                assert!(v.info().free > bytes / 2);
            }
        }
    }
    let mut disk = Sparse::new(MIN_DISK);
    for label in ["twelve chars", "a.b", "é", " x"] {
        assert_eq!(format(&mut disk, label), Err(FormatError::Label));
    }
    assert!(disk.data.lock().unwrap().is_empty());
    format(&mut disk, "").unwrap();
    assert_eq!(check(&mut disk), Ok(()));
}

#[test]
fn files_and_directories_on_a_disk_survive_a_remount() {
    let mut disk = RamDisk::new(40 << 20).unwrap();
    format(&mut disk, "BMLLM").unwrap();
    let mut v = mount(Box::new(disk), false);
    let files = populate(&mut v);
    let (mut medium, flushed) = v.unmount();
    flushed.unwrap();
    assert_eq!(check(&mut *medium), Ok(()));
    let mut v = mount(medium, false);
    for (path, data) in &files {
        assert_eq!(&get(&mut v, path), data, "{path}");
    }
    let root: Vec<_> = v.list("", None, 10).unwrap();
    assert_eq!(
        root.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
        ["README.TXT", "models"]
    );
    assert_eq!(v.list("models", None, usize::MAX).unwrap().len(), 40);
    assert_eq!(v.list("models", Some("small"), 5).unwrap(), []);
    assert!(v.stat("MODELS/Small").unwrap().directory);
    assert_eq!(v.list("README.TXT", None, 1), Err(FileError::WrongKind));
    assert_eq!(v.list("none", None, 1), Err(FileError::NotFound));
    assert_eq!(v.read_at("models", 0, &mut [0]), Err(FileError::WrongKind));
    assert_eq!(v.stat("has space"), Err(FileError::NotFound));
}

#[test]
fn what_fat_cannot_hold_and_a_read_only_disk_are_refused() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    v.mkdir("d").unwrap();
    put(&mut v, "d/f", b"one").unwrap();
    for name in ["a.", "a ", "a*b", "a?", "<", "a|b", "q\"", "d/x>"] {
        assert_eq!(v.create(name, Some(1), false), Err(FileError::BadPath));
        assert_eq!(v.mkdir(name), Err(FileError::BadPath));
        assert_eq!(v.rename("d/f", name, false), Err(FileError::BadPath));
        assert_eq!(v.stat(name), Err(FileError::NotFound));
    }
    assert_eq!(v.mkdir("D"), Err(FileError::Exists));
    assert_eq!(v.create("D/F", None, false), Err(FileError::Exists));
    assert_eq!(v.create("no/f", None, false), Err(FileError::NoParent));
    assert_eq!(v.create("d/f/g", None, false), Err(FileError::WrongKind));
    assert_eq!(v.create("d", None, true), Err(FileError::WrongKind));
    assert_eq!(
        v.create("big", Some(1 << 32), false),
        Err(FileError::TooLarge)
    );
    assert_eq!(v.create("big", Some(40 << 20), false), Err(FileError::Full));
    assert_eq!(v.remove("d", false), Err(FileError::NotEmpty));
    assert_eq!(v.remove("", true), Err(FileError::BadPath));
    assert_eq!(v.rename("d", "d/e", false), Err(FileError::BadPath));
    assert_eq!(v.rename("no", "g", false), Err(FileError::NotFound));
    assert_eq!(v.rename("d/f", "no/g", false), Err(FileError::NoParent));
    put(&mut v, "g", b"two").unwrap();
    assert_eq!(v.rename("g", "d", true), Err(FileError::WrongKind));
    assert_eq!(v.rename("d", "g", true), Err(FileError::WrongKind));
    assert_eq!(v.rename("g", "d/f", false), Err(FileError::Exists));
    let id = v.create("d/open", Some(1), false).unwrap();
    assert_eq!(v.rename("D", "e", false), Err(FileError::Busy));
    assert_eq!(v.remove("d", true), Err(FileError::Busy));
    assert_eq!(v.mkdir("d/OPEN"), Err(FileError::Busy));
    v.abort(id);

    let mut r = mount(v.unmount().0, true);
    assert_eq!(r.info().ownership, crate::Ownership::LocalReadOnly);
    assert_eq!(r.create("x", None, false), Err(FileError::ReadOnly));
    assert_eq!(r.mkdir("x"), Err(FileError::ReadOnly));
    assert_eq!(r.rename("g", "x", false), Err(FileError::ReadOnly));
    assert_eq!(r.remove("d/f", false), Err(FileError::ReadOnly));
    assert_eq!(get(&mut r, "d/f"), b"one");
}

#[test]
fn rename_move_replace_and_remove_trees() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    let free = v.info().free;
    for dir in ["a", "a/inner", "b", "empty"] {
        v.mkdir(dir).unwrap();
    }
    put(&mut v, "a/inner/file", &pattern(5000, 1)).unwrap();
    put(&mut v, "b/other", b"other").unwrap();
    let version = v.stat("b/other").unwrap().version;
    // The same name, only its spelling, then a move and replacements.
    v.rename("a", "A", false).unwrap();
    assert_eq!(v.list("", None, 9).unwrap()[0].name, "A");
    assert_eq!(v.stat("b/other").unwrap().version, version);
    v.rename("A", "a", false).unwrap();
    v.rename("a", "a", false).unwrap();
    v.rename("a/inner", "b/moved", false).unwrap();
    assert_eq!(get(&mut v, "b/moved/file"), pattern(5000, 1));
    assert_eq!(v.stat("a/inner"), Err(FileError::NotFound));
    v.rename("b/other", "b/moved/file", true).unwrap();
    assert_eq!(get(&mut v, "b/moved/file"), b"other");
    assert_eq!(v.rename("a", "b", true), Err(FileError::NotEmpty));
    v.rename("b/moved", "empty", true).unwrap();
    assert_eq!(get(&mut v, "empty/file"), b"other");
    let (mut medium, _) = v.unmount();
    // `..` of the moved directory included.
    assert_eq!(check(&mut *medium), Ok(()));
    let mut v = mount(medium, false);
    for name in ["a", "b", "empty"] {
        v.remove(name, true).unwrap();
    }
    assert_eq!(v.list("", None, 9), Ok(vec![]));
    assert_eq!(v.info().free, free);
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
}

#[test]
fn appends_go_to_the_disk_in_any_pieces() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    let data = pattern(70_000, 4);
    for (n, piece) in [1, 7, 511, 512, 513, 4096, 70_000].into_iter().enumerate() {
        let path = format!("by-{n}");
        let id = v.create(&path, None, false).unwrap();
        // Small pieces only need a short file to cross the boundaries.
        let len = data.len().min(piece * 100);
        let mut at = 0;
        for part in data[..len].chunks(piece) {
            v.write_at(id, at, part).unwrap();
            at += part.len() as u64;
        }
        let free = v.info().free;
        assert_eq!(v.stat(&path), Err(FileError::NotFound));
        v.commit(id, None).unwrap();
        assert!(v.info().free >= free - 1024);
        assert_eq!(get(&mut v, &path), data[..len]);
    }
    // All or nothing when the disk is full.
    let room = v.info().free;
    let id = v.create("fill", None, false).unwrap();
    v.write_at(id, 0, &data).unwrap();
    let big = vec![1; room as usize];
    assert_eq!(v.write_at(id, 70_000, &big), Err(FileError::Full));
    v.write_at(id, 70_000, b"still fine").unwrap();
    v.commit(id, None).unwrap();
    assert_eq!(v.stat("fill").unwrap().size, 70_010);
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
}

#[test]
fn an_open_write_keeps_the_disk_dirty_and_survives_a_full_one() {
    let disk = Sparse::formatted(34 << 20);
    let mut v = mount(disk.medium(), false);
    let id = v.create("open", None, false).unwrap();
    v.write_at(id, 0, &pattern(9000, 2)).unwrap();
    // Other changes do not mark it clean...
    put(&mut v, "other", b"x").unwrap();
    v.mkdir("d").unwrap();
    assert_eq!(
        check(&mut disk.clone()),
        Err(crate::Damage("marked as not cleanly unmounted"))
    );
    // ...and the recovery after a full disk leaves its clusters alone.
    let mut n = 0;
    while v.mkdir(&format!("d/{n}")).is_ok() && n < 20 {
        n += 1;
    }
    let rest = v.info().free as usize - 2048;
    put(&mut v, "rest", &vec![3; rest]).unwrap();
    while v.mkdir(&format!("d/more-{n}")).is_ok() {
        n += 1;
    }
    v.remove("rest", false).unwrap();
    v.commit(id, None).unwrap();
    assert_eq!(get(&mut v, "open"), pattern(9000, 2));
    assert_eq!(check(&mut disk.clone()), Ok(()));
    let id = v.create("dropped", None, false).unwrap();
    v.write_at(id, 0, &[1; 9000]).unwrap();
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
}

#[test]
fn disk_writes_replace_abort_expire_and_fill() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    put(&mut v, "f", b"old").unwrap();
    let before = v.stat("f").unwrap().version;
    let id = v.create("f", None, true).unwrap();
    v.write_at(id, 0, b"new").unwrap();
    assert_eq!(v.create("F", None, true), Err(FileError::Busy));
    assert_eq!(v.remove("f", false), Err(FileError::Busy));
    assert_eq!(get(&mut v, "f"), b"old");
    assert_eq!(v.commit(id, Some(&[0; 32])), Err(FileError::Digest));
    assert_eq!(v.writes(), []);
    put(&mut v, "f", b"newer").unwrap();
    assert!(v.stat("f").unwrap().version > before);
    assert_eq!(get(&mut v, "f"), b"newer");

    let id = v.create("g", Some(5), false).unwrap();
    assert_eq!(v.commit(id, None), Err(FileError::BadOffset));
    assert_eq!(v.expire(0, 10), 0);
    assert_eq!(v.expire(10, 10), 1);
    assert_eq!(v.progress(id), Err(FileError::NotFound));

    // Reservations count, clusters and all; then fill it to the last one.
    let free = v.info().free;
    let id = v.create("half", Some(free / 2), false).unwrap();
    assert_eq!(
        v.create("other", Some(free / 2 + 1), false),
        Err(FileError::Full)
    );
    v.abort(id);
    let mut n = 0;
    while put(&mut v, &format!("fill{n}"), &pattern(4 << 20, n)).is_ok() {
        n += 1;
    }
    assert!(n > 5);
    let rest = v.info().free.saturating_sub(1024) as usize;
    put(&mut v, "last", &pattern(rest, 1)).unwrap();
    let id = v.create("over", None, false).unwrap();
    assert_eq!(v.write_at(id, 0, &[1; 8192]), Err(FileError::Full));
    v.abort(id);
    v.mkdir("after").ok();
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
}

#[test]
fn offsets_above_four_gib_do_not_wrap() {
    let disk = Sparse::formatted(8 << 30);
    let (_, _, data_start, cluster) = disk.layout();
    // Mark as bad everything below the 5 GiB point, so files land above it.
    let first = ((5u64 << 30) - data_start) / cluster + 2;
    let (fat, second, ..) = disk.layout();
    for fat in [fat, second] {
        let bad: Vec<u8> = (3..first)
            .flat_map(|_| 0x0fff_fff7u32.to_le_bytes())
            .collect();
        disk.patch(fat + 12, &bad);
    }
    let mut v = mount(disk.medium(), false);
    let data = pattern(100_000, 5);
    put(&mut v, "high.bin", &data).unwrap();
    assert_eq!(get(&mut v, "high.bin"), data);
    let lba = (data_start + (first - 2) * cluster) / BLOCK as u64;
    assert!(lba * BLOCK as u64 >= 5 << 30);
    assert_eq!(disk.block(lba)[..], data[..BLOCK]);
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
}

#[test]
fn an_exfat_volume_is_readable_but_not_vouched_for() {
    let disk = Sparse::new(32 << 20);
    let patch = disk.clone();
    fs_exfat::builder::build(32 << 20, None, &[], |at, bytes| {
        patch.patch(at, bytes);
        Ok::<_, ()>(())
    })
    .unwrap();
    assert!(check(&mut disk.clone()).is_err());
    let mut v = mount(disk.medium(), false);
    assert_eq!(v.list("", None, 10).unwrap(), []);
    assert_eq!(v.create("x", None, false), Err(FileError::ReadOnly));
}

#[test]
fn a_file_a_computer_named_with_a_space_is_listed() {
    let disk = Sparse::formatted(40 << 20);
    let (_, _, data, _) = disk.layout();
    // `my file.txt` as macOS writes it: one long-name entry and its alias.
    let alias = *b"MYFILE~1TXT";
    let sum = alias
        .iter()
        .fold(0u8, |s, &b| s.rotate_right(1).wrapping_add(b));
    let mut raw = [0u8; 64];
    raw[0] = 0x41;
    raw[11] = 0x0f;
    raw[13] = sum;
    let mut units = "my file.txt".encode_utf16().chain([0, 0xffff]);
    for at in [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30] {
        raw[at..at + 2].copy_from_slice(&units.next().unwrap_or(0xffff).to_le_bytes());
    }
    raw[32..43].copy_from_slice(&alias);
    // Slot 0 has the volume's label.
    disk.patch(data + 32, &raw);
    let v = mount(disk.medium(), false);
    assert_eq!(v.list("", None, 10).unwrap()[0].name, "my file.txt");
    assert_eq!(v.stat("MY FILE.TXT").unwrap().name, "my file.txt");
    // As on a computer, the short name opens it too.
    assert_eq!(v.stat("myfile~1.txt").unwrap().name, "my file.txt");
    // A wrong checksum, or parts out of order: the short name stands in.
    for (at, value) in [(13, sum ^ 1), (0, 0x42)] {
        disk.patch(data + 32 + at, &[value]);
        assert_eq!(v.list("", None, 10).unwrap()[0].name, "MYFILE~1.TXT");
        disk.patch(data + 32, &raw[..32]);
    }
}

#[test]
fn every_long_name_a_computer_writes() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    let long = "n".repeat(255);
    let names = [
        "my file & more.gguf",
        "Ünïcode Ærø",
        "ΑΒΓ δοκιμή",
        "Привет мир",
        "模型 三",
        "🚀 rocket 🧪.bin",
        "  leading",
        "a+b,c;d=e[f]'g",
        "._hidden",
        "B0000000.TXT",
        &long,
    ];
    for (n, name) in names.iter().enumerate() {
        put(&mut v, name, name.as_bytes()).unwrap_or_else(|e| panic!("{n}: {e:?}"));
    }
    for (stored, asked) in [
        ("Ünïcode Ærø", "üNÏCODE æRØ"),
        ("ΑΒΓ δοκιμή", "αβγ ΔΟΚΙΜΉ"),
        ("Привет мир", "ПРИВЕТ МИР"),
    ] {
        assert_eq!(v.stat(asked).unwrap().name, stored);
        assert_eq!(v.create(asked, None, false), Err(FileError::Exists));
    }
    // Composed and decomposed are two names.
    put(&mut v, "é", b"1").unwrap();
    put(&mut v, "e\u{301}", b"2").unwrap();
    assert_eq!(get(&mut v, "é"), b"1");
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
    let mut v = mount(medium, false);
    assert_eq!(v.list("", None, 99).unwrap().len(), names.len() + 2);
    for name in names {
        assert_eq!(get(&mut v, name), name.as_bytes(), "{name}");
    }
    // What the chats and the model store see is as it was.
    let (medium, _) = v.unmount();
    drop(medium);
    let mut bytes = vec![0; 40 << 20];
    let mut copy = disk.clone();
    for (lba, block) in bytes.chunks_exact_mut(BLOCK).enumerate() {
        copy.read_blocks(lba as u64, block).unwrap();
    }
    let device = block_device::MemBlockDevice::new(&mut bytes, 512);
    let mut old = fs_mount::mount_auto(device).unwrap();
    use storage_api::FileStore;
    let shown: Vec<_> = old.list("").unwrap().into_iter().map(|e| e.name).collect();
    assert_eq!(shown, ["._hidden", "B0000000.TXT", &long]);
}

/// Writes images for `fsck_msdos -n` when `FILE_SHARE_IMAGES` names a
/// directory; does nothing otherwise.
#[test]
fn images_for_fsck() {
    let Ok(dir) = std::env::var("FILE_SHARE_IMAGES") else {
        return;
    };
    for (name, mib, fill) in [("empty", 34, false), ("used", 40, true), ("big", 300, true)] {
        let disk = Sparse::formatted(mib << 20);
        let mut v = mount(disk.medium(), false);
        if fill {
            populate(&mut v);
            // What only long names, renames and removals leave behind.
            v.mkdir("Ünïcode folder").unwrap();
            put(&mut v, "Ünïcode folder/模型 🚀.gguf", &pattern(9000, 5)).unwrap();
            put(&mut v, &("long ".repeat(50) + "end"), b"x").unwrap();
            v.rename("models/small", "Ünïcode folder/moved", false)
                .unwrap();
            v.rename("README.TXT", "models/read me", false).unwrap();
            v.mkdir("gone").unwrap();
            put(&mut v, "gone/file", b"y").unwrap();
            v.remove("gone", true).unwrap();
        }
        drop(v.unmount());
        save(
            &disk,
            &std::path::Path::new(&dir).join(format!("{name}.img")),
        );
    }
}

fn save(disk: &Sparse, path: &std::path::Path) {
    let file = std::fs::File::create(path).unwrap();
    file.set_len(disk.blocks * BLOCK as u64).unwrap();
    for (&lba, block) in disk.data.lock().unwrap().iter() {
        std::os::unix::fs::FileExt::write_all_at(&file, block, lba * BLOCK as u64).unwrap();
    }
}

fn load(path: &std::path::Path) -> Sparse {
    let bytes = std::fs::read(path).unwrap();
    let mut disk = Sparse::new(bytes.len() as u64);
    for (lba, block) in bytes.chunks_exact(BLOCK).enumerate() {
        disk.write_blocks(lba as u64, block).unwrap();
    }
    disk
}

/// Reads an image that macOS wrote, named by `FILE_SHARE_MAC_IMAGE`, prints
/// each file with its SHA-256, changes it and saves it beside, for macOS to
/// read again. Does nothing otherwise.
#[test]
fn an_image_that_macos_wrote() {
    let Ok(path) = std::env::var("FILE_SHARE_MAC_IMAGE") else {
        return;
    };
    let disk = load(std::path::Path::new(&path));
    std::println!("CHECK {:?}", check(&mut disk.clone()));
    let mut v = mount(disk.medium(), check(&mut disk.clone()).is_err());
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for e in v.list(&dir, None, 999).unwrap() {
            let name = if dir.is_empty() {
                e.name
            } else {
                format!("{dir}/{}", e.name)
            };
            if e.directory {
                std::println!("DIR\t{name}");
                dirs.push(name);
            } else {
                let mut hash = crate::sha256::Sha256::new();
                hash.update(&get(&mut v, &name));
                let hex: String = hash.finish().iter().map(|b| format!("{b:02x}")).collect();
                std::println!("FILE\t{name}\t{hex}");
            }
        }
    }
    v.mkdir("from the device").unwrap();
    put(&mut v, "from the device/новый 🧪.bin", &pattern(100_000, 6)).unwrap();
    v.rename("with space", "from the device/moved by it", false)
        .unwrap();
    v.rename("top file.txt", "from the device/Top File.txt", false)
        .unwrap();
    v.remove("to be removed by the device", true).unwrap();
    let (mut medium, _) = v.unmount();
    assert_eq!(check(&mut *medium), Ok(()));
    save(&disk, std::path::Path::new(&format!("{path}.back")));
}

mod power;
mod random;

#[test]
fn a_version_changes_with_its_entry_and_no_other() {
    let disk = Sparse::formatted(40 << 20);
    let mut v = mount(disk.medium(), false);
    for dir in ["a", "a/in", "b"] {
        v.mkdir(dir).unwrap();
    }
    for file in ["a/in/f", "b/f", "still", "x~1"] {
        put(&mut v, file, b"12345").unwrap();
    }
    let of = |v: &DiskVolume, path: &str| v.stat(path).unwrap().version;
    let all = |v: &DiskVolume| ["", "a", "a/in", "b", "b/f", "still"].map(|p| of(v, p));
    // What is added or removed changes its directory, not what is beside it.
    let old = all(&v);
    put(&mut v, "b/new", b"1").unwrap();
    let new = all(&v);
    assert_eq!((&new[..3], &new[4..]), (&old[..3], &old[4..]));
    assert!(new[3] > old[3]);
    v.remove("b/new", false).unwrap();
    assert!(of(&v, "b") > new[3]);
    // The listing says the same, and in any spelling.
    assert_eq!(v.list("b", None, 9).unwrap()[0].version, of(&v, "B/F"));
    // Another file of the same size under an old name, by each way.
    let mut seen = std::vec![of(&v, "b/f")];
    let mut new_one = |v: &DiskVolume| {
        let version = of(v, "b/f");
        assert!(!seen.contains(&version));
        seen.push(version);
    };
    v.remove("b/f", false).unwrap();
    put(&mut v, "b/f", b"67890").unwrap();
    new_one(&v);
    v.rename("still", "b/f", true).unwrap();
    new_one(&v);
    v.remove("b", true).unwrap();
    v.rename("a/in", "b", false).unwrap();
    new_one(&v);
    v.rename("b", "c", false).unwrap();
    v.rename("c", "B", false).unwrap();
    new_one(&v);
    // A name that may be a short one changes with everything.
    let old = of(&v, "x~1");
    put(&mut v, "other", b"1").unwrap();
    assert!(of(&v, "x~1") > old);
    // More changes than are kept still never bring a version back.
    let old = of(&v, "b/f");
    for _ in 0..200 {
        put(&mut v, "other", b"1").unwrap();
        v.rename("other", "one more", true).unwrap();
        v.mkdir("d").unwrap();
        v.rename("d", "e", false).unwrap();
        v.remove("e", false).unwrap();
    }
    assert!(of(&v, "b/f") >= old);
}

#[test]
fn a_held_write_on_the_disk_is_read_back_and_expires() {
    let disk = Sparse::formatted(64 << 20);
    let mut v = DiskVolume::mount(disk.medium(), false)
        .map_err(|e| e.0)
        .unwrap();
    let data: alloc::vec::Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
    let id = v
        .create("part.gguf", Some(data.len() as u64), false)
        .unwrap();
    v.write_at(id, 0, &data[..70_001]).unwrap();
    let mut got = vec![0; 40_000];
    assert_eq!(v.read_staged(id, 7, 0, &mut got), Err(FileError::Busy));
    v.hold(id, 7).unwrap();
    assert_eq!(v.read_staged(id, 7, 60_000, &mut got), Ok(10_001));
    assert_eq!(got[..10_001], data[60_000..70_001]);
    assert_eq!(v.read_staged(id, 7, 70_001, &mut got), Ok(0));
    assert_eq!(
        v.read_staged(id, 7, 70_002, &mut got),
        Err(FileError::BadOffset)
    );
    assert_eq!(v.read_staged(id, 8, 0, &mut got), Err(FileError::Busy));
    // It is not a file yet.
    assert_eq!(v.stat("part.gguf"), Err(FileError::NotFound));

    assert_eq!(v.expire(0, 100), 0);
    v.hold(id, 7).unwrap();
    assert_eq!(v.expire(150, 100), 0);
    assert_eq!(v.expire(250, 100), 1);
    assert_eq!(v.read_staged(id, 7, 0, &mut got), Err(FileError::NotFound));
}
