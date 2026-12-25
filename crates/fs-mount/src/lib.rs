//! Unified mount over a `BlockDevice` (exFAT read-only unless
//! [`mount_writable`] is asked for): detect FAT32 or
//! exFAT from a single sector-0 read and delegate `FileStore` operations to
//! the selected filesystem. `no_std + alloc`, no `unsafe`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::vec;
use alloc::vec::Vec;
use block_device::{BlockDevice, BlockError};
use core::fmt;
use fs_exfat::ExFat;
pub use fs_exfat::{CheckReport, ExFatRw};
// For a caller that takes the FAT32 volume out of `AnyFs` to change it.
pub use fs_fat32::{fold, same_name, valid_name, Fat32, LongError, WriteHandle};
use storage_api::{DirEntry, FileStore, IoStats, StorageError, StoreInfo};

/// Filesystem kind selected by [`mount_auto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsKind {
    Fat32,
    ExFat,
}

impl FsKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fat32 => "fat32",
            Self::ExFat => "exfat",
        }
    }
}

impl fmt::Display for FsKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why automatic mounting failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MountError {
    /// Sector 0 carries neither a FAT32 BPB signature nor an exFAT signature.
    UnknownFilesystem,
    /// FAT32 was detected but mounting failed.
    Fat32(StorageError),
    /// exFAT was detected but mounting failed.
    ExFat(StorageError),
    /// Reading sector 0 from the block device failed.
    Device(BlockError),
}

impl fmt::Display for MountError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFilesystem => f.write_str("unknown filesystem (neither FAT32 nor exFAT)"),
            Self::Fat32(e) => write!(f, "FAT32 mount failed: {e}"),
            Self::ExFat(e) => write!(f, "exFAT mount failed: {e}"),
            Self::Device(e) => write!(f, "storage device error: {e}"),
        }
    }
}

/// A mounted volume whose concrete filesystem was chosen by [`mount_auto`].
#[derive(Debug)]
pub enum AnyFs<D> {
    Fat32(Fat32<D>),
    ExFat(ExFat<D>),
}

impl<D: BlockDevice> AnyFs<D> {
    pub const fn kind(&self) -> FsKind {
        match self {
            Self::Fat32(_) => FsKind::Fat32,
            Self::ExFat(_) => FsKind::ExFat,
        }
    }

    pub fn into_device(self) -> D {
        match self {
            Self::Fat32(fs) => fs.into_device(),
            Self::ExFat(fs) => fs.into_device(),
        }
    }
}

impl<D: BlockDevice> FileStore for AnyFs<D> {
    fn info(&mut self) -> StoreInfo {
        match self {
            Self::Fat32(fs) => fs.info(),
            Self::ExFat(fs) => fs.info(),
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        match self {
            Self::Fat32(fs) => fs.list(dir),
            Self::ExFat(fs) => fs.list(dir),
        }
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        match self {
            Self::Fat32(fs) => fs.size(path),
            Self::ExFat(fs) => fs.size(path),
        }
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        match self {
            Self::Fat32(fs) => fs.read_at(path, offset, buf),
            Self::ExFat(fs) => fs.read_at(path, offset, buf),
        }
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        match self {
            Self::Fat32(fs) => fs.write_atomic(path, data),
            Self::ExFat(fs) => fs.write_atomic(path, data),
        }
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        match self {
            Self::Fat32(fs) => fs.remove(path),
            Self::ExFat(fs) => fs.remove(path),
        }
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        match self {
            Self::Fat32(fs) => fs.create_dir_all(dir),
            Self::ExFat(fs) => fs.create_dir_all(dir),
        }
    }

    fn io_stats(&self) -> Option<IoStats> {
        match self {
            Self::Fat32(fs) => fs.io_stats(),
            Self::ExFat(fs) => fs.io_stats(),
        }
    }

    fn refresh(&mut self) -> Result<(), StorageError> {
        match self {
            Self::Fat32(fs) => fs.refresh(),
            Self::ExFat(fs) => fs.refresh(),
        }
    }
}

/// A volume mounted for writing, chosen by [`mount_writable`].
#[derive(Debug)]
pub enum WritableFs<D> {
    Fat32(Fat32<D>),
    ExFat(ExFatRw<D>),
}

/// [`mount_auto`] for a caller that means to write. Nothing else in this crate
/// makes an exFAT volume writable. A read-only device is refused, and so is a
/// dirty or inconsistent exFAT volume (see [`ExFatRw::recover`]); a dirty
/// FAT32 volume is recovered by its mount.
pub fn mount_writable<D: BlockDevice>(mut device: D) -> Result<WritableFs<D>, MountError> {
    let info = device.info();
    if info.read_only {
        return Err(MountError::Device(BlockError::ReadOnly));
    }
    let size = info.block_size.max(512) as usize;
    let mut sector = vec![0u8; size];
    device
        .read_blocks(0, &mut sector[..size])
        .map_err(MountError::Device)?;
    match probe_kind(&sector) {
        Some(FsKind::Fat32) => Fat32::mount(device)
            .map(WritableFs::Fat32)
            .map_err(MountError::Fat32),
        Some(FsKind::ExFat) => ExFatRw::mount(device)
            .map(WritableFs::ExFat)
            .map_err(MountError::ExFat),
        None => Err(MountError::UnknownFilesystem),
    }
}

impl<D: BlockDevice> WritableFs<D> {
    pub const fn kind(&self) -> FsKind {
        match self {
            Self::Fat32(_) => FsKind::Fat32,
            Self::ExFat(_) => FsKind::ExFat,
        }
    }

    pub fn into_device(self) -> D {
        match self {
            Self::Fat32(fs) => fs.into_device(),
            Self::ExFat(fs) => fs.into_device(),
        }
    }

    fn store(&mut self) -> &mut dyn FileStore {
        match self {
            Self::Fat32(fs) => fs,
            Self::ExFat(fs) => fs,
        }
    }
}

impl<D: BlockDevice> FileStore for WritableFs<D> {
    fn info(&mut self) -> StoreInfo {
        self.store().info()
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.store().list(dir)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.store().size(path)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.store().read_at(path, offset, buf)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        self.store().write_atomic(path, data)
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        self.store().remove(path)
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        self.store().create_dir_all(dir)
    }

    fn io_stats(&self) -> Option<IoStats> {
        match self {
            Self::Fat32(fs) => fs.io_stats(),
            Self::ExFat(fs) => fs.io_stats(),
        }
    }

    fn refresh(&mut self) -> Result<(), StorageError> {
        self.store().refresh()
    }
}

/// Two volumes seen as one, read-only. A file that both have is the first's.
#[derive(Debug)]
pub struct Overlay<A, B> {
    pub first: A,
    pub second: Option<B>,
}

impl<A: FileStore, B: FileStore> Overlay<A, B> {
    /// The answer of the first volume unless it does not have `path`.
    fn either<R>(
        &mut self,
        mut a: impl FnMut(&mut A) -> Result<R, StorageError>,
        b: impl FnOnce(&mut B) -> Result<R, StorageError>,
    ) -> Result<R, StorageError> {
        match (a(&mut self.first), &mut self.second) {
            (Err(StorageError::NotFound), Some(second)) => b(second),
            (answer, _) => answer,
        }
    }
}

impl<A: FileStore, B: FileStore> FileStore for Overlay<A, B> {
    fn info(&mut self) -> StoreInfo {
        let first = self.first.info();
        let second = self.second.as_mut().map(|s| s.info());
        let add = |a: Option<u64>, b: Option<Option<u64>>| match b {
            Some(b) => a?.checked_add(b?),
            None => a,
        };
        StoreInfo {
            total_bytes: add(first.total_bytes, second.map(|s| s.total_bytes)),
            free_bytes: add(first.free_bytes, second.map(|s| s.free_bytes)),
            read_only: true,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        let mut all = match self.first.list(dir) {
            Err(StorageError::NotFound) if self.second.is_some() => None,
            other => Some(other?),
        };
        let more = match self.second.as_mut().map(|s| s.list(dir)) {
            None | Some(Err(StorageError::NotFound)) => None,
            Some(other) => Some(other?),
        };
        for entry in more.into_iter().flatten() {
            let all = all.get_or_insert_with(Vec::new);
            // Both file systems ignore the case of a name.
            if !all.iter().any(|e| e.name.eq_ignore_ascii_case(&entry.name)) {
                all.try_reserve(1)
                    .map_err(|_| StorageError::QuotaExceeded)?;
                all.push(entry);
            }
        }
        all.ok_or(StorageError::NotFound)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.either(|a| a.size(path), |b| b.size(path))
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        match (self.first.read_at(path, offset, buf), &mut self.second) {
            (Err(StorageError::NotFound), Some(second)) => second.read_at(path, offset, buf),
            (answer, _) => answer,
        }
    }

    fn write_atomic(&mut self, _path: &str, _data: &[u8]) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn remove(&mut self, _path: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn create_dir_all(&mut self, _dir: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn io_stats(&self) -> Option<IoStats> {
        let second = self.second.as_ref().and_then(|s| s.io_stats());
        match (self.first.io_stats(), second) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            (a, b) => a.or(b),
        }
    }

    fn refresh(&mut self) -> Result<(), StorageError> {
        self.first.refresh()?;
        self.second.as_mut().map_or(Ok(()), |s| s.refresh())
    }
}

/// True when sector 0 carries a FAT32 BPB signature (`"FAT32   "` at offset
/// 82 and `0x55AA` at 510). Does not validate the rest of the BPB.
pub fn fat32_probe(sector0: &[u8]) -> bool {
    sector0.len() >= 512 && &sector0[82..90] == b"FAT32   " && sector0[510..512] == [0x55, 0xAA]
}

/// Classify a sector-0 image by boot signature without mounting it.
pub fn probe_kind(sector0: &[u8]) -> Option<FsKind> {
    if fs_exfat::probe(sector0) {
        Some(FsKind::ExFat)
    } else if fat32_probe(sector0) {
        Some(FsKind::Fat32)
    } else {
        None
    }
}

/// Read sector 0 once, pick FAT32 or exFAT by signature, and mount it.
pub fn mount_auto<D: BlockDevice>(mut device: D) -> Result<AnyFs<D>, MountError> {
    let info = device.info();
    let block_size = info.block_size as usize;
    if !(512..=4096).contains(&block_size) {
        return Err(MountError::Device(BlockError::BadBuffer));
    }
    let mut sector = vec![0u8; block_size];
    device
        .read_blocks(0, &mut sector)
        .map_err(MountError::Device)?;
    match probe_kind(&sector) {
        Some(FsKind::ExFat) => match ExFat::mount(device) {
            Ok(fs) => Ok(AnyFs::ExFat(fs)),
            Err(error) => Err(MountError::ExFat(error)),
        },
        Some(FsKind::Fat32) => match Fat32::mount(device) {
            Ok(fs) => Ok(AnyFs::Fat32(fs)),
            Err(error) => Err(MountError::Fat32(error)),
        },
        None => Err(MountError::UnknownFilesystem),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::ToString;
    use block_device::{Fault, MemBlockDevice};
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bmllm-fs-mount-test-{}-{}",
            std::process::id(),
            name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn an_overlay_shows_both_volumes_and_prefers_the_first() {
        let dir = temp_dir("overlay");
        let image = |name: &str, files: &[(&str, &[u8])]| {
            let list = files
                .iter()
                .enumerate()
                .map(|(i, (guest, data))| {
                    let host = dir.join(format!("{name}{i}"));
                    fs::write(&host, data).unwrap();
                    (host, guest.to_string())
                })
                .collect::<Vec<_>>();
            let raw = dir.join(name);
            mkdisk::build_image(&raw, Some(40), &list).unwrap();
            fs::read(raw).unwrap()
        };
        let mut a = image(
            "a",
            &[("models/one.gguf", b"one"), ("models/both.gguf", b"A")],
        );
        let mut b = image(
            "b",
            &[
                ("models/two.gguf", b"two"),
                ("models/both.gguf", b"BB"),
                ("extra/x.bin", b"x"),
            ],
        );
        let mount = |bytes| mount_auto(MemBlockDevice::new(bytes, 512)).unwrap();
        let mut s = Overlay {
            first: mount(&mut a),
            second: Some(mount(&mut b)),
        };
        let mut names: Vec<_> = s
            .list("models")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        names.sort();
        assert_eq!(names, ["both.gguf", "one.gguf", "two.gguf"]);
        assert_eq!(s.list("extra").unwrap().len(), 1);
        assert_eq!(s.list("none").unwrap_err(), StorageError::NotFound);
        assert_eq!(s.read_all("models/one.gguf").unwrap(), b"one");
        assert_eq!(s.read_all("models/two.gguf").unwrap(), b"two");
        assert_eq!(s.read_all("models/both.gguf").unwrap(), b"A");
        assert_eq!(s.size("models/three.gguf"), Err(StorageError::NotFound));
        assert_eq!(s.write_atomic("n", b"x"), Err(StorageError::ReadOnly));
        assert_eq!(s.remove("models/two.gguf"), Err(StorageError::ReadOnly));
        s.refresh().unwrap();
        // A damaged first volume is an error, not a reason to look further.
        let mut s = Overlay {
            first: Broken,
            second: s.second,
        };
        assert!(matches!(
            s.size("models/two.gguf"),
            Err(StorageError::Corrupt(_))
        ));
        assert!(matches!(s.list("models"), Err(StorageError::Corrupt(_))));
        fs::remove_dir_all(dir).unwrap();
    }

    struct Broken;
    impl FileStore for Broken {
        fn info(&mut self) -> StoreInfo {
            StoreInfo {
                total_bytes: None,
                free_bytes: None,
                read_only: true,
            }
        }
        fn list(&mut self, _: &str) -> Result<Vec<DirEntry>, StorageError> {
            Err(StorageError::Corrupt("test"))
        }
        fn size(&mut self, _: &str) -> Result<u64, StorageError> {
            Err(StorageError::Corrupt("test"))
        }
        fn read_at(&mut self, _: &str, _: u64, _: &mut [u8]) -> Result<usize, StorageError> {
            Err(StorageError::Corrupt("test"))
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

    #[test]
    fn mounts_fat32_image_and_reads_files() {
        let dir = temp_dir("fat32");
        let host = dir.join("model.gguf");
        let payload: Vec<u8> = (0..4096usize).map(|i| (i as u8).wrapping_mul(13)).collect();
        fs::write(&host, &payload).unwrap();
        let image = dir.join("disk.raw");
        let files = vec![(host.clone(), "models/test.gguf".to_string())];
        mkdisk::build_image(&image, Some(40), &files).unwrap();
        let mut bytes = fs::read(&image).unwrap();
        let mut fs = mount_auto(MemBlockDevice::new(&mut bytes, 512)).unwrap();
        assert_eq!(fs.kind(), FsKind::Fat32);
        assert_eq!(fs.kind().as_str(), "fat32");
        assert_eq!(fs.list("models").unwrap().len(), 1);
        assert_eq!(fs.read_all("models/test.gguf").unwrap(), payload);
        assert!(matches!(fs.write_atomic("new.bin", b"x"), Ok(())));
        let _ = fs.into_device();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn selects_exfat_path_from_signature_and_reports_mount_error() {
        let mut bytes = vec![0u8; 64 * 1024];
        bytes[3..11].copy_from_slice(b"EXFAT   ");
        bytes[510..512].copy_from_slice(&[0x55, 0xAA]);
        let err = mount_auto(MemBlockDevice::new(&mut bytes, 512)).unwrap_err();
        // The signature selects the exFAT path; malformed geometry is rejected
        // as an exFAT mount error, not as an unknown filesystem.
        assert_eq!(
            err,
            MountError::ExFat(StorageError::Corrupt("exFAT boot signature"))
        );
        assert!(err.to_string().starts_with("exFAT mount failed:"));
    }

    #[test]
    fn mounts_exfat_image_and_reports_read_only_writes() {
        let dir = temp_dir("exfat");
        let host = dir.join("model.gguf");
        let payload: Vec<u8> = (0..8192usize).map(|i| (i as u8).wrapping_mul(7)).collect();
        fs::write(&host, &payload).unwrap();
        let image = dir.join("disk.raw");
        let files = vec![(host.clone(), "models/test.gguf".to_string())];
        mkdisk::build_exfat_image(&image, Some(32), &files).unwrap();
        let mut bytes = fs::read(&image).unwrap();
        let mut fs = mount_auto(MemBlockDevice::new(&mut bytes, 512)).unwrap();
        assert_eq!(fs.kind(), FsKind::ExFat);
        assert_eq!(fs.kind().as_str(), "exfat");
        assert_eq!(fs.list("models").unwrap().len(), 1);
        assert_eq!(fs.read_all("models/test.gguf").unwrap(), payload);
        assert!(fs.info().read_only);
        assert_eq!(
            fs.write_atomic("new.bin", b"x"),
            Err(StorageError::ReadOnly)
        );
        assert_eq!(fs.remove("models/test.gguf"), Err(StorageError::ReadOnly));
        assert_eq!(fs.create_dir_all("newdir"), Err(StorageError::ReadOnly));
        let _ = fs.into_device();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fat32_signature_with_corrupt_bpb_returns_fat32_error() {
        let mut bytes = vec![0u8; 64 * 1024];
        bytes[82..90].copy_from_slice(b"FAT32   ");
        bytes[510..512].copy_from_slice(&[0x55, 0xAA]);
        let err = mount_auto(MemBlockDevice::new(&mut bytes, 512)).unwrap_err();
        assert!(matches!(err, MountError::Fat32(_)), "{err:?}");
    }

    #[test]
    fn unknown_filesystem_and_device_error() {
        let mut zero = vec![0u8; 4096];
        assert_eq!(
            mount_auto(MemBlockDevice::new(&mut zero, 512)).unwrap_err(),
            MountError::UnknownFilesystem
        );
        let mut timed = vec![0u8; 4096];
        let mut dev = MemBlockDevice::new(&mut timed, 512);
        dev.inject(Fault::TimeoutAfter { ops: 0 });
        assert_eq!(
            mount_auto(dev).unwrap_err(),
            MountError::Device(BlockError::Timeout)
        );
    }

    #[test]
    fn rejects_unsupported_block_size() {
        let mut small = vec![0u8; 1024];
        assert_eq!(
            mount_auto(MemBlockDevice::new(&mut small, 256)).unwrap_err(),
            MountError::Device(BlockError::BadBuffer)
        );
    }
}
