//! [`Volume`] over `fs-mount`.
//!
//! FAT32 is used as a computer uses it: long names, directories, renames, and
//! files written straight to the disk. exFAT is only read, and of it only
//! names of ASCII letters, digits, `.`, `_` and `-` are seen.

use super::Medium;
use crate::writes::Table;
use crate::{
    check_path, version, Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId,
};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use block_device::{BlockDevice, BlockError, BlockInfo, Lba};
use core::cell::RefCell;
use fs_mount::{fold, mount_auto, same_name, valid_name, AnyFs, FsKind, LongError, WriteHandle};
use storage_api::{validate_path, DirEntry, FileStore, StorageError};

const MAX_WRITES: usize = 4;
/// Versions remembered for single files before all are renewed.
const MAX_VERSIONS: usize = 256;
/// The largest file FAT32 has.
const MAX_FILE: u64 = u32::MAX as u64;

/// The medium as the filesystem sees it.
struct Dev {
    medium: Medium,
    read_only: bool,
}

impl BlockDevice for Dev {
    fn info(&self) -> BlockInfo {
        let mut info = self.medium.info();
        info.read_only |= self.read_only;
        info
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.medium.read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        self.medium.write_blocks(lba, buf)
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        self.medium.flush()
    }
}

/// A borrowed, read-only look, to try a mount without giving the medium up.
struct Look<'a>(&'a mut Medium);

impl BlockDevice for Look<'_> {
    fn info(&self) -> BlockInfo {
        let mut info = self.0.info();
        info.read_only = true;
        info
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.0.read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, _: Lba, _: &[u8]) -> Result<(), BlockError> {
        Err(BlockError::ReadOnly)
    }
}

fn file_error(error: StorageError) -> FileError {
    match error {
        StorageError::NotFound => FileError::NotFound,
        StorageError::BadPath => FileError::BadPath,
        StorageError::QuotaExceeded => FileError::Full,
        StorageError::ReadOnly | StorageError::Unsupported => FileError::ReadOnly,
        StorageError::Corrupt(_) => FileError::Corrupt,
        StorageError::Device(_) => FileError::Io,
    }
}

fn long_error(error: LongError) -> FileError {
    match error {
        LongError::BadPath => FileError::BadPath,
        LongError::NotFound | LongError::NoWrite => FileError::NotFound,
        LongError::NoParent => FileError::NoParent,
        LongError::Exists => FileError::Exists,
        LongError::NotEmpty => FileError::NotEmpty,
        LongError::WrongKind => FileError::WrongKind,
        LongError::Full => FileError::Full,
        LongError::ReadOnly => FileError::ReadOnly,
        LongError::Volume(error) => file_error(error),
    }
}

/// The path as FAT compares it.
fn folded(path: &str) -> String {
    path.chars().map(fold).collect()
}

/// A mounted disk.
pub struct DiskVolume {
    /// Behind a cell because the filesystem caches as it reads and
    /// [`Volume::stat`] takes `&self`.
    fs: RefCell<AnyFs<Dev>>,
    read_only: bool,
    /// Bytes in a cluster, for what a file will really take.
    cluster: u64,
    /// The medium's own geometry and policy.
    medium: BlockInfo,
    /// The version of everything that has no newer one in the two below.
    mounted: u64,
    /// Of one file or directory, by its [`folded`] path.
    changed: BTreeMap<String, u64>,
    /// Of a directory and all in it: it came there by a rename.
    trees: BTreeMap<String, u64>,
    /// Of the last change of anything.
    latest: u64,
    writes: Table<WriteHandle>,
}

impl core::fmt::Debug for DiskVolume {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "DiskVolume(read_only: {})", self.read_only)
    }
}

impl DiskVolume {
    /// Mounts the medium, or gives it back. Read-write, a FAT32 volume that is
    /// marked dirty is repaired by the filesystem: [`crate::check`] it first.
    pub fn mount(mut medium: Medium, read_only: bool) -> Result<Self, (FileError, Medium)> {
        if let Err(error) = mount_auto(Look(&mut medium)).map(drop) {
            return Err((mount_error(error), medium));
        }
        let info = medium.info();
        let read_only = read_only || info.read_only;
        let cluster = match cluster_bytes(&mut medium) {
            Ok(bytes) => bytes,
            Err(error) => return Err((error, medium)),
        };
        // The medium went through this mount a moment ago, so failing now
        // means that it died in between; there is then nothing to give back.
        let dev = Dev { medium, read_only };
        match mount_auto(dev) {
            Ok(fs) => Ok(Self {
                read_only: read_only || fs.kind() == FsKind::ExFat,
                cluster,
                medium: info,
                fs: RefCell::new(fs),
                mounted: version::next(),
                changed: BTreeMap::new(),
                trees: BTreeMap::new(),
                latest: version::next(),
                writes: Table::new(),
            }),
            Err(error) => Err((mount_error(error), Box::new(Gone))),
        }
    }

    pub(crate) fn medium_info(&self) -> BlockInfo {
        self.medium
    }

    /// Unmounts and flushes. Open writes are aborted.
    pub fn unmount(mut self) -> (Medium, Result<(), FileError>) {
        while let Some(id) = self.writes.list.first().map(|w| w.id) {
            self.abort(id);
        }
        let mut medium = self.fs.into_inner().into_device().medium;
        let flushed = medium.flush().map_err(|_| FileError::Io);
        (medium, flushed)
    }

    pub fn expire(&mut self, now_ms: u64, idle_ms: u64) -> usize {
        let gone = self.writes.expired(now_ms, idle_ms);
        for write in &gone {
            self.give_back(write.data);
        }
        gone.len()
    }

    fn give_back(&mut self, handle: WriteHandle) {
        if let AnyFs::Fat32(fs) = self.fs.get_mut() {
            // A failure leaves lost clusters, which the next check reports.
            let _ = fs.write_abort(handle);
        }
    }

    fn writable(&self) -> Result<(), FileError> {
        if self.read_only {
            return Err(FileError::ReadOnly);
        }
        Ok(())
    }

    /// The FAT32 volume of a disk that may be changed.
    fn fat(&mut self) -> Result<&mut fs_mount::Fat32<impl BlockDevice>, FileError> {
        self.writable()?;
        match self.fs.get_mut() {
            AnyFs::Fat32(fs) => Ok(fs),
            AnyFs::ExFat(_) => Err(FileError::ReadOnly),
        }
    }

    fn version(&self, path: &str) -> u64 {
        // Perhaps a short 8.3 name, whose long one is what was noted.
        if path.contains('~') {
            return self.latest;
        }
        let path = folded(path);
        let ends = path.match_indices('/').map(|(at, _)| at);
        let trees = ends
            .chain([path.len()])
            .filter_map(|end| self.trees.get(&path[..end]));
        let own = self.changed.get(&path);
        trees.chain(own).copied().fold(self.mounted, u64::max)
    }

    /// A new version for the entry at `path` and for the directory it is in.
    /// What was removed needs none: whatever comes to its name gets one.
    fn touch(&mut self, path: &str) {
        if self.changed.len() + self.trees.len() + 2 > MAX_VERSIONS {
            self.changed.clear();
            self.trees.clear();
            self.mounted = version::next();
        }
        self.latest = version::next();
        let parent = crate::ram::split(path).0;
        for changed in [path, parent] {
            self.changed.insert(folded(changed), self.latest);
        }
    }

    fn entry(&self, path: &str, found: DirEntry) -> Entry {
        Entry {
            version: self.version(path),
            name: found.name,
            directory: found.is_dir,
            size: found.size,
            busy: false,
        }
    }

    /// The entry at a checked path. A name the filesystem cannot hold is
    /// simply not there.
    fn find(&self, path: &str) -> Result<Entry, FileError> {
        if path.is_empty() {
            return Ok(Entry {
                name: String::new(),
                directory: true,
                size: 0,
                version: self.version(""),
                busy: false,
            });
        }
        let found = match &mut *self.fs.borrow_mut() {
            AnyFs::Fat32(fs) => fs.long_stat(path).map_err(|error| match error {
                LongError::WrongKind | LongError::BadPath => FileError::NotFound,
                other => long_error(other),
            })?,
            AnyFs::ExFat(fs) => {
                let (parent, name) = crate::ram::split(path);
                if validate_path(path).is_err() {
                    return Err(FileError::NotFound);
                }
                fs.list(parent)
                    .map_err(file_error)?
                    .into_iter()
                    .find(|e| e.name.eq_ignore_ascii_case(name))
                    .ok_or(FileError::NotFound)?
            }
        };
        Ok(self.entry(path, found))
    }

    /// Clusters for the data and one in case its directory must grow.
    fn takes(&self, size: u64) -> u64 {
        size.next_multiple_of(self.cluster)
            .saturating_add(self.cluster)
    }

    /// What open writes of a known size have still to take; what they wrote
    /// already is not free any more.
    fn held(&self) -> u64 {
        self.writes
            .list
            .iter()
            .map(|w| {
                let all = w.size.unwrap_or(w.written);
                self.takes(all) - w.written.next_multiple_of(self.cluster)
            })
            .fold(0, u64::saturating_add)
    }

    fn free(&self) -> u64 {
        let free = self.fs.borrow_mut().info().free_bytes.unwrap_or(0);
        free.saturating_sub(self.held())
    }

    /// A new entry's parent must be a directory, and its name one FAT takes.
    fn check_new(&self, path: &str) -> Result<(), FileError> {
        let (parent, name) = crate::ram::split(path);
        if !valid_name(name) {
            return Err(FileError::BadPath);
        }
        match self.find(parent) {
            Ok(entry) if entry.directory => Ok(()),
            Ok(_) => Err(FileError::WrongKind),
            Err(FileError::NotFound) => Err(FileError::NoParent),
            Err(error) => Err(error),
        }
    }
}

/// From a boot sector that just mounted: FAT32 or exFAT.
fn cluster_bytes(medium: &mut Medium) -> Result<u64, FileError> {
    let mut sector = [0u8; 4096];
    let size = medium.info().block_size as usize;
    let sector = sector.get_mut(..size).ok_or(FileError::Corrupt)?;
    medium.read_blocks(0, sector).map_err(|_| FileError::Io)?;
    let shift = if sector.get(3..11) == Some(b"EXFAT   ") {
        u32::from(sector[108]) + u32::from(sector[109])
    } else {
        (size as u32 * u32::from(sector[13]).max(1)).trailing_zeros()
    };
    Ok(1 << shift.min(25))
}

fn mount_error(error: fs_mount::MountError) -> FileError {
    match error {
        fs_mount::MountError::Device(_) => FileError::Io,
        _ => FileError::Corrupt,
    }
}

/// What is left of a medium that stopped answering.
struct Gone;

impl BlockDevice for Gone {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: 512,
            block_count: 0,
            read_only: true,
        }
    }

    fn read_blocks(&mut self, _: Lba, _: &mut [u8]) -> Result<(), BlockError> {
        Err(BlockError::NotReady)
    }

    fn write_blocks(&mut self, _: Lba, _: &[u8]) -> Result<(), BlockError> {
        Err(BlockError::NotReady)
    }
}

impl Volume for DiskVolume {
    fn info(&self) -> VolumeInfo {
        let total = self.fs.borrow_mut().info().total_bytes.unwrap_or(0);
        VolumeInfo {
            label: "USB disk".into(),
            total,
            free: if self.read_only { 0 } else { self.free() },
            ownership: if self.read_only {
                Ownership::LocalReadOnly
            } else {
                Ownership::LocalReadWrite
            },
        }
    }

    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        check_path(path)?;
        self.find(path)
    }

    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        check_path(path)?;
        if !self.find(path)?.directory {
            return Err(FileError::WrongKind);
        }
        let mut all = match &mut *self.fs.borrow_mut() {
            AnyFs::Fat32(fs) => fs.long_list(path).map_err(long_error)?,
            AnyFs::ExFat(fs) => fs.list(path).map_err(file_error)?,
        };
        all.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        let mut out = Vec::new();
        out.try_reserve_exact(all.len().min(max))
            .map_err(|_| FileError::Full)?;
        for found in all
            .into_iter()
            .filter(|e| after.is_none_or(|a| e.name.as_str() > a))
            .take(max)
        {
            let entry = if path.is_empty() {
                self.entry(&found.name.clone(), found)
            } else {
                self.entry(&alloc::format!("{path}/{}", found.name), found)
            };
            out.push(entry);
        }
        Ok(out)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Err(FileError::WrongKind);
        }
        if matches!(self.fs.get_mut(), AnyFs::ExFat(_)) && self.find(path)?.directory {
            return Err(FileError::WrongKind);
        }
        match self.fs.get_mut() {
            AnyFs::Fat32(fs) => fs
                .long_read_at(path, offset, buf)
                .map_err(|error| match error {
                    LongError::BadPath => FileError::NotFound,
                    other => long_error(other),
                }),
            AnyFs::ExFat(fs) => fs.read_at(path, offset, buf).map_err(file_error),
        }
    }

    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        check_path(path)?;
        self.writable()?;
        if path.is_empty() {
            return Err(FileError::WrongKind);
        }
        self.check_new(path)?;
        match self.find(path) {
            Ok(entry) if entry.directory => return Err(FileError::WrongKind),
            Ok(_) if !replace => return Err(FileError::Exists),
            Ok(_) | Err(FileError::NotFound) => {}
            Err(error) => return Err(error),
        }
        if self.writes.under(path, same_name) || self.writes.list.len() >= MAX_WRITES {
            return Err(FileError::Busy);
        }
        if size.is_some_and(|len| len > MAX_FILE) {
            return Err(FileError::TooLarge);
        }
        if size.is_some_and(|len| self.takes(len) > self.free()) {
            return Err(FileError::Full);
        }
        let handle = self.fat()?.write_begin(path, replace).map_err(long_error)?;
        self.writes.add(path, size, handle).inspect_err(|_| {
            self.give_back(handle);
        })
    }

    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        let at = self.writes.get(id)?;
        self.writes.check_piece(at, offset, data.len())?;
        let write = &self.writes.list[at];
        let (handle, known) = (write.data, write.size.is_some());
        if offset.saturating_add(data.len() as u64) > MAX_FILE {
            return Err(FileError::TooLarge);
        }
        // A write of unknown size may not eat what others were promised.
        if !known && self.writes.list.iter().any(|w| w.size.is_some()) {
            let end = offset.saturating_add(data.len() as u64);
            let more = end.next_multiple_of(self.cluster) - offset.next_multiple_of(self.cluster);
            if more > self.free() {
                return Err(FileError::Full);
            }
        }
        self.fat()?.write_append(handle, data).map_err(long_error)?;
        let write = &mut self.writes.list[at];
        write.written += data.len() as u64;
        write.hash.update(data);
        Ok(())
    }

    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        self.writes.progress(id)
    }

    fn writes(&self) -> Vec<Progress> {
        self.writes.all()
    }

    fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        self.writes.hold(id, holder)
    }

    fn holds(&self, id: WriteId, holder: u64) -> bool {
        self.writes.held(id, holder).is_ok()
    }

    fn read_staged(
        &mut self,
        id: WriteId,
        holder: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        let write = self.writes.held(id, holder)?;
        let handle = write.data;
        if offset > write.written {
            return Err(FileError::BadOffset);
        }
        self.fat()?
            .write_read_at(handle, offset, buf)
            .map_err(long_error)
    }

    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let at = self.writes.get(id)?;
        if let Err(error) = self.writes.check_commit(at, sha256) {
            if error == FileError::Digest {
                self.abort(id);
            }
            return Err(error);
        }
        let handle = self.writes.list[at].data;
        self.fat()?.write_finish(handle).map_err(long_error)?;
        let write = self.writes.list.remove(at);
        self.touch(&write.path);
        self.find(&write.path)
    }

    fn abort(&mut self, id: WriteId) {
        if let Some(at) = self.writes.index(id) {
            let write = self.writes.list.remove(at);
            self.give_back(write.data);
        }
    }

    fn mkdir(&mut self, path: &str) -> Result<(), FileError> {
        check_path(path)?;
        self.writable()?;
        if path.is_empty() {
            return Err(FileError::Exists);
        }
        self.check_new(path)?;
        if self.writes.under(path, same_name) {
            return Err(FileError::Busy);
        }
        self.fat()?.long_mkdir(path).map_err(long_error)?;
        self.touch(path);
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError> {
        check_path(from)?;
        check_path(to)?;
        self.writable()?;
        if from.is_empty() || to.is_empty() {
            return Err(FileError::BadPath);
        }
        let directory = self.find(from)?.directory;
        self.check_new(to)?;
        if self.writes.under(from, same_name) || self.writes.under(to, same_name) {
            return Err(FileError::Busy);
        }
        self.fat()?
            .long_rename(from, to, replace)
            .map_err(long_error)?;
        self.touch(from);
        self.touch(to);
        if directory {
            self.trees.insert(folded(to), self.latest);
        }
        Ok(())
    }

    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError> {
        check_path(path)?;
        self.writable()?;
        if path.is_empty() {
            return Err(FileError::BadPath);
        }
        self.find(path)?;
        if self.writes.under(path, same_name) {
            return Err(FileError::Busy);
        }
        self.fat()?
            .long_remove(path, recursive)
            .map_err(long_error)?;
        self.touch(path);
        Ok(())
    }

    fn sync(&mut self) -> Result<(), FileError> {
        // The filesystem flushes after every change.
        Ok(())
    }
}
