//! The files in memory and the USB disk as one tree: the disk is a directory
//! of the root, there for as long as it is on the phone's side.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use fs_mount::fold;

use crate::owner::Owner;
use crate::ram::RamVolume;
use crate::{check_path, Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId};

/// The directory that is the USB disk.
pub const DISK: &str = "USB disk";
/// Marks the ids of the disk's writes.
const ON_DISK: u32 = 1 << 31;

/// Where a path lies.
enum Side<'a> {
    Memory(&'a str),
    Disk(&'a str),
}

fn side(path: &str) -> Side<'_> {
    match path.strip_prefix(DISK) {
        Some("") => Side::Disk(""),
        Some(rest) if rest.starts_with('/') => Side::Disk(&rest[1..]),
        _ => Side::Memory(path),
    }
}

/// What two paths are compared by: equal for two spellings that are one file.
/// FAT ignores case on the disk; in memory every spelling is its own. A file's
/// short 8.3 name on the disk is not seen through.
pub fn key(path: &str) -> Cow<'_, str> {
    match side(path) {
        Side::Disk(rest) if !rest.is_empty() => {
            let mut key = String::from(DISK);
            key.extend(path[DISK.len()..].chars().map(fold));
            Cow::Owned(key)
        }
        _ => Cow::Borrowed(path),
    }
}

#[derive(Debug)]
pub struct Both {
    pub memory: RamVolume,
    /// `None`: this boot has no USB disk.
    pub disk: Option<Owner>,
}

impl Both {
    fn disk(&self) -> Result<&Owner, FileError> {
        self.disk.as_ref().ok_or(FileError::NotFound)
    }

    fn disk_mut(&mut self) -> Result<&mut Owner, FileError> {
        self.disk.as_mut().ok_or(FileError::NotFound)
    }

    fn writer(&mut self, id: WriteId) -> Result<(&mut dyn Volume, WriteId), FileError> {
        if id.0 & ON_DISK == 0 {
            Ok((&mut self.memory, id))
        } else {
            Ok((self.disk_mut()?, WriteId(id.0 & !ON_DISK)))
        }
    }

    /// The disk's directory itself.
    fn root(&self, disk: &Owner) -> Entry {
        Entry {
            name: DISK.into(),
            directory: true,
            size: 0,
            version: disk.stat("").map_or(0, |e| e.version),
            busy: !matches!(
                disk.state(),
                Ownership::LocalReadWrite | Ownership::LocalReadOnly
            ),
        }
    }

    pub fn expire(&mut self, now_ms: u64, idle_ms: u64) -> usize {
        self.memory.expire(now_ms, idle_ms)
            + self.disk.as_mut().map_or(0, |d| d.expire(now_ms, idle_ms))
    }
}

fn from_disk(mut progress: Progress) -> Progress {
    progress.id = WriteId(progress.id.0 | ON_DISK);
    progress.path = alloc::format!("{DISK}/{}", progress.path);
    progress
}

impl Volume for Both {
    /// Of the memory; [`Volume::info_at`] has the disk's too.
    fn info(&self) -> VolumeInfo {
        self.memory.info()
    }

    fn info_at(&self, path: &str) -> VolumeInfo {
        match (side(path), &self.disk) {
            (Side::Disk(_), Some(disk)) => disk.info(),
            _ => self.memory.info(),
        }
    }

    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        check_path(path)?;
        match side(path) {
            Side::Disk("") => Ok(self.root(self.disk()?)),
            Side::Disk(path) => self.disk()?.stat(path),
            Side::Memory(path) => self.memory.stat(path),
        }
    }

    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        check_path(path)?;
        let path = match side(path) {
            Side::Disk(path) => return self.disk()?.list(path, after, max),
            Side::Memory(path) => path,
        };
        let mut out = self.memory.list(path, after, max)?;
        if let (Some(disk), "") = (&self.disk, path) {
            if after.is_none_or(|a| a < DISK) {
                let at = out.partition_point(|e| e.name.as_str() < DISK);
                if at < max {
                    out.try_reserve(1).map_err(|_| FileError::Full)?;
                    out.insert(at, self.root(disk));
                    out.truncate(max);
                }
            }
        }
        Ok(out)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        check_path(path)?;
        match side(path) {
            Side::Disk(path) => self.disk_mut()?.read_at(path, offset, buf),
            Side::Memory(path) => self.memory.read_at(path, offset, buf),
        }
    }

    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        check_path(path)?;
        match side(path) {
            // The name is kept free also when there is no disk.
            Side::Disk("") => Err(FileError::WrongKind),
            Side::Disk(path) => {
                let id = self.disk_mut()?.create(path, size, replace)?;
                Ok(WriteId(id.0 | ON_DISK))
            }
            Side::Memory(path) => self.memory.create(path, size, replace),
        }
    }

    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        let (volume, id) = self.writer(id)?;
        volume.write_at(id, offset, data)
    }

    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        if id.0 & ON_DISK == 0 {
            self.memory.progress(id)
        } else {
            self.disk()?
                .progress(WriteId(id.0 & !ON_DISK))
                .map(from_disk)
        }
    }

    fn writes(&self) -> Vec<Progress> {
        let mut all = self.memory.writes();
        if let Some(disk) = &self.disk {
            all.extend(disk.writes().into_iter().map(from_disk));
        }
        all
    }

    fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        let (volume, id) = self.writer(id)?;
        volume.hold(id, holder)
    }

    fn holds(&self, id: WriteId, holder: u64) -> bool {
        if id.0 & ON_DISK == 0 {
            self.memory.holds(id, holder)
        } else {
            let id = WriteId(id.0 & !ON_DISK);
            self.disk.as_ref().is_some_and(|d| d.holds(id, holder))
        }
    }

    fn read_staged(
        &mut self,
        id: WriteId,
        holder: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        let (volume, id) = self.writer(id)?;
        volume.read_staged(id, holder, offset, buf)
    }

    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let (volume, id) = self.writer(id)?;
        volume.commit(id, sha256)
    }

    fn abort(&mut self, id: WriteId) {
        if let Ok((volume, id)) = self.writer(id) {
            volume.abort(id);
        }
    }

    fn mkdir(&mut self, path: &str) -> Result<(), FileError> {
        check_path(path)?;
        match side(path) {
            Side::Disk("") => Err(FileError::Exists),
            Side::Disk(path) => self.disk_mut()?.mkdir(path),
            Side::Memory(path) => self.memory.mkdir(path),
        }
    }

    /// Within one side: moving a file across means copying it, which the
    /// caller does in pieces.
    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError> {
        check_path(from)?;
        check_path(to)?;
        match (side(from), side(to)) {
            (Side::Memory(from), Side::Memory(to)) => self.memory.rename(from, to, replace),
            (Side::Disk(""), _) | (_, Side::Disk("")) => Err(FileError::ReadOnly),
            (Side::Disk(from), Side::Disk(to)) => self.disk_mut()?.rename(from, to, replace),
            _ => Err(FileError::OtherVolume),
        }
    }

    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError> {
        check_path(path)?;
        match side(path) {
            Side::Disk("") => Err(FileError::ReadOnly),
            Side::Disk(path) => self.disk_mut()?.remove(path, recursive),
            Side::Memory(path) => self.memory.remove(path, recursive),
        }
    }

    fn sync(&mut self) -> Result<(), FileError> {
        match &mut self.disk {
            Some(disk) if disk.state() == Ownership::LocalReadWrite => disk.sync(),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::{format, RamDisk, MIN_DISK};
    use crate::ram::Limits;
    use alloc::boxed::Box;

    fn both() -> Both {
        let mut disk = RamDisk::new(MIN_DISK).unwrap();
        format(&mut disk, "TEST").unwrap();
        let mut owner = Owner::new();
        owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
        Both {
            memory: RamVolume::new(Limits::new(1 << 20)),
            disk: Some(owner),
        }
    }

    fn put(volume: &mut Both, path: &str, data: &[u8]) {
        let id = volume.create(path, Some(data.len() as u64), false).unwrap();
        volume.write_at(id, 0, data).unwrap();
        assert_eq!(volume.progress(id).unwrap().path, path);
        assert_eq!(volume.writes()[0].id, id);
        volume.commit(id, None).unwrap();
    }

    #[test]
    fn spellings_and_room_of_the_two_sides() {
        assert_eq!(key("USB disk/Ä/B c"), key("USB disk/ä/b C"));
        assert_ne!(key("A"), key("a"));
        // Only the folder's own spelling is the disk.
        assert_ne!(key("usb disk/A"), key("usb disk/a"));
        let mut v = both();
        put(&mut v, "USB disk/Foo", b"1");
        assert_eq!(v.rename("USB disk/Foo", "USB disk/foo", false), Ok(()));
        assert_eq!(v.list(DISK, None, 9).unwrap()[0].name, "foo");
        v.mkdir("USB disk/Dir").unwrap();
        assert_eq!(v.rename("USB disk/Dir", "USB disk/DIR", false), Ok(()));
        assert_eq!(v.list(DISK, None, 9).unwrap()[0].name, "DIR");
        assert_eq!(v.info_at("a").label, v.info().label);
        for path in [DISK, "USB disk/DIR"] {
            assert_eq!(v.info_at(path).label, "USB disk");
            assert_eq!(v.info_at(path).total, v.disk.as_ref().unwrap().info().total);
        }
        let medium = v.disk.as_mut().unwrap().export(false).unwrap();
        assert_eq!(v.info_at(DISK).ownership, Ownership::HostOwned);
        drop(medium);
    }

    #[test]
    fn the_disk_is_a_directory_and_goes_away_with_its_medium() {
        let mut v = both();
        put(&mut v, "a", b"memory");
        put(&mut v, "z", b"last");
        put(&mut v, "USB disk/a", b"disk");
        let names = |v: &Both, after, max| -> Vec<_> {
            let all = v.list("", after, max).unwrap();
            all.into_iter().map(|e| e.name).collect()
        };
        assert_eq!(names(&v, None, 9), [DISK, "a", "z"]);
        assert_eq!(names(&v, None, 1), [DISK]);
        assert_eq!(names(&v, Some(DISK), 9), ["a", "z"]);
        let mut buf = [0; 9];
        assert_eq!(v.read_at("USB disk/a", 0, &mut buf), Ok(4));
        assert_eq!(
            v.rename("a", "USB disk/b", false),
            Err(FileError::OtherVolume)
        );
        for path in [DISK, "USB disk/"] {
            assert!(v.remove(path, true).is_err());
        }
        let medium = v.disk.as_mut().unwrap().export(false).unwrap();
        assert!(v.stat(DISK).unwrap().busy);
        assert_eq!(v.list(DISK, None, 9), Err(FileError::Busy));
        assert_eq!(v.create("USB disk/c", None, false), Err(FileError::Busy));
        assert_eq!(v.read_at("a", 0, &mut buf), Ok(6));
        let back = v.disk.as_mut().unwrap().import(medium, true);
        assert_eq!(back.map_err(|e| e.0), Ok(Ownership::LocalReadWrite));
        assert_eq!(v.stat("USB disk/a").unwrap().size, 4);
    }
}
