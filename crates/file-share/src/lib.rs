//! Files shared with a computer over the USB cable.
//!
//! The browser page, WebDAV, the model catalogue and the USB disk all go
//! through [`Volume`]. Everything is bounded: a caller moves a file in pieces,
//! and no function takes or returns a whole one.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod both;
mod check;
pub mod disk;
pub mod owner;
pub mod ram;
pub mod sha256;
mod version;
mod writes;

pub use check::{check, Damage};
pub use owner::Owner;
pub use version::start_at as start_versions_at;

use alloc::string::String;
use alloc::vec::Vec;

/// The longest name in a path, in bytes of UTF-8.
pub const MAX_NAME: usize = 255;
/// The longest path, and the deepest.
pub const MAX_PATH: usize = 1024;
pub const MAX_DEPTH: usize = 16;

/// Why a request was not done. The web server gives each its HTTP status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileError {
    /// Not a path this device takes; see [`check_path`].
    BadPath,
    NotFound,
    /// The target exists and may not be replaced.
    Exists,
    /// The parent directory does not exist.
    NoParent,
    /// A directory where a file is needed, or the reverse.
    WrongKind,
    /// The target is on another volume: copy, then remove.
    OtherVolume,
    /// The directory still has entries.
    NotEmpty,
    /// No room. Nothing was changed.
    Full,
    /// Larger than the volume's format can hold, however much room there is:
    /// 4 GiB and more on FAT32.
    TooLarge,
    ReadOnly,
    /// In use: a loaded model, a running transfer, or the USB disk's host.
    Busy,
    /// A write that does not follow the last one, or passes the size.
    BadOffset,
    /// The SHA-256 differs from the one the sender gave.
    Digest,
    /// The volume needs [`Ownership::RecoveryRequired`] handling.
    Corrupt,
    Io,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The last part of the path; empty for the root.
    pub name: String,
    pub directory: bool,
    pub size: u64,
    /// Differs after every change of the content: for `ETag`.
    pub version: u64,
    /// In use, so not to be changed or removed.
    pub busy: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeInfo {
    /// `RAM`, `USB disk`: for people.
    pub label: String,
    pub total: u64,
    /// What a new file may take now.
    pub free: u64,
    pub ownership: Ownership,
}

/// A file being written. Nothing sees it before [`Volume::commit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WriteId(pub u32);

/// How far a write is: a sender that was cut off goes on at `written`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub id: WriteId,
    pub path: String,
    pub written: u64,
    pub size: Option<u64>,
}

/// Who may use a volume. A writable volume has one owner at any time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ownership {
    Offline,
    LocalReadWrite,
    LocalReadOnly,
    /// Writes are refused; transfers end; the filesystem is flushed.
    ExportPreparing,
    /// The computer has the blocks. Nothing here may read or write them.
    HostOwned,
    /// Back from the computer, not yet checked.
    ImportValidating,
    /// The check failed or was cut short: read-only until a person decides.
    RecoveryRequired,
}

/// Files and directories. Paths are `a/b`, `""` is the root; every function
/// that takes one checks it with [`check_path`].
pub trait Volume {
    fn info(&self) -> VolumeInfo;
    /// [`Self::info`] of the storage that `path` is on, where there is more
    /// than one.
    fn info_at(&self, _path: &str) -> VolumeInfo {
        self.info()
    }
    fn stat(&self, path: &str) -> Result<Entry, FileError>;
    /// Up to `max` entries in the order of their names, after the name `after`.
    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError>;
    /// Bytes read; 0 at the end.
    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError>;

    /// Begins a file. A known `size` is reserved here, at once, so that a
    /// file with no room fails before its first byte. `replace`: an existing
    /// file stays readable until the commit.
    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError>;
    /// The next bytes. `offset` must be [`Progress::written`]: a sender that
    /// repeats or skips a piece is told so with [`FileError::BadOffset`].
    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError>;
    fn progress(&self, id: WriteId) -> Result<Progress, FileError>;
    fn writes(&self) -> Vec<Progress>;
    /// The owner's sign of life for an open write: it is not taken as
    /// abandoned for as long again as one that has just grown. The first
    /// `holder` to call owns the write; another is told [`FileError::Busy`].
    /// `ReadOnly`: this volume keeps no owners.
    fn hold(&mut self, _id: WriteId, _holder: u64) -> Result<(), FileError> {
        Err(FileError::ReadOnly)
    }
    /// Whether `holder` has held this open write. Unlike [`Self::hold`] it
    /// takes nothing: holders are only in memory, so after a restart no number
    /// left on a disk makes a write anybody's.
    fn holds(&self, _id: WriteId, _holder: u64) -> bool {
        false
    }
    /// Bytes of an open write, for its holder alone; 0 at its end,
    /// [`FileError::BadOffset`] past it. `ReadOnly`: not possible here.
    fn read_staged(
        &mut self,
        _id: WriteId,
        _holder: u64,
        _offset: u64,
        _buf: &mut [u8],
    ) -> Result<usize, FileError> {
        Err(FileError::ReadOnly)
    }
    /// Makes the file visible in one step. `sha256` is compared if given.
    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError>;
    /// Gives the memory back. Not an error for an `id` that is gone.
    fn abort(&mut self, id: WriteId);

    fn mkdir(&mut self, path: &str) -> Result<(), FileError>;
    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError>;
    /// A directory only with `recursive`; then all of it, or nothing.
    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError>;
    fn sync(&mut self) -> Result<(), FileError>;
}

/// Whether `path` is one every volume takes: UTF-8 parts between single `/`,
/// none empty, `.` or `..`, no control character, `\` or `:`, and within the
/// limits above. The root is `""`. Percent signs are the caller's to decode.
pub fn check_path(path: &str) -> Result<(), FileError> {
    if path.is_empty() {
        return Ok(());
    }
    let bad = |part: &str| {
        part.is_empty()
            || part == "."
            || part == ".."
            || part.len() > MAX_NAME
            || part
                .chars()
                .any(|c| c.is_control() || matches!(c, '\\' | ':'))
    };
    if path.len() > MAX_PATH || path.split('/').count() > MAX_DEPTH || path.split('/').any(bad) {
        return Err(FileError::BadPath);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths() {
        for good in ["", "a", "Models/模型 1.gguf", "a/b/c", "..a", ".DS_Store"] {
            assert_eq!(check_path(good), Ok(()), "{good}");
        }
        for bad in [
            "/", "/a", "a/", "a//b", ".", "a/../b", "a\\b", "a\0", "c:x", "a\nb",
        ] {
            assert_eq!(check_path(bad), Err(FileError::BadPath), "{bad}");
        }
        assert!(check_path(&"a".repeat(MAX_NAME)).is_ok());
        assert!(check_path(&"a".repeat(MAX_NAME + 1)).is_err());
        assert!(check_path(&["a"; MAX_DEPTH + 1].join("/")).is_err());
    }
}
