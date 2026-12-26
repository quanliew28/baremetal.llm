//! What the Files page asks of the platform about the shared files and the
//! USB disk. The kernel answers from its volumes; tests use a fake.
//!
//! Everything is returned by value, so that no borrow of the files is held
//! while the page is drawn or the engine steps. A refusal is a plain sentence
//! for the screen.

use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Space {
    pub total: u64,
    pub free: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRow {
    pub name: String,
    pub directory: bool,
    pub size: u64,
    /// In use, so not to be removed.
    pub busy: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Upload {
    pub id: u32,
    pub path: String,
    pub written: u64,
    pub size: Option<u64>,
}

/// Who has the USB disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskState {
    Phone,
    ReadOnly,
    Computer,
    /// It failed its check and waits for a person.
    Recovery,
    /// Changing hands.
    Busy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskView {
    pub state: DiskState,
    pub why: Option<&'static str>,
    /// `None` while the phone cannot read it.
    pub space: Option<Space>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilesStatus {
    pub memory: Space,
    /// `None`: this boot has no USB disk.
    pub disk: Option<DiskView>,
    pub uploads: Vec<Upload>,
}

/// What a person asks of the USB disk; as the web page's `/api/disk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskWish {
    Give,
    Take,
    /// Also in the middle of a command.
    Force,
    /// Read what is there of a disk that failed its check.
    Accept,
    Repair,
    Reformat,
}

impl DiskWish {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Give => "give",
            Self::Take => "take",
            Self::Force => "force",
            Self::Accept => "accept",
            Self::Repair => "repair",
            Self::Reformat => "reformat",
        }
    }

    /// Whether a second tap is asked for.
    pub const fn destroys(self) -> bool {
        matches!(self, Self::Take | Self::Force | Self::Reformat)
    }
}

pub trait FilesHost {
    fn status(&mut self) -> Result<FilesStatus, &'static str>;
    /// Up to `max` entries of the folder `path` (`""` is the root) in the
    /// order of their names, after the name `after`.
    fn list(
        &mut self,
        path: &str,
        after: Option<&str>,
        max: usize,
    ) -> Result<Vec<FileRow>, &'static str>;
    /// A folder goes with all that is in it.
    fn remove(&mut self, path: &str, directory: bool) -> Result<(), &'static str>;
    fn cancel(&mut self, upload: u32) -> Result<(), &'static str>;
    fn disk(&mut self, wish: DiskWish) -> Result<(), &'static str>;
}
