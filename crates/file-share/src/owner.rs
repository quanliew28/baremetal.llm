//! Who has the USB disk. See the diagram in `docs/usb-files/CONTRACTS.md`.
//!
//! The medium is in exactly one place: inside the mounted filesystem, in the
//! owner's hand, or out with the USB driver, which got it by value. So there is
//! no way to write it from two sides.

use crate::check::check;
use crate::disk::{format, plan, DiskVolume, FormatError, Medium};
use crate::{check_path, Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId};
use alloc::boxed::Box;
use alloc::vec::Vec;

enum Place {
    /// No medium.
    Nowhere,
    Mounted(Box<DiskVolume>),
    /// Not mountable: waiting for a person.
    Held(Medium),
    /// With the USB driver.
    Host,
}

fn format_error(error: FormatError) -> FileError {
    match error {
        FormatError::ReadOnly => FileError::ReadOnly,
        FormatError::Label => FileError::BadPath,
        FormatError::TooSmall | FormatError::TooLarge => FileError::Full,
        FormatError::Device(_) => FileError::Io,
    }
}

/// The USB disk and its state.
pub struct Owner {
    state: Ownership,
    place: Place,
    reason: Option<&'static str>,
}

impl core::fmt::Debug for Owner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Owner({:?}, {:?})", self.state, self.reason)
    }
}

impl Default for Owner {
    fn default() -> Self {
        Self::new()
    }
}

impl Owner {
    /// Offline, with no medium.
    pub fn new() -> Self {
        Self {
            state: Ownership::Offline,
            place: Place::Nowhere,
            reason: None,
        }
    }

    pub fn state(&self) -> Ownership {
        self.state
    }

    /// Why the state is [`Ownership::RecoveryRequired`], or why the volume is
    /// read-only after it.
    pub fn reason(&self) -> Option<&'static str> {
        self.reason
    }

    /// Takes a formatted medium. From [`Ownership::Offline`] only; a refused
    /// medium comes back.
    pub fn attach(&mut self, medium: Medium) -> Result<Ownership, (FileError, Medium)> {
        if self.state != Ownership::Offline {
            return Err((FileError::Busy, medium));
        }
        Ok(self.admit(medium, true))
    }

    /// Gives the medium up and goes offline; not while it is exported.
    pub fn detach(&mut self) -> Result<Medium, FileError> {
        if !self.writes().is_empty() {
            return Err(FileError::Busy);
        }
        let medium = match core::mem::replace(&mut self.place, Place::Nowhere) {
            Place::Mounted(volume) => (*volume).unmount().0,
            Place::Held(medium) => medium,
            other => {
                self.place = other;
                return Err(FileError::Busy);
            }
        };
        self.state = Ownership::Offline;
        self.reason = None;
        Ok(medium)
    }

    /// Refuses new writes from now on, ahead of [`Owner::export`].
    pub fn prepare_export(&mut self) -> Result<(), FileError> {
        match self.state {
            Ownership::LocalReadWrite | Ownership::ExportPreparing => {
                self.state = Ownership::ExportPreparing;
                Ok(())
            }
            Ownership::LocalReadOnly | Ownership::RecoveryRequired => Err(FileError::ReadOnly),
            _ => Err(FileError::Busy),
        }
    }

    pub fn cancel_export(&mut self) {
        if self.state == Ownership::ExportPreparing {
            self.state = Ownership::LocalReadWrite;
        }
    }

    /// Flushes, unmounts and gives the medium out, for the USB driver. With
    /// open writes it is `Busy`, unless `abort_writes` ends them.
    pub fn export(&mut self, abort_writes: bool) -> Result<Medium, FileError> {
        let open = self.writes();
        if !open.is_empty() && !abort_writes {
            return Err(FileError::Busy);
        }
        self.prepare_export()?;
        for write in open {
            self.abort(write.id);
        }
        let Place::Mounted(volume) = core::mem::replace(&mut self.place, Place::Host) else {
            return Err(FileError::Io);
        };
        let (medium, flushed) = (*volume).unmount();
        if let Err(error) = flushed {
            // Nothing may go out that is not all on the medium.
            self.admit(medium, false);
            return Err(error);
        }
        self.state = Ownership::HostOwned;
        Ok(medium)
    }

    /// A person gives a disk that is read-only, or waits for one, to the
    /// computer to be repaired there. [`Owner::import`] takes it back and
    /// judges it as always.
    pub fn export_for_repair(&mut self) -> Result<Medium, FileError> {
        if !matches!(
            self.state,
            Ownership::LocalReadOnly | Ownership::RecoveryRequired
        ) {
            return Err(FileError::Busy);
        }
        let medium = match core::mem::replace(&mut self.place, Place::Host) {
            // Mounted read-only: there is nothing of ours to flush.
            Place::Mounted(volume) => (*volume).unmount().0,
            Place::Held(medium) => medium,
            other => {
                self.place = other;
                return Err(FileError::Io);
            }
        };
        self.state = Ownership::HostOwned;
        self.reason = None;
        Ok(medium)
    }

    /// Takes the medium back from the driver. `clean`: the computer ejected it
    /// or synchronised after its last write. Anything uncertain leads to
    /// [`Ownership::RecoveryRequired`].
    pub fn import(
        &mut self,
        medium: Medium,
        clean: bool,
    ) -> Result<Ownership, (FileError, Medium)> {
        if self.state != Ownership::HostOwned {
            return Err((FileError::Busy, medium));
        }
        Ok(self.admit(medium, clean))
    }

    /// Checks, mounts and takes the state that follows.
    fn admit(&mut self, mut medium: Medium, clean: bool) -> Ownership {
        self.state = Ownership::ImportValidating;
        let verdict = check(&mut *medium)
            .err()
            .map(|damage| damage.0)
            .or((!clean).then_some("the computer did not eject it"));
        self.reason = verdict;
        match DiskVolume::mount(medium, verdict.is_some()) {
            Ok(volume) => {
                self.state = if verdict.is_some() {
                    Ownership::RecoveryRequired
                } else {
                    Ownership::LocalReadWrite
                };
                self.place = Place::Mounted(Box::new(volume));
            }
            Err((_, medium)) => {
                self.reason = self.reason.or(Some("the filesystem would not mount"));
                self.state = Ownership::RecoveryRequired;
                self.place = Place::Held(medium);
            }
        }
        self.state
    }

    /// A person takes the volume as it is, to read what can be read.
    pub fn accept(&mut self) -> Result<(), FileError> {
        if self.state != Ownership::RecoveryRequired {
            return Err(FileError::Busy);
        }
        if !matches!(self.place, Place::Mounted(_)) {
            return Err(FileError::Corrupt);
        }
        self.state = Ownership::LocalReadOnly;
        Ok(())
    }

    /// A person has the medium emptied.
    pub fn reformat(&mut self, label: &str) -> Result<(), FileError> {
        if !matches!(
            self.state,
            Ownership::LocalReadWrite | Ownership::LocalReadOnly | Ownership::RecoveryRequired
        ) || !self.writes().is_empty()
        {
            return Err(FileError::Busy);
        }
        // Refused before a byte changes: the volume stays as it was.
        let info = match &self.place {
            Place::Mounted(volume) => volume.medium_info(),
            Place::Held(medium) => medium.info(),
            Place::Nowhere | Place::Host => return Err(FileError::Busy),
        };
        plan(info, label).map_err(format_error)?;
        let mut medium = self.detach()?;
        let done = format(&mut *medium, label);
        self.admit(medium, done.is_ok());
        done.map_err(format_error)
    }

    pub fn expire(&mut self, now_ms: u64, idle_ms: u64) -> usize {
        match &mut self.place {
            Place::Mounted(volume) => volume.expire(now_ms, idle_ms),
            _ => 0,
        }
    }

    /// Why there is no volume to use.
    fn absent(&self) -> FileError {
        match (&self.place, self.state) {
            (Place::Held(_), _) => FileError::Corrupt,
            (_, Ownership::Offline) => FileError::Io,
            _ => FileError::Busy,
        }
    }

    fn volume(&self) -> Result<&DiskVolume, FileError> {
        match &self.place {
            Place::Mounted(volume) => Ok(volume),
            _ => Err(self.absent()),
        }
    }

    fn volume_mut(&mut self) -> Result<&mut DiskVolume, FileError> {
        let absent = self.absent();
        match &mut self.place {
            Place::Mounted(volume) => Ok(volume),
            _ => Err(absent),
        }
    }

    /// The volume, for a change of it.
    fn changing(&mut self) -> Result<&mut DiskVolume, FileError> {
        if self.state == Ownership::ExportPreparing {
            return Err(FileError::Busy);
        }
        self.volume_mut()
    }
}

impl Volume for Owner {
    fn info(&self) -> VolumeInfo {
        let mut info = match self.volume() {
            Ok(volume) => volume.info(),
            Err(_) => VolumeInfo {
                label: "USB disk".into(),
                total: 0,
                free: 0,
                ownership: self.state,
            },
        };
        info.ownership = self.state;
        if self.state != Ownership::LocalReadWrite {
            info.free = 0;
        }
        info
    }

    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        check_path(path)?;
        self.volume()?.stat(path)
    }

    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        check_path(path)?;
        self.volume()?.list(path, after, max)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        check_path(path)?;
        self.volume_mut()?.read_at(path, offset, buf)
    }

    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        check_path(path)?;
        self.changing()?.create(path, size, replace)
    }

    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        // A transfer that is under way may finish before the export.
        self.volume_mut()?.write_at(id, offset, data)
    }

    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        self.volume()?.progress(id)
    }

    fn writes(&self) -> Vec<Progress> {
        self.volume().map_or_else(|_| Vec::new(), Volume::writes)
    }

    fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        // Not while an export waits: a write that only waits may then end.
        self.changing()?.hold(id, holder)
    }

    fn holds(&self, id: WriteId, holder: u64) -> bool {
        self.volume().is_ok_and(|v| v.holds(id, holder))
    }

    fn read_staged(
        &mut self,
        id: WriteId,
        holder: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        self.volume_mut()?.read_staged(id, holder, offset, buf)
    }

    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        self.volume_mut()?.commit(id, sha256)
    }

    fn abort(&mut self, id: WriteId) {
        if let Ok(volume) = self.volume_mut() {
            volume.abort(id);
        }
    }

    fn mkdir(&mut self, path: &str) -> Result<(), FileError> {
        check_path(path)?;
        self.changing()?.mkdir(path)
    }

    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError> {
        check_path(from)?;
        check_path(to)?;
        self.changing()?.rename(from, to, replace)
    }

    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError> {
        check_path(path)?;
        self.changing()?.remove(path, recursive)
    }

    fn sync(&mut self) -> Result<(), FileError> {
        self.volume_mut()?.sync()
    }
}

#[cfg(test)]
mod tests;
