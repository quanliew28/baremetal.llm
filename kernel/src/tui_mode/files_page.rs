//! The Files page's view of the shared files (`docs/usb-files/TOUCH.md`).
//! Every method borrows the files, answers by value and lets go.

use crate::files::{Files, Shared};
use alloc::vec::Vec;
use core::cell::RefMut;
use file_share::{FileError, Ownership, Volume, WriteId};
use tui::files_host::{
    DiskState, DiskView, DiskWish, FileRow, FilesHost, FilesStatus, Space, Upload,
};

pub(super) struct KernelFilesHost(pub(super) Shared);

impl KernelFilesHost {
    /// Never waited for: whoever holds the files is further up this stack.
    fn files(&self) -> Result<RefMut<'_, Files>, &'static str> {
        self.0
            .try_borrow_mut()
            .map_err(|_| "The files are in use now.")
    }
}

fn sentence(error: FileError) -> &'static str {
    match error {
        FileError::NotFound => "It is gone.",
        FileError::Busy => {
            "It is in use: a loaded model, a transfer, or the computer has the USB disk."
        }
        FileError::ReadOnly => "It is read-only.",
        FileError::Corrupt => "The USB disk cannot be read. It can only be emptied.",
        FileError::Full => "There is not enough memory.",
        FileError::TooLarge => "The USB disk's format cannot hold a file of 4 GiB or more.",
        _ => "It failed.",
    }
}

fn disk_sentence(error: FileError) -> &'static str {
    match error {
        FileError::NotFound => "This boot has no USB disk.",
        FileError::Busy => {
            "The USB disk is in use. Wait for its transfers, or eject it on the computer."
        }
        FileError::ReadOnly => "The USB disk is read-only.",
        FileError::Corrupt => "The USB disk cannot be read. It can only be emptied.",
        _ => "The USB disk failed.",
    }
}

fn space(volume: &impl Volume) -> Space {
    let info = volume.info();
    Space {
        total: info.total,
        free: info.free,
    }
}

impl FilesHost for KernelFilesHost {
    fn status(&mut self) -> Result<FilesStatus, &'static str> {
        let files = self.files()?;
        let disk = files.volume.disk.as_ref().map(|owner| {
            let state = match owner.state() {
                Ownership::LocalReadWrite => DiskState::Phone,
                Ownership::LocalReadOnly => DiskState::ReadOnly,
                Ownership::HostOwned => DiskState::Computer,
                Ownership::RecoveryRequired => DiskState::Recovery,
                _ => DiskState::Busy,
            };
            DiskView {
                state,
                why: owner.reason(),
                space: matches!(state, DiskState::Phone | DiskState::ReadOnly)
                    .then(|| space(owner)),
            }
        });
        let uploads = files
            .volume
            .writes()
            .into_iter()
            .map(|w| Upload {
                id: w.id.0,
                path: w.path,
                written: w.written,
                size: w.size,
            })
            .collect();
        Ok(FilesStatus {
            memory: space(&files.volume),
            disk,
            uploads,
        })
    }

    fn list(
        &mut self,
        path: &str,
        after: Option<&str>,
        max: usize,
    ) -> Result<Vec<FileRow>, &'static str> {
        let files = self.files()?;
        let entries = files.volume.list(path, after, max).map_err(|e| match e {
            FileError::Busy => "The computer has the USB disk. Eject it there first.",
            FileError::NotFound => "That folder is gone.",
            other => sentence(other),
        })?;
        Ok(entries
            .into_iter()
            .map(|e| FileRow {
                name: e.name,
                directory: e.directory,
                size: e.size,
                // The disk's folder is "busy" while the computer has it; it
                // can still be opened, and says why it is empty.
                busy: e.busy,
            })
            .collect())
    }

    fn remove(&mut self, path: &str, directory: bool) -> Result<(), &'static str> {
        let done = self.files()?.volume.remove(path, directory);
        println!(
            "BMLLM: FILES screen delete path=\"{}\" result={:?}",
            path, done
        );
        done.map_err(sentence)
    }

    fn cancel(&mut self, upload: u32) -> Result<(), &'static str> {
        self.files()?.volume.abort(WriteId(upload));
        println!("BMLLM: FILES screen cancel upload={}", upload);
        Ok(())
    }

    fn disk(&mut self, wish: DiskWish) -> Result<(), &'static str> {
        let mut files = self.files()?;
        let done = match wish {
            DiskWish::Give => files.give(),
            DiskWish::Take => files.take(false).map(|_| ()),
            DiskWish::Force => files.take(true).map(|_| ()),
            DiskWish::Accept => files.accept(),
            DiskWish::Repair => files.give_for_repair(),
            DiskWish::Reformat => files.reformat(),
        };
        println!(
            "BMLLM: FILES screen disk wish={} result={:?} state={:?}",
            wish.as_str(),
            done,
            files.disk_state()
        );
        done.map_err(disk_sentence)
    }
}
