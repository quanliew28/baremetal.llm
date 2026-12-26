//! The files shared over the USB cable (`bmllm.files=on`, `bmllm.msc=ram`):
//! they live in memory, and are gone at power-off. The phone's own storage is
//! never part of this.
//!
//! Boot arguments: `bmllm.storage.size=32M` bounds the files in memory,
//! `bmllm.msc.size=64M` is the USB disk's size. Memory is taken when a file
//! comes, except for the disk's, which is one device of a fixed size.
//!
//! `bmllm.usbtest=replug:100` leaves the bus so many times, every
//! [`REPLUG_MS`], as if the cable was pulled: for `tools/phase29/replug.sh`.

use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use file_share::both::Both;
use file_share::disk::{self, RamDisk};
use file_share::ram::{Limits, RamVolume};
use file_share::{FileError, Owner, Ownership, Volume};

use crate::board::usb;

/// Left to the engine and the screen however many files come.
const KEPT_FREE: u64 = 512 << 20;
const DISK_SIZE: u64 = 64 << 20;
/// An upload whose sender is gone for so long is dropped.
const IDLE_MS: u64 = 10 * 60 * 1000;
const POLL_MS: u64 = 500;
const STOOD_MS: u64 = 50;
/// Time for the page's answer to leave before the bus is left.
const HOLD_MS: u64 = 500;
/// Off the bus: long enough for a computer to take it for unplugged.
const AWAY_MS: u32 = 1000;
const LABEL: &str = "BMLLM";
/// From one end of the connection made on purpose to the next.
const REPLUG_MS: u64 = 8000;

pub type Shared = Rc<RefCell<Files>>;

pub struct Files {
    pub volume: Both,
    /// The computer wrote and has not flushed since.
    unflushed: bool,
    /// It ejected the disk.
    ejected: bool,
    /// The disk was taken from a computer that had not ejected it, and may
    /// still have it mounted. macOS keeps that mount, and writes from it over
    /// whatever the disk has become, also when told that the medium changed.
    stale: bool,
    /// On its way to such a computer, and when it goes.
    held: Option<(disk::Medium, u64)>,
    next_ms: u64,
    polled_ms: u64,
    /// The most the files in memory may take, whatever is free.
    most: u64,
    /// The size of the USB disk; 0 without one.
    disk_bytes: u64,
    /// Connections still to end on purpose, and when the next one does.
    replug: (u32, u64),
}

/// `name=on`, `name=32M` and the like; the last one wins.
fn argument<'a>(bootargs: Option<&'a str>, name: &str) -> Option<&'a str> {
    bootargs?
        .split_whitespace()
        .filter_map(|t| t.strip_prefix(name)?.strip_prefix('='))
        .next_back()
}

fn size(text: &str) -> Option<u64> {
    let split = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let shift = match &text[split..] {
        "K" => 10,
        "M" => 20,
        "G" => 30,
        "" => 0,
        _ => return None,
    };
    text[..split].parse::<u64>().ok()?.checked_mul(1 << shift)
}

/// The size given with `name`, or `usual`.
fn size_of(bootargs: Option<&str>, name: &str, usual: u64) -> u64 {
    match argument(bootargs, name) {
        None => usual,
        Some(text) => size(text).unwrap_or_else(|| {
            println!(
                "BMLLM: FILES {}={} is not a size; using {}",
                name, text, usual
            );
            usual
        }),
    }
}

impl Files {
    /// The volume, if this boot asked for it.
    pub fn new(bootargs: Option<&str>) -> Option<Shared> {
        let disk = usb::has_disk();
        if argument(bootargs, "bmllm.files") != Some("on") && !disk {
            return None;
        }
        file_share::start_versions_at(crate::board::timer::now_ns());
        let mut files = Files {
            volume: Both {
                memory: RamVolume::new(Limits::new(0)),
                disk: None,
            },
            unflushed: false,
            ejected: false,
            stale: false,
            held: None,
            next_ms: 0,
            polled_ms: 0,
            most: size_of(bootargs, "bmllm.storage.size", u64::MAX),
            disk_bytes: 0,
            replug: (
                argument(bootargs, "bmllm.usbtest")
                    .and_then(|v| v.strip_prefix("replug:")?.parse().ok())
                    .unwrap_or(0),
                REPLUG_MS * 4,
            ),
        };
        if disk {
            let bytes = size_of(bootargs, "bmllm.msc.size", DISK_SIZE);
            match new_disk(bytes) {
                Ok(owner) => {
                    files.volume.disk = Some(owner);
                    files.disk_bytes = bytes;
                    // It was asked for as a USB disk: the computer has it first.
                    if let Err(e) = files.give() {
                        println!("BMLLM: FILES disk stays here: {:?}", e);
                    }
                }
                Err(why) => println!("BMLLM: FILES no USB disk of {} bytes: {}", bytes, why),
            }
        }
        files.measure();
        println!(
            "BMLLM: FILES budget={} heap_free={} disk={:?}",
            files.volume.memory.info().total,
            crate::board::heap::stats().free_bytes,
            files.disk_state()
        );
        Some(Rc::new(RefCell::new(files)))
    }

    /// What the files in memory may use follows the heap: a model that was
    /// loaded since has taken its part. Where little is left, half of it is.
    pub fn measure(&mut self) {
        let memory = &mut self.volume.memory;
        let room = crate::board::heap::stats().free_bytes as u64 + memory.used();
        memory.set_budget((room - KEPT_FREE.min(room / 2)).min(self.most));
    }

    /// Heap held by the USB disk, wherever it is now.
    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    pub fn disk_state(&self) -> Option<Ownership> {
        self.volume.disk.as_ref().map(Owner::state)
    }

    /// The disk to the computer. Refused while files are being written to it.
    pub fn give(&mut self) -> Result<(), FileError> {
        let owner = self.volume.disk.as_mut().ok_or(FileError::NotFound)?;
        let medium = owner.export(false)?;
        self.lend(medium);
        Ok(())
    }

    /// A disk that failed its check to the computer, to be repaired there.
    pub fn give_for_repair(&mut self) -> Result<(), FileError> {
        let owner = self.volume.disk.as_mut().ok_or(FileError::NotFound)?;
        let medium = owner.export_for_repair()?;
        self.lend(medium);
        Ok(())
    }

    fn lend(&mut self, medium: disk::Medium) {
        platform_alioth::failsafe::note(flight_recorder::Kind::DiskGiven, 0);
        self.unflushed = false;
        self.ejected = false;
        // What came before belongs to the last loan.
        let _ = usb::disk_events();
        if self.stale {
            // Not yet: the page is still to be answered, over the same cable.
            let due = crate::board::timer::now_ns() / 1_000_000 + HOLD_MS;
            self.held = Some((medium, due));
        } else {
            usb::disk_attach(medium);
        }
        println!("BMLLM: FILES disk state=HostOwned reconnect={}", self.stale);
    }

    /// The disk back from the computer. `force`: also in the middle of a
    /// command, for a cable that is out.
    pub fn take(&mut self, force: bool) -> Result<Ownership, FileError> {
        if self.disk_state() != Some(Ownership::HostOwned) {
            return Err(FileError::Busy);
        }
        let medium = match self.held.take() {
            // The computer has not had it.
            Some((medium, _)) => {
                self.ejected = true;
                medium
            }
            None => {
                let medium = usb::disk_detach(force).ok_or(FileError::Busy)?;
                self.look();
                self.stale = !self.ejected;
                medium
            }
        };
        // An eject flushes, and nothing can be written after it. A command that
        // was broken off may have been a write.
        let clean = self.ejected || !(self.unflushed || force);
        platform_alioth::failsafe::note(flight_recorder::Kind::DiskTaken, u32::from(clean));
        let owner = self.volume.disk.as_mut().ok_or(FileError::NotFound)?;
        let state = owner.import(medium, clean).map_err(|(e, _)| e)?;
        println!(
            "BMLLM: FILES disk state={:?} why={:?}",
            state,
            owner.reason()
        );
        Ok(state)
    }

    /// A person takes a disk that failed its check as it is, read-only.
    pub fn accept(&mut self) -> Result<(), FileError> {
        self.volume
            .disk
            .as_mut()
            .ok_or(FileError::NotFound)?
            .accept()
    }

    /// A person has the disk emptied.
    pub fn reformat(&mut self) -> Result<(), FileError> {
        let owner = self.volume.disk.as_mut().ok_or(FileError::NotFound)?;
        owner.reformat(LABEL)
    }

    /// Why the disk did not pass its check.
    pub fn disk_reason(&self) -> Option<&'static str> {
        self.volume.disk.as_ref().and_then(Owner::reason)
    }

    fn look(&mut self) {
        let events = usb::disk_events();
        if events.written {
            // Also with a flush in the same look: which came last is not known.
            self.unflushed = true;
        } else if events.synchronised {
            self.unflushed = false;
        }
        self.ejected |= events.ejected;
    }

    /// Notices an eject, and drops uploads that stopped.
    pub fn poll(&mut self, now_ms: u64) {
        // A loop that stood still may have loaded a model.
        let stood = now_ms.saturating_sub(self.polled_ms) >= STOOD_MS;
        self.polled_ms = now_ms;
        if now_ms < self.next_ms && !stood {
            return;
        }
        self.measure();
        self.next_ms = now_ms + POLL_MS;
        self.volume.expire(now_ms, IDLE_MS);
        if self.replug.0 > 0 && now_ms >= self.replug.1 {
            self.replug = (self.replug.0 - 1, now_ms + REPLUG_MS);
            println!("BMLLM: USBTEST replug left={}", self.replug.0);
            usb::reconnect(AWAY_MS);
        }
        if let Some((medium, _)) = self.held.take_if(|(_, due)| now_ms >= *due) {
            // Off the bus first, so that nothing is written from the old mount.
            usb::reconnect(AWAY_MS);
            usb::disk_attach(medium);
            self.stale = false;
            println!("BMLLM: FILES disk given after a reconnect");
        }
        if self.disk_state() == Some(Ownership::HostOwned) {
            self.look();
            if self.ejected {
                // `Busy` while the eject's own status is on its way.
                let _ = self.take(false);
            }
        }
    }
}

fn new_disk(bytes: u64) -> Result<Owner, &'static str> {
    let mut disk = RamDisk::new(bytes).ok_or("not enough memory")?;
    disk::format(&mut disk, LABEL).map_err(|e| match e {
        disk::FormatError::TooSmall => "it must have at least 34M",
        _ => "it could not be formatted",
    })?;
    let mut owner = Owner::new();
    owner
        .attach(Box::new(disk))
        .map_err(|_| "it could not be mounted")?;
    Ok(owner)
}
