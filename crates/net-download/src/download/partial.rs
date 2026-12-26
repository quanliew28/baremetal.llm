//! The partial file: finding it again, checking it and recording it.

use super::{keep_start, Check, Download, Notice, Partial, Reason, State, Why, REHASH_PIECE};
use crate::record::Record;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use file_share::sha256::Sha256;
use file_share::{FileError, Volume, WriteId};

impl Download {
    /// Size and identity are known: what of an earlier try still holds?
    pub(super) fn ready(&mut self, volume: &mut dyn Volume, now: u64) {
        let size = self.size.unwrap_or(0);
        let path = self.record_path();
        let url = self.url.as_ref().map(|u| u.without_query());
        let record = Record::read(volume, &path);
        let open = volume
            .writes()
            .into_iter()
            .find(|w| w.path == self.job.target);
        // An open write is this target's download's only if the volume says so,
        // or this one made it. The record is not proof: it outlives a boot.
        let held = self.partial.as_ref().map(|p| p.write);
        if let Some(write) = &open {
            if held != Some(write.id) && !volume.holds(write.id, self.holder()) {
                return self.fail(Reason::Busy);
            }
        }
        let same = record.as_ref().is_none_or(|r| {
            Some(&r.url) == url.as_ref()
                && r.size == size
                && r.identity == self.identity
                && !self.identity.is_empty()
                && self
                    .wanted
                    .is_none_or(|(w, _)| r.wanted.is_none_or(|o| o == w))
        });
        let had = record.as_ref().is_some_and(|r| r.committed > 0);
        match open {
            // Nothing in it to keep or to tell about.
            Some(write) if write.written == 0 => {
                self.partial = None;
                volume.abort(write.id);
            }
            Some(write) if same && self.ranges => {
                let trusted = self
                    .partial
                    .as_ref()
                    .is_some_and(|p| p.write == write.id && p.hashed == write.written);
                if !trusted {
                    self.partial = None;
                    match record {
                        Some(r) if r.committed <= write.written && write.written <= size => {
                            self.check = Some(check(write.id, write.written, &r));
                        }
                        _ => self.start_over(volume, Why::Unverified),
                    }
                }
            }
            Some(_) => {
                let why = if same { Why::NoRange } else { Why::Changed };
                self.start_over(volume, why);
            }
            None => {
                self.partial = None;
                if had {
                    self.discard(volume);
                    let why = if same { Why::Lost } else { Why::Changed };
                    self.notice = Some(Notice::StartedOver(why));
                }
            }
        }
        if !self.active() {
            return;
        }
        let has_write = self.partial.is_some() || self.check.is_some();
        if !has_write && volume.info_at(&self.job.target).free < size {
            return self.fail(Reason::File(FileError::Full));
        }
        self.state = State::Ready;
        if self.auto {
            self.begin(volume, now);
        }
    }

    /// Checks, loads or finishes, whichever is next.
    pub(super) fn begin(&mut self, volume: &mut dyn Volume, now: u64) {
        self.auto = true;
        if self.check.is_some() {
            self.state = State::Checking;
            return;
        }
        if !self.ensure_write(volume) {
            return;
        }
        self.state = State::Loading;
        let done = self.partial.as_ref().map_or(0, |p| p.hashed);
        self.recorded = done;
        self.rate.clear();
        self.rate.note(now, done);
        if Some(done) == self.size {
            self.finish(volume);
        } else {
            self.connect(now, Some(done));
        }
    }

    /// Opens the write and notes what it is for.
    pub(super) fn ensure_write(&mut self, volume: &mut dyn Volume) -> bool {
        if let Some(partial) = &self.partial {
            let written = volume.progress(partial.write).map(|p| p.written);
            if written == Ok(partial.hashed) {
                return true;
            }
            // The volume dropped it, as after too long without a tick.
            self.start_over(volume, Why::Lost);
            if !self.active() {
                return false;
            }
        }
        match volume.create(&self.job.target, self.size, self.job.replace) {
            Ok(write) => {
                self.partial = Some(Partial {
                    write,
                    hash: Sha256::new(),
                    hashed: 0,
                    start: [0; 8],
                });
                self.recorded = 0;
                let _ = volume.hold(write, self.holder());
                self.save(volume);
                true
            }
            Err(FileError::Exists) => {
                self.fail(Reason::Exists);
                false
            }
            Err(error) => {
                self.fail(Reason::File(error));
                false
            }
        }
    }

    /// Writes the record. A failure only costs the resuming.
    pub(super) fn save(&mut self, volume: &mut dyn Volume) {
        let (Some(partial), Some(url), Some(size)) = (&self.partial, &self.url, self.size) else {
            return;
        };
        let record = Record {
            url: url.without_query(),
            identity: self.identity.clone(),
            size,
            committed: partial.hashed,
            prefix: partial.hash.clone().finish(),
            wanted: self.wanted.map(|(w, _)| w),
            name: String::from(self.job.target.rsplit('/').next().unwrap_or("")),
        };
        let path = self.record_path();
        if record.write(volume, &path).is_ok() {
            self.recorded = record.committed;
            self.record = Some(record);
        }
    }

    /// Hashes the next piece of what was there.
    pub(super) fn check_piece(&mut self, volume: &mut dyn Volume, now: u64) {
        let Some(mut check) = self.check.take() else {
            return;
        };
        let at = check.partial.hashed;
        if at == check.committed && check.partial.hash.clone().finish() != check.prefix {
            return self.unverified(volume, check.partial.write, now);
        }
        if at == check.end {
            let start = check.partial.start;
            self.partial = Some(check.partial);
            if !self.looks_right(&start, at) {
                self.discard(volume);
                return self.fail(Reason::NotGguf);
            }
            return self.begin(volume, now);
        }
        // Stop at the recorded length, to compare there.
        let stop = if at < check.committed {
            check.committed
        } else {
            check.end
        };
        let want = usize::try_from(stop - at).map_or(REHASH_PIECE, |l| l.min(REHASH_PIECE));
        let mut piece = Vec::new();
        if piece.try_reserve_exact(want).is_err() {
            self.check = Some(check);
            return;
        }
        piece.resize(want, 0);
        match volume.read_staged(check.partial.write, self.holder(), at, &mut piece) {
            Ok(n) if n > 0 && n <= want => {
                check.partial.hash.update(&piece[..n]);
                keep_start(&mut check.partial.start, at, &piece[..n]);
                check.partial.hashed += n as u64;
                self.check = Some(check);
            }
            _ => self.unverified(volume, check.partial.write, now),
        }
    }

    fn unverified(&mut self, volume: &mut dyn Volume, write: WriteId, now: u64) {
        volume.abort(write);
        self.start_over(volume, Why::Unverified);
        if self.active() {
            self.begin(volume, now);
        }
    }
}

fn check(write: WriteId, end: u64, record: &Record) -> Box<Check> {
    Box::new(Check {
        partial: Partial {
            write,
            hash: Sha256::new(),
            hashed: 0,
            start: [0; 8],
        },
        end,
        committed: record.committed,
        prefix: record.prefix,
    })
}
