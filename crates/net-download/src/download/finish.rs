//! The last checks, then the file gets its name.

use super::{Download, Reason, Report, State};
use file_share::{FileError, Volume};

impl Download {
    pub(super) fn finish(&mut self, volume: &mut dyn Volume) {
        self.state = State::Checking;
        self.link = None;
        let (Some(partial), Some(size)) = (&self.partial, self.size) else {
            return self.fail(Reason::WrongSize);
        };
        let written = volume.progress(partial.write).map(|p| p.written);
        if partial.hashed != size || written != Ok(size) {
            self.discard(volume);
            return self.fail(Reason::WrongSize);
        }
        // A file shorter than a GGUF header is no GGUF file either.
        let mut start = partial.start;
        if size < 8 {
            start = [0; 8];
        }
        if !self.looks_right(&start, 8) {
            self.discard(volume);
            return self.fail(Reason::NotGguf);
        }
        let sha256 = partial.hash.clone().finish();
        let write = partial.write;
        if self.wanted.is_some_and(|(wanted, _)| wanted != sha256) {
            self.discard(volume);
            return self.fail(Reason::Http(net_http::Error::Digest));
        }
        match volume.commit(write, Some(&sha256)) {
            Ok(_) => {
                self.partial = None;
                let _ = volume.remove(&self.record_path(), false);
                self.record = None;
                self.report = Some(Report {
                    size,
                    sha256,
                    matched: self.wanted.map(|(_, origin)| origin),
                });
                self.state = State::Done;
            }
            Err(FileError::Digest) => {
                // The volume has dropped the write.
                self.partial = None;
                self.discard(volume);
                self.fail(Reason::File(FileError::Digest));
            }
            Err(error) => self.fail(Reason::File(error)),
        }
    }
}
