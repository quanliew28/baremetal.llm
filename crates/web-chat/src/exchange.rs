//! What the server and its file modules ([`crate::api`], [`crate::dav`]) say to
//! each other: this is the seam for a module that answers files.
//!
//! A module is given the [`crate::http::Head`] of a request, after its host,
//! code and origin were checked, and the volume. It answers at once, or takes
//! the body piece by piece.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use file_share::{Volume, WriteId};

use crate::{dav, http};

/// An answer: bytes in memory, and after them perhaps a part of a file that is
/// read as the socket has room.
pub struct Response {
    /// The head, and any body that is short.
    pub bytes: Vec<u8>,
    pub file: Option<FileBody>,
}

impl From<Vec<u8>> for Response {
    fn from(bytes: Vec<u8>) -> Self {
        Self { bytes, file: None }
    }
}

/// The bytes `at..end` of a file. Its connection is cut if the file changes, so
/// that two contents are never sent as one.
pub struct FileBody {
    pub path: String,
    pub version: u64,
    pub at: u64,
    pub end: u64,
}

/// The taker of a request body.
pub trait Sink {
    /// The next piece. An error ends the request with that answer.
    fn data(&mut self, volume: &mut dyn Volume, piece: &[u8]) -> Result<(), Response>;

    /// All of the body has come.
    fn end(&mut self, volume: &mut dyn Volume) -> Response;

    /// [`Self::end`] for a taker that needs the locks, or has more to do than
    /// one poll may. A [`Next::Body`] makes no sense here.
    fn finish(&mut self, volume: &mut dyn Volume, _: &mut dav::State) -> Next {
        Next::Reply(self.end(volume))
    }

    /// A write to abort if the body does not come to its end.
    fn unfinished(&self) -> Option<WriteId> {
        None
    }

    /// Whether this is a file on its way: they are counted, and limited.
    fn transfer(&self) -> bool {
        false
    }
}

/// Work that goes on over several polls and writes its whole answer itself.
pub trait Job {
    /// One bounded piece of it. What is put in `out`, which is empty, is sent
    /// before the next step. True: that was the last one.
    fn step(&mut self, volume: &mut dyn Volume, dav: &mut dav::State, out: &mut Vec<u8>) -> bool;

    /// The connection ended before the last step: take back what was begun.
    /// False: something could not be taken back yet, so call again later.
    fn abandon(&mut self, _: &mut dyn Volume) -> bool {
        true
    }

    /// After the last step: whether [`Self::abandon`] has still to be called.
    fn leftover(&self) -> bool {
        false
    }

    /// As [`Sink::transfer`].
    fn transfer(&self) -> bool {
        false
    }
}

/// What a module does with a request.
pub enum Next {
    Reply(Response),
    Body(Box<dyn Sink>),
    Job(Box<dyn Job>),
}

/// A body that is taken whole, then acted on. The head was refused if it
/// announced more than [`http::MAX_BODY`].
pub struct Whole<F> {
    bytes: Vec<u8>,
    then: Option<F>,
}

impl<F: FnOnce(&mut dyn Volume, &[u8]) -> Response> Whole<F> {
    pub fn new(then: F) -> Self {
        Self {
            bytes: Vec::new(),
            then: Some(then),
        }
    }
}

impl<F: FnOnce(&mut dyn Volume, &[u8]) -> Response> Sink for Whole<F> {
    fn data(&mut self, _: &mut dyn Volume, piece: &[u8]) -> Result<(), Response> {
        if piece.len() > http::MAX_BODY - self.bytes.len()
            || self.bytes.try_reserve(piece.len()).is_err()
        {
            return Err(http::answer(413, "text/plain", b"refused").into());
        }
        self.bytes.extend_from_slice(piece);
        Ok(())
    }

    fn end(&mut self, volume: &mut dyn Volume) -> Response {
        match self.then.take() {
            Some(then) => then(volume, &self.bytes),
            None => http::answer(500, "text/plain", b"").into(),
        }
    }
}
