//! Reading pages ahead on the caller's thread. See
//! `docs/phase61/CONTRACTS.md`.

use alloc::vec::Vec;

use crate::page::PageStore;
use crate::{try_vec, ContextError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Queued,
    /// Already queued or read; nothing was added.
    Duplicate,
    /// Every buffer is in use. Take one or `cancel_all`.
    Full,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Free,
    Queued,
    Ready,
    Failed(ContextError),
}

#[derive(Clone, Debug)]
struct Entry {
    slot: u16,
    page: u64,
    state: State,
    generation: u64,
    /// Reads are made in the order of the requests.
    order: u64,
}

/// A fixed ring of page buffers. Extent `page` holds the page of slot `s` at
/// `s * page_bytes`.
#[derive(Debug)]
pub struct Prefetcher {
    page_bytes: usize,
    entries: Vec<Entry>,
    data: Vec<u8>,
    generation: u64,
    order: u64,
    hits: u64,
}

impl Prefetcher {
    pub fn new(ring: usize, page_bytes: usize) -> Result<Self, ContextError> {
        if ring == 0 || page_bytes == 0 {
            return Err(ContextError::Invalid("prefetch ring size"));
        }
        let bytes = ring.checked_mul(page_bytes).ok_or(ContextError::Budget {
            needed: u64::MAX,
            allowed: usize::MAX as u64,
        })?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(ring)
            .map_err(|_| ContextError::AllocFailed)?;
        entries.resize(
            ring,
            Entry {
                slot: 0,
                page: 0,
                state: State::Free,
                generation: 0,
                order: 0,
            },
        );
        Ok(Self {
            page_bytes,
            entries,
            data: try_vec(bytes)?,
            generation: 0,
            order: 0,
            hits: 0,
        })
    }

    pub fn bytes(&self) -> u64 {
        (self.data.len() + self.entries.len() * size_of::<Entry>()) as u64
    }

    /// Buffers taken that were ready.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Requests not yet read.
    pub fn pending(&self) -> usize {
        (0..self.entries.len())
            .filter(|&i| self.live(i) && self.entries[i].state == State::Queued)
            .count()
    }

    fn live(&self, i: usize) -> bool {
        let e = &self.entries[i];
        e.state != State::Free && e.generation == self.generation
    }

    fn find(&self, slot: u16, page: u64) -> Option<usize> {
        (0..self.entries.len())
            .find(|&i| self.live(i) && self.entries[i].slot == slot && self.entries[i].page == page)
    }

    /// Asks for a page. A request whose read failed is queued again.
    pub fn request(&mut self, slot: u16, page: u64) -> Request {
        let i = match self.find(slot, page) {
            Some(i) if matches!(self.entries[i].state, State::Failed(_)) => i,
            Some(_) => return Request::Duplicate,
            None => match (0..self.entries.len()).find(|&i| !self.live(i)) {
                Some(i) => i,
                None => return Request::Full,
            },
        };
        self.order += 1;
        self.entries[i] = Entry {
            slot,
            page,
            state: State::Queued,
            generation: self.generation,
            order: self.order,
        };
        Request::Queued
    }

    /// Makes at most `reads` reads, oldest request first, and returns how
    /// many it made. A failed read is kept for `take` to report.
    pub fn poll(&mut self, store: &mut dyn PageStore, reads: usize) -> usize {
        let mut made = 0;
        while made < reads {
            let Some(i) = (0..self.entries.len())
                .filter(|&i| self.live(i) && self.entries[i].state == State::Queued)
                .min_by_key(|&i| self.entries[i].order)
            else {
                break;
            };
            let e = &mut self.entries[i];
            let buf = &mut self.data[i * self.page_bytes..][..self.page_bytes];
            let result = usize::from(e.slot)
                .checked_mul(self.page_bytes)
                .ok_or(ContextError::Invalid("page offset"))
                .and_then(|at| store.read(e.page, at, buf));
            e.state = match result {
                Ok(()) => State::Ready,
                Err(err) => State::Failed(err),
            };
            made += 1;
        }
        made
    }

    /// The bytes of a page that was read, or why it was not, and frees its
    /// buffer. `None` if it was not asked for, was cancelled or is not read
    /// yet. The bytes are not validated; the caller opens the page.
    pub fn take(&mut self, slot: u16, page: u64) -> Option<Result<&[u8], ContextError>> {
        let i = self.find(slot, page)?;
        match &self.entries[i].state {
            State::Ready => {
                self.entries[i].state = State::Free;
                self.hits += 1;
                Some(Ok(&self.data[i * self.page_bytes..][..self.page_bytes]))
            }
            State::Failed(e) => {
                let e = e.clone();
                self.entries[i].state = State::Free;
                Some(Err(e))
            }
            State::Free | State::Queued => None,
        }
    }

    /// Drops what is queued or held of an extent that was replaced or removed.
    pub fn forget(&mut self, page: u64) {
        for e in &mut self.entries {
            if e.page == page {
                e.state = State::Free;
            }
        }
    }

    /// Makes every earlier request stale.
    pub fn cancel_all(&mut self) {
        self.generation += 1;
    }
}
