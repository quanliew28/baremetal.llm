//! Who has the one model: the person at the phone first, then one request at a
//! time, in the order they came.

use crate::error::ApiError;

/// Requests that wait behind the one that runs.
pub const QUEUE: usize = 2;
/// The longest a request waits to begin.
pub const QUEUE_MS: u64 = 60_000;
/// After the user's reply, the model stays theirs this long, for the next
/// message.
pub const LOCAL_GRACE_MS: u64 = 15_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Run it now; [`Scheduler::done`] when it is over.
    Start(JobId),
    /// It waited too long: answer [`ApiError::QUEUE_TIMEOUT`].
    Expired(JobId),
}

#[derive(Debug, Default)]
pub struct Scheduler {
    running: Option<JobId>,
    /// Oldest first.
    queue: [Option<(JobId, u64)>; QUEUE + 1],
    last: u64,
    local: bool,
    local_until: u64,
}

impl Scheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn running(&self) -> Option<JobId> {
        self.running
    }

    fn waiting(&self) -> usize {
        self.queue.iter().flatten().count()
    }

    /// A new request. It begins with a later [`Scheduler::poll`].
    pub fn submit(&mut self, now_ms: u64) -> Result<JobId, ApiError> {
        if self.local {
            return Err(ApiError::IN_USE);
        }
        if self.waiting() + usize::from(self.running.is_some()) > QUEUE {
            return Err(ApiError::QUEUE_FULL);
        }
        let free = self.queue.iter_mut().find(|q| q.is_none());
        let free = free.ok_or(ApiError::QUEUE_FULL)?;
        self.last = self.last.wrapping_add(1);
        let id = JobId(self.last);
        *free = Some((id, now_ms));
        Ok(id)
    }

    /// Takes the job at `at`, keeping the order of the others.
    fn remove(&mut self, at: usize) -> Option<JobId> {
        let id = self.queue[at].take()?.0;
        self.queue[at..].rotate_left(1);
        Some(id)
    }

    /// Call until `None`. `ready`: whether a job may start now; while the
    /// phone cools or loads, waiting ones only age.
    pub fn poll(&mut self, now_ms: u64, ready: bool) -> Option<Event> {
        let expired = self
            .queue
            .iter()
            .position(|q| q.is_some_and(|(_, since)| now_ms.saturating_sub(since) >= QUEUE_MS));
        if let Some(at) = expired {
            return self.remove(at).map(Event::Expired);
        }
        if !ready || self.local || now_ms < self.local_until || self.running.is_some() {
            return None;
        }
        self.running = self.remove(0);
        self.running.map(Event::Start)
    }

    /// The user at the phone sends, speaks or loads a model. A running request
    /// is over: cancel it at once, before the user's turn begins, and answer
    /// its client [`ApiError::IN_USE`]. Waiting ones stay.
    #[must_use]
    pub fn local_begins(&mut self) -> Option<JobId> {
        self.local = true;
        self.running.take()
    }

    pub fn local_ends(&mut self, now_ms: u64) {
        if self.local {
            self.local = false;
            self.local_until = now_ms.saturating_add(LOCAL_GRACE_MS);
        }
    }

    /// The connection is gone. `true`: the job was running, cancel the model.
    #[must_use]
    pub fn gone(&mut self, id: JobId) -> bool {
        if self.running == Some(id) {
            self.running = None;
            return true;
        }
        let at = self.queue.iter().position(|q| q.is_some_and(|q| q.0 == id));
        if let Some(at) = at {
            self.remove(at);
        }
        false
    }

    pub fn done(&mut self, id: JobId) {
        if self.running == Some(id) {
            self.running = None;
        }
    }
}
