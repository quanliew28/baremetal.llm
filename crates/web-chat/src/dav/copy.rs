//! `COPY` and `MOVE`, and the moves of the file API that no rename can do. A
//! copy goes a piece a poll. It is built under another name and takes the
//! target's place at the end, so that one that fails leaves the target as it
//! was. A move within one storage is a rename; across the memory and the USB
//! disk it is a copy, and the source is removed only after it.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use file_share::both::DISK;
use file_share::{FileError, Volume, WriteId};

use super::lock::{below, same, Change, State};
use super::{conditions, empty, failed, guard, join, parent, resolve, status_of};
use crate::api;
use crate::exchange::{Job, Next, Response};
use crate::http::{self, Head};

/// The most bytes and entries of one step: what bounds a poll.
const STEP_BYTES: usize = 1 << 20;
const STEP_ENTRIES: usize = 32;
const PIECE: usize = 64 * 1024;
const BATCH: usize = 16;

/// A name in `folder` that nothing has.
fn spare(volume: &dyn Volume, folder: &str) -> Result<String, FileError> {
    (0..1000)
        .map(|n| join(folder, &format!(".bmllm-tmp-{n}")))
        .find(|p| {
            // A file being written is not seen by `stat`.
            volume.stat(p) == Err(FileError::NotFound)
                && !volume.writes().iter().any(|w| same(&w.path, p))
        })
        .ok_or(FileError::Exists)
}

/// What differs when a file, or the entries of a folder, did. A folder's own
/// version does not change on the disk when a file is added to it.
fn stamp(volume: &dyn Volume, path: &str) -> Result<u64, FileError> {
    let e = volume.stat(path)?;
    if !e.directory {
        return Ok(e.version);
    }
    // FNV-1a.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    };
    let mut after: Option<String> = None;
    loop {
        let entries = volume.list(path, after.as_deref(), BATCH)?;
        for e in &entries {
            add(e.name.as_bytes());
            add(&[0, u8::from(e.directory)]);
            add(&e.size.to_le_bytes());
            add(&e.version.to_le_bytes());
        }
        match entries.last() {
            Some(last) if entries.len() == BATCH => after = Some(last.name.clone()),
            _ => return Ok(hash),
        }
    }
}

fn on_disk(path: &str) -> bool {
    path == DISK || below(path, DISK)
}

/// Put `from` where `to` is. What was there goes only if all of this works.
fn replace(volume: &mut dyn Volume, from: &str, to: &str) -> Result<(), FileError> {
    // One step where the volume can, which also knows when both names are one
    // file.
    match volume.rename(from, to, true) {
        Err(FileError::NotEmpty | FileError::WrongKind) => {}
        done => return done,
    }
    let aside = spare(volume, parent(to))?;
    volume.rename(to, &aside, false)?;
    if let Err(e) = volume.rename(from, to, false) {
        volume.rename(&aside, to, false)?;
        return Err(e);
    }
    // A model in use may be inside what was there.
    if let Err(e) = volume.remove(&aside, true) {
        volume.rename(to, from, false)?;
        volume.rename(&aside, to, false)?;
        return Err(e);
    }
    Ok(())
}

/// Who asked: what forbids the last step, and how the answer is written.
enum Caller {
    Dav(Head),
    Api,
}

impl Caller {
    fn failure(&self, error: FileError) -> Response {
        match self {
            Self::Dav(_) => empty(status_of(error)),
            Self::Api => api::failed(error),
        }
    }
}

struct Frame {
    /// Below the source, `""` for itself.
    path: String,
    after: Option<String>,
}

/// The file that is being copied now.
struct Current {
    from: String,
    id: WriteId,
    at: u64,
    size: u64,
    version: u64,
}

struct Copy {
    caller: Caller,
    from: String,
    to: String,
    /// Where it is built: `to`, or another name.
    stage: String,
    /// Whether the first step has made anything.
    started: bool,
    deep: bool,
    existed: bool,
    moving: bool,
    folder: bool,
    frames: Vec<Frame>,
    /// Entries of a folder that are not yet copied, below the source.
    queue: Vec<(String, bool)>,
    current: Option<Current>,
    /// One file written in place: committed only when nothing forbids it.
    held: Option<WriteId>,
    /// Of a move: the [`stamp`]s of the folders, or of the one file, when read.
    seen: Vec<(String, u64)>,
    piece: Vec<u8>,
    /// What was built could not be removed: the disk it is on is away.
    left: bool,
}

impl Copy {
    /// The first of the work. Not done before the job is let in.
    fn start(&mut self, volume: &mut dyn Volume) -> Result<(), FileError> {
        // A file takes the place of a file in one step, by its commit.
        let over_folder = || volume.stat(&self.to).is_ok_and(|e| e.directory);
        if self.folder || over_folder() {
            self.stage = spare(volume, parent(&self.to))?;
        }
        if !self.folder {
            self.open(volume, "")?;
        } else {
            volume.mkdir(&self.stage)?;
            if self.deep {
                self.frames.push(Frame {
                    path: String::new(),
                    after: None,
                });
            }
        }
        self.started = true;
        Ok(())
    }

    /// Begin the copy of the file `rel` below the source.
    fn open(&mut self, volume: &mut dyn Volume, rel: &str) -> Result<(), FileError> {
        let from = join(&self.from, rel);
        let e = volume.stat(&from)?;
        let id = volume.create(&join(&self.stage, rel), Some(e.size), true)?;
        if self.moving && !self.folder {
            self.seen.push((from.clone(), e.version));
        }
        self.current = Some(Current {
            from,
            id,
            at: 0,
            size: e.size,
            version: e.version,
        });
        Ok(())
    }

    /// Some bytes of the current file; how many.
    fn bytes(&mut self, volume: &mut dyn Volume) -> Result<usize, FileError> {
        let Some(c) = &mut self.current else {
            return Ok(0);
        };
        // Two contents must not become one copy.
        if volume.stat(&c.from)?.version != c.version {
            return Err(FileError::Busy);
        }
        let left = usize::try_from(c.size - c.at).unwrap_or(usize::MAX);
        let n = left.min(self.piece.len());
        if n > 0 {
            let got = volume.read_at(&c.from, c.at, &mut self.piece[..n])?;
            if got == 0 || got > n {
                return Err(FileError::Io);
            }
            volume.write_at(c.id, c.at, &self.piece[..got])?;
            c.at += got as u64;
        }
        if c.at == c.size {
            if self.stage == self.to && !self.folder {
                self.held = Some(c.id);
            } else {
                volume.commit(c.id, None)?;
            }
            self.current = None;
        }
        Ok(n)
    }

    /// The next entry of the tree: a folder is made, a file is opened. False:
    /// there is none.
    fn entry(&mut self, volume: &mut dyn Volume) -> Result<bool, FileError> {
        if let Some((rel, folder)) = self.queue.pop() {
            if folder {
                volume.mkdir(&join(&self.stage, &rel))?;
                self.frames.push(Frame {
                    path: rel,
                    after: None,
                });
            } else {
                self.open(volume, &rel)?;
            }
            return Ok(true);
        }
        let Some(frame) = self.frames.last_mut() else {
            return Ok(false);
        };
        let source = join(&self.from, &frame.path);
        if self.moving && frame.after.is_none() {
            let as_read = stamp(volume, &source)?;
            self.seen.push((source.clone(), as_read));
        }
        let entries = volume.list(&source, frame.after.as_deref(), BATCH)?;
        let folder = frame.path.clone();
        match entries.last() {
            Some(last) if entries.len() == BATCH => frame.after = Some(last.name.clone()),
            _ => {
                self.frames.pop();
            }
        }
        let found = entries.into_iter();
        self.queue
            .extend(found.map(|e| (join(&folder, &e.name), e.directory)));
        Ok(true)
    }

    /// One step's worth of work. True: the tree is copied.
    fn advance(&mut self, volume: &mut dyn Volume) -> Result<bool, FileError> {
        let (mut bytes, mut entries) = (0, 0);
        while bytes < STEP_BYTES && entries < STEP_ENTRIES {
            if self.current.is_some() {
                bytes += self.bytes(volume)?;
            } else if self.entry(volume)? {
                entries += 1;
            } else {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the locks still allow it.
    fn guarded(&self, state: &State) -> Result<(), Response> {
        let Caller::Dav(head) = &self.caller else {
            return Ok(());
        };
        let target = Change {
            path: &self.to,
            member: !self.existed,
            tree: true,
        };
        guard(head, state, &[target])?;
        if self.moving {
            let source = Change {
                path: &self.from,
                member: true,
                tree: true,
            };
            guard(head, state, &[source])?;
        }
        Ok(())
    }

    /// Put the copy in its place, and remove the source of a move.
    fn settle(&mut self, volume: &mut dyn Volume) -> Result<(), FileError> {
        // What was added or changed in the source meanwhile would be lost.
        let changed = |(path, as_read): &(String, u64)| stamp(volume, path) != Ok(*as_read);
        if self.seen.iter().any(changed) {
            return Err(FileError::Busy);
        }
        if let Some(id) = self.held {
            volume.commit(id, None)?;
            self.held = None;
        } else if self.stage != self.to {
            replace(volume, &self.stage, &self.to)?;
        }
        if self.moving {
            if let Err(e) = volume.remove(&self.from, true) {
                // Refused, the source is whole: what is new at the target can
                // go. What took another's place stays, whole too. A device
                // that failed may have lost the source already: then the copy
                // is all there is.
                let whole = !matches!(e, FileError::Io | FileError::Corrupt);
                if whole && !self.existed {
                    let _ = volume.remove(&self.to, true);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn finish(&mut self, volume: &mut dyn Volume, state: &mut State) -> Response {
        state.prune(volume);
        let done = self
            .guarded(state)
            .and_then(|()| self.settle(volume).map_err(|e| self.caller.failure(e)));
        match done {
            Ok(()) => {
                state.prune(volume);
                match self.caller {
                    Caller::Dav(_) => empty(if self.existed { 204 } else { 201 }),
                    Caller::Api => http::answer(200, "application/json", b"{}").into(),
                }
            }
            Err(refused) => {
                // What is left over is asked for with `leftover`.
                self.abandon(volume);
                refused
            }
        }
    }
}

impl Job for Copy {
    fn step(&mut self, volume: &mut dyn Volume, state: &mut State, out: &mut Vec<u8>) -> bool {
        let started = match self.started {
            true => Ok(()),
            false => self.start(volume),
        };
        match started.and_then(|()| self.advance(volume)) {
            Ok(false) => false,
            Ok(true) => {
                *out = self.finish(volume, state).bytes;
                true
            }
            Err(e) => {
                self.abandon(volume);
                *out = self.caller.failure(e).bytes;
                true
            }
        }
    }

    fn abandon(&mut self, volume: &mut dyn Volume) -> bool {
        let open = self.current.take().map(|c| c.id);
        for id in open.into_iter().chain(self.held.take()) {
            volume.abort(id);
        }
        // Only what `start` made: the spare name was free then.
        self.left = self.started
            && self.stage != self.to
            && matches!(
                volume.remove(&self.stage, true),
                Err(FileError::Busy | FileError::ReadOnly)
            );
        !self.left
    }

    fn leftover(&self) -> bool {
        self.left
    }

    fn transfer(&self) -> bool {
        true
    }
}

/// A copy, or a move, of `from` to `to`, not yet begun. What can be told
/// without changing anything is told here; the rest by the first step.
fn job(
    volume: &mut dyn Volume,
    caller: Caller,
    from: String,
    to: String,
    moving: bool,
    deep: bool,
) -> Result<Box<Copy>, FileError> {
    let source = volume.stat(&from)?;
    if !volume.stat(parent(&to)).is_ok_and(|e| e.directory) {
        return Err(FileError::NoParent);
    }
    // The disk's own folder stays where and what it is.
    if to == DISK || (moving && from == DISK) {
        return Err(FileError::ReadOnly);
    }
    if moving && source.busy {
        return Err(FileError::Busy);
    }
    let mut piece = Vec::new();
    piece
        .try_reserve_exact(PIECE)
        .map_err(|_| FileError::Full)?;
    piece.resize(PIECE, 0);
    Ok(Box::new(Copy {
        caller,
        stage: to.clone(),
        existed: volume.stat(&to).is_ok(),
        from,
        to,
        started: false,
        deep,
        moving,
        folder: source.directory,
        frames: Vec::new(),
        queue: Vec::new(),
        current: None,
        held: None,
        seen: Vec::new(),
        piece,
        left: false,
    }))
}

/// A move of the file API across the two storages. The paths are
/// checked ones, not the root.
pub(crate) fn relocate(
    volume: &mut dyn Volume,
    from: &str,
    to: &str,
    replace: bool,
) -> Result<Next, FileError> {
    let source = volume.stat(from)?;
    if from == to {
        return Ok(Next::Reply(
            http::answer(200, "application/json", b"{}").into(),
        ));
    }
    if below(to, from) || below(from, to) {
        return Err(FileError::BadPath);
    }
    // As a rename: a file over a file, a folder over an empty one.
    if let Ok(old) = volume.stat(to) {
        if !replace {
            return Err(FileError::Exists);
        }
        if old.directory != source.directory {
            return Err(FileError::WrongKind);
        }
        if old.directory && !volume.list(to, None, 1)?.is_empty() {
            return Err(FileError::NotEmpty);
        }
    }
    let copy = job(volume, Caller::Api, from.into(), to.into(), true, true)?;
    Ok(Next::Job(copy))
}

struct Order {
    to: String,
    existed: bool,
}

/// Everything that can be told before anything is changed.
fn checked(head: &Head, volume: &dyn Volume, state: &State, from: &str) -> Result<Order, Response> {
    let moving = head.method == "MOVE";
    let url = head.header("destination").ok_or_else(|| empty(400))?;
    let to = resolve(head, url).map_err(empty)?;
    let overwrite = match head.header("overwrite") {
        None | Some("T") | Some("t") => true,
        Some("F") | Some("f") => false,
        Some(_) => return Err(empty(400)),
    };
    match head.header("depth") {
        None => {}
        Some(d) if d.eq_ignore_ascii_case("infinity") => {}
        Some("0") if !moving => {}
        Some(_) => return Err(empty(400)),
    }
    volume.stat(from).map_err(failed)?;
    // Another spelling of a name on the disk: a move gives it that one.
    let itself = same(&to, from);
    // Onto itself, into itself, or over a folder that holds it.
    let onto = itself && (to == from || !moving);
    if from.is_empty() || to.is_empty() || onto || below(&to, from) || below(from, &to) {
        return Err(empty(403));
    }
    if !volume.stat(parent(&to)).is_ok_and(|e| e.directory) {
        return Err(empty(409));
    }
    let old = volume.stat(&to).ok().filter(|_| !itself);
    if old.is_some() && !overwrite {
        return Err(empty(412));
    }
    conditions(head, volume, state, from)?;
    let target = Change {
        path: &to,
        member: old.is_none(),
        tree: true,
    };
    guard(head, state, &[target])?;
    if moving {
        let gone = Change {
            path: from,
            member: true,
            tree: true,
        };
        guard(head, state, &[gone])?;
    }
    Ok(Order {
        existed: old.is_some(),
        to,
    })
}

fn begin(
    head: &Head,
    volume: &mut dyn Volume,
    state: &mut State,
    from: String,
) -> Result<Next, Response> {
    let order = checked(head, volume, state, &from)?;
    let moving = head.method == "MOVE";
    if moving && on_disk(&from) == on_disk(&order.to) {
        replace(volume, &from, &order.to).map_err(failed)?;
        // Locks do not move with a file.
        state.moved(&from);
        state.prune(volume);
        return Ok(Next::Reply(empty(if order.existed { 204 } else { 201 })));
    }
    let deep = head.header("depth") != Some("0");
    let caller = Caller::Dav(head.clone());
    let copy = job(volume, caller, from, order.to, moving, deep).map_err(failed)?;
    Ok(Next::Job(copy))
}

pub fn serve(head: &Head, volume: &mut dyn Volume, state: &mut State, from: String) -> Next {
    begin(head, volume, state, from).unwrap_or_else(Next::Reply)
}
