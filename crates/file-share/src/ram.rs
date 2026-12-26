//! Files in memory.
//!
//! A file of known size is one allocation, made at `create`, so that a model
//! can be used where it lies. A file of unknown size is a list of chunks, so
//! that growing never needs the old and the new copy at once; it is joined
//! only if it is pinned.

use crate::writes::{Open, Table};
use crate::{
    check_path, version, Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId,
    MAX_DEPTH, MAX_NAME, MAX_PATH,
};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Deref;

/// The first byte of a pinned file is on such a boundary, as a model's
/// tensors want it.
pub const ALIGN: usize = 64;
/// The piece in which a file of unknown size grows.
pub const CHUNK: usize = 1 << 20;

/// What a volume may use. `budget` covers file bytes and entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub budget: u64,
    /// Files and directories, those being written included.
    pub max_entries: usize,
    pub max_writes: usize,
    /// No single allocation for file bytes is larger; `usize::MAX` leaves it
    /// to the heap. Tests use it to make allocations fail.
    pub largest_allocation: usize,
}

impl Limits {
    pub const fn new(budget: u64) -> Self {
        Self {
            budget,
            max_entries: 4096,
            max_writes: 8,
            largest_allocation: usize::MAX,
        }
    }
}

/// Bytes that begin at an [`ALIGN`] boundary inside one allocation.
struct Buf {
    bytes: Vec<u8>,
    pad: usize,
}

impl Buf {
    fn new(len: u64, largest: usize) -> Result<Self, FileError> {
        let mut bytes: Vec<u8> = Vec::new();
        let mut pad = 0;
        if len != 0 {
            let want = usize::try_from(len)
                .ok()
                .and_then(|len| len.checked_add(ALIGN - 1))
                .filter(|&want| want <= largest)
                .ok_or(FileError::Full)?;
            bytes.try_reserve_exact(want).map_err(|_| FileError::Full)?;
            pad = bytes.as_ptr().align_offset(ALIGN).min(ALIGN - 1);
            bytes.resize(pad, 0);
        }
        Ok(Self { bytes, pad })
    }

    fn slice(&self) -> &[u8] {
        &self.bytes[self.pad..]
    }
}

enum Data {
    Whole(Arc<Buf>),
    Chunks(Vec<Vec<u8>>),
}

impl Data {
    fn cost(&self) -> u64 {
        match self {
            Self::Whole(buf) => buf.bytes.capacity() as u64,
            Self::Chunks(chunks) => {
                let bytes: usize = chunks.iter().map(Vec::capacity).sum();
                (bytes + chunks.capacity() * size_of::<Vec<u8>>()) as u64
            }
        }
    }

    fn len(&self) -> u64 {
        match self {
            Self::Whole(buf) => buf.slice().len() as u64,
            Self::Chunks(chunks) => chunks.iter().map(|c| c.len() as u64).sum(),
        }
    }

    fn pinned(&self) -> bool {
        matches!(self, Self::Whole(buf) if Arc::strong_count(buf) > 1)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> usize {
        match self {
            Self::Whole(buf) => read_pieces([buf.slice()], offset, out),
            Self::Chunks(chunks) => read_pieces(chunks.iter().map(Vec::as_slice), offset, out),
        }
    }
}

/// From `offset` of the pieces laid end to end, as much as `out` takes.
fn read_pieces<'a>(
    pieces: impl IntoIterator<Item = &'a [u8]>,
    offset: u64,
    out: &mut [u8],
) -> usize {
    let Ok(mut skip) = usize::try_from(offset) else {
        return 0;
    };
    let mut done = 0;
    for piece in pieces {
        if skip >= piece.len() {
            skip -= piece.len();
            continue;
        }
        let n = (piece.len() - skip).min(out.len() - done);
        out[done..done + n].copy_from_slice(&piece[skip..skip + n]);
        done += n;
        skip = 0;
    }
    done
}

/// A file's bytes, kept unchanged for as long as this lives.
#[derive(Clone)]
pub struct Pin(Arc<Buf>);

impl core::fmt::Debug for Pin {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Pin({} bytes)", self.len())
    }
}

impl Deref for Pin {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0.slice()
    }
}

struct File {
    data: Data,
    version: u64,
}

struct Dir {
    /// In the order of their names' bytes.
    children: Vec<Child>,
    version: u64,
}

enum Node {
    File(File),
    Dir(Dir),
}

struct Child {
    name: String,
    node: Node,
}

/// What an entry takes besides its bytes.
const ENTRY: u64 = size_of::<Child>() as u64;

fn entry_cost(name: &str) -> u64 {
    ENTRY + name.len() as u64
}

pub(crate) fn try_string(text: &str) -> Result<String, FileError> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())
        .map_err(|_| FileError::Full)?;
    out.push_str(text);
    Ok(out)
}

pub(crate) fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

impl Dir {
    fn find(&self, name: &str) -> Result<usize, usize> {
        self.children
            .binary_search_by(|c| c.name.as_str().cmp(name))
    }
}

impl Node {
    fn entry(&self, name: &str) -> Entry {
        let (directory, size, version, busy) = match self {
            Self::Dir(dir) => (true, 0, dir.version, false),
            Self::File(file) => (false, file.data.len(), file.version, file.data.pinned()),
        };
        Entry {
            name: name.into(),
            directory,
            size,
            version,
            busy,
        }
    }

    /// Entries, bytes, and whether a file is pinned, for all of a subtree.
    fn totals(&self, name: &str) -> (usize, u64, bool) {
        match self {
            Self::File(file) => (1, entry_cost(name) + file.data.cost(), file.data.pinned()),
            Self::Dir(dir) => dir.children.iter().fold(
                (1, entry_cost(name), false),
                |(entries, bytes, pinned), c| {
                    let (e, b, p) = c.node.totals(&c.name);
                    (entries + e, bytes + b, pinned || p)
                },
            ),
        }
    }

    /// Levels and path bytes below this node, to keep a moved tree in limits.
    fn reach(&self) -> (usize, usize) {
        match self {
            Self::File(_) => (0, 0),
            Self::Dir(dir) => dir.children.iter().fold((0, 0), |(depth, len), c| {
                let (d, l) = c.node.reach();
                (depth.max(d + 1), len.max(l + 1 + c.name.len()))
            }),
        }
    }
}

/// A volume in memory.
pub struct RamVolume {
    limits: Limits,
    root: Dir,
    used: u64,
    /// Committed entries and the new ones that writes will add.
    entries: usize,
    writes: Table<Pending>,
}

/// The bytes of a write so far, and what they are charged.
struct Pending {
    data: Growing,
    new_entry: bool,
}

/// Like [`Data`], but the whole buffer is not shared yet.
enum Growing {
    Whole(Buf),
    Chunks(Vec<Vec<u8>>),
}

impl Pending {
    fn cost(&self) -> u64 {
        match &self.data {
            Growing::Whole(buf) => buf.bytes.capacity() as u64,
            Growing::Chunks(chunks) => {
                let bytes: usize = chunks.iter().map(Vec::capacity).sum();
                (bytes + chunks.capacity() * size_of::<Vec<u8>>()) as u64
            }
        }
    }
}

impl core::fmt::Debug for RamVolume {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "RamVolume({} of {} bytes)",
            self.used, self.limits.budget
        )
    }
}

impl RamVolume {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            root: Dir {
                children: Vec::new(),
                version: version::next(),
            },
            used: 0,
            entries: 0,
            writes: Table::new(),
        }
    }

    /// Bytes charged to the budget now.
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Another budget, as the heap around the files grows or shrinks. What is
    /// there stays, also when it is more than the new one.
    pub fn set_budget(&mut self, budget: u64) {
        self.limits.budget = budget;
    }

    /// Aborts the writes that did not grow for `idle_ms`; returns how many.
    pub fn expire(&mut self, now_ms: u64, idle_ms: u64) -> usize {
        let gone = self.writes.expired(now_ms, idle_ms);
        for write in &gone {
            self.release(write);
        }
        gone.len()
    }

    /// Read access to a file's bytes; it is `Busy` for changes until the last
    /// [`Pin`] is dropped. A file that came in chunks is joined here, which
    /// needs room for a second copy while it is done.
    pub fn pin(&mut self, path: &str) -> Result<Pin, FileError> {
        check_path(path)?;
        let spare = self.limits.budget.saturating_sub(self.used);
        let largest = self.limits.largest_allocation;
        let (parent, name) = split(path);
        if path.is_empty() {
            return Err(FileError::WrongKind);
        }
        let dir = self.dir_mut(parent).map_err(|_| FileError::NotFound)?;
        let at = dir.find(name).map_err(|_| FileError::NotFound)?;
        let Node::File(file) = &mut dir.children[at].node else {
            return Err(FileError::WrongKind);
        };
        let (before, len) = (file.data.cost(), file.data.len());
        if let Data::Chunks(chunks) = &file.data {
            if len != 0 && len.saturating_add(ALIGN as u64 - 1) > spare {
                return Err(FileError::Full);
            }
            let mut buf = Buf::new(len, largest)?;
            chunks.iter().for_each(|c| buf.bytes.extend_from_slice(c));
            file.data = Data::Whole(Arc::new(buf));
        }
        let after = file.data.cost();
        let Data::Whole(buf) = &file.data else {
            return Err(FileError::Io);
        };
        let pin = Pin(buf.clone());
        self.used = self.used - before + after;
        Ok(pin)
    }

    fn release(&mut self, write: &Open<Pending>) {
        let name = split(&write.path).1;
        self.used -= entry_cost(name) + write.data.cost();
        self.entries -= usize::from(write.data.new_entry);
    }

    fn drop_write(&mut self, at: usize) {
        let write = self.writes.list.remove(at);
        self.release(&write);
    }

    fn dir(&self, path: &str) -> Result<&Dir, FileError> {
        let mut dir = &self.root;
        if !path.is_empty() {
            for name in path.split('/') {
                let at = dir.find(name).map_err(|_| FileError::NoParent)?;
                match &dir.children[at].node {
                    Node::Dir(next) => dir = next,
                    Node::File(_) => return Err(FileError::WrongKind),
                }
            }
        }
        Ok(dir)
    }

    fn dir_mut(&mut self, path: &str) -> Result<&mut Dir, FileError> {
        let mut dir = &mut self.root;
        if !path.is_empty() {
            for name in path.split('/') {
                let at = dir.find(name).map_err(|_| FileError::NoParent)?;
                match &mut dir.children[at].node {
                    Node::Dir(next) => dir = next,
                    Node::File(_) => return Err(FileError::WrongKind),
                }
            }
        }
        Ok(dir)
    }

    /// The node at a checked, non-empty path.
    fn node(&self, path: &str) -> Result<&Node, FileError> {
        let (parent, name) = split(path);
        let dir = self.dir(parent).map_err(|_| FileError::NotFound)?;
        let at = dir.find(name).map_err(|_| FileError::NotFound)?;
        Ok(&dir.children[at].node)
    }

    fn writing(&self, path: &str) -> bool {
        self.writes.under(path, |a, b| a == b)
    }

    fn room(&self, more: u64) -> Result<(), FileError> {
        if more > self.limits.budget.saturating_sub(self.used) {
            return Err(FileError::Full);
        }
        Ok(())
    }

    /// Appends to the chunks of a write; all of `data` or nothing.
    fn grow(&mut self, at: usize, data: &[u8]) -> Result<(), FileError> {
        let chunk = CHUNK.min(self.limits.largest_allocation).max(1);
        let spare = self.limits.budget.saturating_sub(self.used);
        let pending = &mut self.writes.list[at].data;
        let before = pending.cost();
        let Growing::Chunks(chunks) = &mut pending.data else {
            return Err(FileError::Io);
        };
        let done = append(chunks, data, chunk, spare);
        // Also after a failure: an allocation may have grown before it.
        let after = pending.cost();
        self.used = self.used - before + after;
        done
    }
}

/// `data` onto `chunks` of at most `chunk` bytes, if `spare` covers it.
fn append(
    chunks: &mut Vec<Vec<u8>>,
    data: &[u8],
    chunk: usize,
    spare: u64,
) -> Result<(), FileError> {
    let free = chunks.last().map_or(0, |c| chunk - c.len());
    let (head, rest) = data.split_at(data.len().min(free));
    let count = rest.len().div_ceil(chunk);
    let slots = (chunks.len() + count).saturating_sub(chunks.capacity());
    let others = rest.len() + slots * size_of::<Vec<u8>>();
    let (len, capacity) = chunks.last().map_or((0, 0), |c| (c.len(), c.capacity()));
    let need = len + head.len();
    // Judge the least that is needed before touching anything.
    if (need.saturating_sub(capacity) + others) as u64 > spare {
        return Err(FileError::Full);
    }
    let mut new = Vec::new();
    new.try_reserve_exact(count).map_err(|_| FileError::Full)?;
    for piece in rest.chunks(chunk) {
        let mut c: Vec<u8> = Vec::new();
        c.try_reserve_exact(piece.len())
            .map_err(|_| FileError::Full)?;
        c.extend_from_slice(piece);
        new.push(c);
    }
    chunks
        .try_reserve_exact(count)
        .map_err(|_| FileError::Full)?;
    if let Some(last) = chunks.last_mut().filter(|_| !head.is_empty()) {
        if need > capacity {
            // Doubling saves copies of small pieces, if it fits.
            let double = (capacity * 2).clamp(need, chunk);
            let fits = (double - capacity + others) as u64 <= spare;
            let target = if fits { double } else { need };
            last.try_reserve_exact(target - len)
                .map_err(|_| FileError::Full)?;
        }
        last.extend_from_slice(head);
    }
    chunks.append(&mut new);
    Ok(())
}

impl Volume for RamVolume {
    fn info(&self) -> VolumeInfo {
        // What any name can still have, with its entry and alignment.
        let overhead = ENTRY + MAX_NAME as u64 + ALIGN as u64;
        let free = if self.entries >= self.limits.max_entries {
            0
        } else {
            self.limits.budget.saturating_sub(self.used + overhead)
        };
        VolumeInfo {
            label: "RAM".into(),
            total: self.limits.budget,
            free,
            ownership: Ownership::LocalReadWrite,
        }
    }

    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Ok(Entry {
                name: String::new(),
                directory: true,
                size: 0,
                version: self.root.version,
                busy: false,
            });
        }
        Ok(self.node(path)?.entry(split(path).1))
    }

    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        check_path(path)?;
        let dir = self.dir(path).map_err(|e| match e {
            FileError::NoParent => FileError::NotFound,
            other => other,
        })?;
        let from = after.map_or(0, |name| match dir.find(name) {
            Ok(at) => at + 1,
            Err(at) => at,
        });
        let rest = &dir.children[from..];
        let count = rest.len().min(max);
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|_| FileError::Full)?;
        out.extend(rest[..count].iter().map(|c| c.node.entry(&c.name)));
        Ok(out)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Err(FileError::WrongKind);
        }
        match self.node(path)? {
            Node::File(file) => Ok(file.data.read(offset, buf)),
            Node::Dir(_) => Err(FileError::WrongKind),
        }
    }

    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Err(FileError::WrongKind);
        }
        let (parent, name) = split(path);
        let dir = self.dir(parent)?;
        let new_entry = match dir.find(name).map(|at| &dir.children[at].node) {
            Ok(Node::Dir(_)) => return Err(FileError::WrongKind),
            Ok(Node::File(_)) if !replace => return Err(FileError::Exists),
            Ok(Node::File(file)) if file.data.pinned() => return Err(FileError::Busy),
            Ok(Node::File(_)) => false,
            Err(_) => true,
        };
        if self.writing(path) || self.writes.list.len() >= self.limits.max_writes {
            return Err(FileError::Busy);
        }
        if new_entry && self.entries >= self.limits.max_entries {
            return Err(FileError::Full);
        }
        let cost = entry_cost(name);
        let data = match size {
            Some(len) => {
                let want = if len == 0 {
                    0
                } else {
                    len.saturating_add(ALIGN as u64 - 1)
                };
                self.room(cost.saturating_add(want))?;
                Growing::Whole(Buf::new(len, self.limits.largest_allocation)?)
            }
            None => {
                self.room(cost)?;
                Growing::Chunks(Vec::new())
            }
        };
        let pending = Pending { data, new_entry };
        let charge = cost + pending.cost();
        let id = self.writes.add(path, size, pending)?;
        self.used += charge;
        self.entries += usize::from(new_entry);
        Ok(id)
    }

    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        let at = self.writes.get(id)?;
        self.writes.check_piece(at, offset, data.len())?;
        if let Growing::Whole(buf) = &mut self.writes.list[at].data.data {
            // Within the reservation: `create` took all of `size`.
            buf.bytes.extend_from_slice(data);
        } else if !data.is_empty() {
            self.grow(at, data)?;
        }
        let write = &mut self.writes.list[at];
        write.written += data.len() as u64;
        write.hash.update(data);
        Ok(())
    }

    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        self.writes.progress(id)
    }

    fn writes(&self) -> Vec<Progress> {
        self.writes.all()
    }

    fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        self.writes.hold(id, holder)
    }

    fn holds(&self, id: WriteId, holder: u64) -> bool {
        self.writes.held(id, holder).is_ok()
    }

    fn read_staged(
        &mut self,
        id: WriteId,
        holder: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        let write = self.writes.held(id, holder)?;
        if offset > write.written {
            return Err(FileError::BadOffset);
        }
        Ok(match &write.data.data {
            Growing::Whole(all) => read_pieces([all.slice()], offset, buf),
            Growing::Chunks(chunks) => read_pieces(chunks.iter().map(Vec::as_slice), offset, buf),
        })
    }

    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let at = self.writes.get(id)?;
        if let Err(error) = self.writes.check_commit(at, sha256) {
            if error == FileError::Digest {
                self.drop_write(at);
            }
            return Err(error);
        }
        let path = try_string(&self.writes.list[at].path)?;
        let (parent, name) = split(&path);
        // Everything that can fail comes before the write is taken apart.
        let owned = try_string(name)?;
        let dir = self.dir_mut(parent)?;
        let found = dir.find(name);
        match found {
            Ok(i) => match &dir.children[i].node {
                Node::File(file) if file.data.pinned() => return Err(FileError::Busy),
                Node::File(_) => {}
                Node::Dir(_) => return Err(FileError::WrongKind),
            },
            Err(_) => dir.children.try_reserve(1).map_err(|_| FileError::Full)?,
        }
        let write = self.writes.list.remove(at);
        let data = match write.data.data {
            Growing::Whole(buf) => Data::Whole(Arc::new(buf)),
            Growing::Chunks(chunks) => Data::Chunks(chunks),
        };
        let node = Node::File(File {
            data,
            version: version::next(),
        });
        let entry = node.entry(name);
        let dir = self.dir_mut(parent)?;
        dir.version = version::next();
        // The write's charge becomes the file's; a replaced file's goes back.
        match found {
            Ok(i) => {
                let old = core::mem::replace(&mut dir.children[i].node, node);
                let freed = old.totals(name).1;
                self.used -= freed;
            }
            Err(i) => dir.children.insert(i, Child { name: owned, node }),
        }
        Ok(entry)
    }

    fn abort(&mut self, id: WriteId) {
        if let Some(at) = self.writes.index(id) {
            self.drop_write(at);
        }
    }

    fn mkdir(&mut self, path: &str) -> Result<(), FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Err(FileError::Exists);
        }
        let (parent, name) = split(path);
        if self.dir(parent)?.find(name).is_ok() {
            return Err(FileError::Exists);
        }
        if self.writing(path) {
            return Err(FileError::Busy);
        }
        if self.entries >= self.limits.max_entries {
            return Err(FileError::Full);
        }
        self.room(entry_cost(name))?;
        let owned = try_string(name)?;
        let dir = self.dir_mut(parent)?;
        dir.children.try_reserve(1).map_err(|_| FileError::Full)?;
        let Err(at) = dir.find(name) else {
            return Err(FileError::Exists);
        };
        dir.version = version::next();
        let node = Node::Dir(Dir {
            children: Vec::new(),
            version: version::next(),
        });
        dir.children.insert(at, Child { name: owned, node });
        self.used += entry_cost(name);
        self.entries += 1;
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError> {
        check_path(from)?;
        check_path(to)?;
        if from.is_empty() || to.is_empty() {
            return Err(FileError::BadPath);
        }
        let source = self.node(from)?;
        if from == to {
            return Ok(());
        }
        if to.strip_prefix(from).is_some_and(|r| r.starts_with('/')) {
            return Err(FileError::BadPath);
        }
        let (depth, len) = source.reach();
        if to.split('/').count() + depth > MAX_DEPTH || to.len() + len > MAX_PATH {
            return Err(FileError::BadPath);
        }
        let source_is_dir = matches!(source, Node::Dir(_));
        let (from_parent, from_name) = split(from);
        let (to_parent, to_name) = split(to);
        let target = self.dir(to_parent)?;
        let replaced = match target.find(to_name) {
            Ok(at) => {
                if !replace {
                    return Err(FileError::Exists);
                }
                match &target.children[at].node {
                    Node::Dir(_) if !source_is_dir => return Err(FileError::WrongKind),
                    Node::File(_) if source_is_dir => return Err(FileError::WrongKind),
                    Node::Dir(dir) if !dir.children.is_empty() => return Err(FileError::NotEmpty),
                    node => Some(node.totals(to_name)),
                }
            }
            Err(_) => None,
        };
        if self.writing(from)
            || self.writing(to)
            || self.node(from)?.totals(from_name).2
            || replaced.is_some_and(|r| r.2)
        {
            return Err(FileError::Busy);
        }
        let freed = replaced.map_or(0, |r| r.1) + from_name.len() as u64;
        self.room((to_name.len() as u64).saturating_sub(freed))?;
        let owned = try_string(to_name)?;
        self.dir_mut(to_parent)?
            .children
            .try_reserve(1)
            .map_err(|_| FileError::Full)?;
        // Nothing below can fail.
        let dir = self.dir_mut(from_parent)?;
        let at = dir.find(from_name).map_err(|_| FileError::NotFound)?;
        let mut child = dir.children.remove(at);
        dir.version = version::next();
        child.name = owned;
        let dir = self.dir_mut(to_parent)?;
        dir.version = version::next();
        match dir.find(to_name) {
            Ok(at) => dir.children[at] = child,
            Err(at) => dir.children.insert(at, child),
        }
        if let Some((entries, bytes, _)) = replaced {
            self.used -= bytes;
            self.entries -= entries;
        }
        self.used = self.used + to_name.len() as u64 - from_name.len() as u64;
        Ok(())
    }

    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError> {
        check_path(path)?;
        if path.is_empty() {
            return Err(FileError::BadPath);
        }
        let (parent, name) = split(path);
        let node = self.node(path)?;
        if let Node::Dir(dir) = node {
            if !recursive && !dir.children.is_empty() {
                return Err(FileError::NotEmpty);
            }
        }
        let (entries, bytes, pinned) = node.totals(name);
        if pinned || self.writing(path) {
            return Err(FileError::Busy);
        }
        let dir = self.dir_mut(parent)?;
        let at = dir.find(name).map_err(|_| FileError::NotFound)?;
        dir.children.remove(at);
        dir.version = version::next();
        self.used -= bytes;
        self.entries -= entries;
        Ok(())
    }

    fn sync(&mut self) -> Result<(), FileError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
