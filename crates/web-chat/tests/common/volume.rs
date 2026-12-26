//! A volume that keeps everything in a map: enough to see what the server asks
//! of one.

use std::collections::BTreeMap;

use file_share::{check_path, Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId};

#[derive(Clone, Default)]
pub struct Node {
    pub directory: bool,
    pub data: Vec<u8>,
    pub version: u64,
    pub busy: bool,
}

struct Write {
    id: u32,
    path: String,
    size: Option<u64>,
    data: Vec<u8>,
}

pub struct Mem {
    pub nodes: BTreeMap<String, Node>,
    writes: Vec<Write>,
    pub total: u64,
    pub ownership: Ownership,
    next: u32,
    version: u64,
    /// The largest piece a write was given.
    pub largest: usize,
    pub aborted: usize,
}

impl Mem {
    pub fn new(total: u64) -> Self {
        Self {
            nodes: BTreeMap::new(),
            writes: Vec::new(),
            total,
            ownership: Ownership::LocalReadWrite,
            next: 0,
            version: 0,
            largest: 0,
            aborted: 0,
        }
    }

    pub fn put(&mut self, path: &str, data: &[u8]) {
        self.version += 1;
        let node = Node {
            data: data.to_vec(),
            version: self.version,
            ..Node::default()
        };
        self.nodes.insert(path.into(), node);
    }

    pub fn data(&self, path: &str) -> &[u8] {
        &self.nodes[path].data
    }

    fn used(&self) -> u64 {
        let files: usize = self.nodes.values().map(|n| n.data.len()).sum();
        let writes: u64 = self
            .writes
            .iter()
            .map(|w| w.size.unwrap_or(w.data.len() as u64))
            .sum();
        files as u64 + writes
    }

    fn writable(&self) -> Result<(), FileError> {
        match self.ownership {
            Ownership::LocalReadWrite => Ok(()),
            _ => Err(FileError::ReadOnly),
        }
    }

    fn parent(&self, path: &str) -> Result<(), FileError> {
        match path.rsplit_once('/') {
            None => Ok(()),
            Some((dir, _)) if self.nodes.get(dir).is_some_and(|n| n.directory) => Ok(()),
            _ => Err(FileError::NoParent),
        }
    }

    fn entry(path: &str, node: &Node) -> Entry {
        Entry {
            name: path.rsplit('/').next().unwrap_or("").into(),
            directory: node.directory,
            size: node.data.len() as u64,
            version: node.version,
            busy: node.busy,
        }
    }

    /// `path` and all under it.
    fn under(&self, path: &str) -> Vec<String> {
        let prefix = format!("{path}/");
        self.nodes
            .keys()
            .filter(|k| *k == path || k.starts_with(&prefix))
            .cloned()
            .collect()
    }
}

impl Volume for Mem {
    fn info(&self) -> VolumeInfo {
        VolumeInfo {
            label: "RAM".into(),
            total: self.total,
            free: self.total.saturating_sub(self.used()),
            ownership: self.ownership,
        }
    }

    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        check_path(path)?;
        if path.is_empty() {
            let root = Node {
                directory: true,
                ..Node::default()
            };
            return Ok(Self::entry("", &root));
        }
        let node = self.nodes.get(path).ok_or(FileError::NotFound)?;
        Ok(Self::entry(path, node))
    }

    fn list(&self, path: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        if !self.stat(path)?.directory {
            return Err(FileError::WrongKind);
        }
        let mut all: Vec<Entry> = self
            .nodes
            .iter()
            .filter(|(k, _)| k.rsplit_once('/').map_or("", |p| p.0) == path)
            .map(|(k, n)| Self::entry(k, n))
            .filter(|e| after.is_none_or(|a| e.name.as_str() > a))
            .collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        all.truncate(max);
        Ok(all)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        let node = self.nodes.get(path).ok_or(FileError::NotFound)?;
        let from = node.data.len().min(offset as usize);
        let n = buf.len().min(node.data.len() - from);
        buf[..n].copy_from_slice(&node.data[from..from + n]);
        Ok(n)
    }

    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        check_path(path)?;
        self.writable()?;
        self.parent(path)?;
        match self.nodes.get(path) {
            Some(n) if n.directory => return Err(FileError::WrongKind),
            Some(n) if n.busy => return Err(FileError::Busy),
            Some(_) if !replace => return Err(FileError::Exists),
            _ => {}
        }
        if size.unwrap_or(0) > self.info().free {
            return Err(FileError::Full);
        }
        self.next += 1;
        self.writes.push(Write {
            id: self.next,
            path: path.into(),
            size,
            data: Vec::new(),
        });
        Ok(WriteId(self.next))
    }

    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        self.writable()?;
        let free = self.info().free;
        self.largest = self.largest.max(data.len());
        let w = self.writes.iter_mut().find(|w| w.id == id.0);
        let w = w.ok_or(FileError::NotFound)?;
        let end = offset + data.len() as u64;
        if offset != w.data.len() as u64 || w.size.is_some_and(|s| end > s) {
            return Err(FileError::BadOffset);
        }
        if w.size.is_none() && data.len() as u64 > free {
            return Err(FileError::Full);
        }
        w.data.extend_from_slice(data);
        Ok(())
    }

    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        self.writes()
            .into_iter()
            .find(|p| p.id == id)
            .ok_or(FileError::NotFound)
    }

    fn writes(&self) -> Vec<Progress> {
        self.writes
            .iter()
            .map(|w| Progress {
                id: WriteId(w.id),
                path: w.path.clone(),
                written: w.data.len() as u64,
                size: w.size,
            })
            .collect()
    }

    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let at = self.writes.iter().position(|w| w.id == id.0);
        let at = at.ok_or(FileError::NotFound)?;
        // A stand-in for SHA-256: the server only carries the bytes.
        if let Some(want) = sha256 {
            if want[0] != self.writes[at].data.len() as u8 {
                return Err(FileError::Digest);
            }
        }
        let w = self.writes.remove(at);
        self.put(&w.path, &w.data);
        self.stat(&w.path)
    }

    fn abort(&mut self, id: WriteId) {
        let before = self.writes.len();
        self.writes.retain(|w| w.id != id.0);
        self.aborted += before - self.writes.len();
    }

    fn mkdir(&mut self, path: &str) -> Result<(), FileError> {
        check_path(path)?;
        self.writable()?;
        self.parent(path)?;
        if self.nodes.contains_key(path) {
            return Err(FileError::Exists);
        }
        self.version += 1;
        let node = Node {
            directory: true,
            version: self.version,
            ..Node::default()
        };
        self.nodes.insert(path.into(), node);
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), FileError> {
        check_path(from)?;
        check_path(to)?;
        self.writable()?;
        self.parent(to)?;
        if self.stat(from)?.busy {
            return Err(FileError::Busy);
        }
        if let Some(old) = self.nodes.get(to).filter(|_| from != to) {
            if !replace {
                return Err(FileError::Exists);
            }
            if old.directory != self.stat(from)?.directory {
                return Err(FileError::WrongKind);
            }
            if old.directory && self.under(to).len() > 1 {
                return Err(FileError::NotEmpty);
            }
        }
        if to.starts_with(&format!("{from}/")) {
            return Err(FileError::BadPath);
        }
        for old in self.under(from) {
            let node = self.nodes.remove(&old).unwrap();
            self.nodes
                .insert(format!("{to}{}", &old[from.len()..]), node);
        }
        Ok(())
    }

    fn remove(&mut self, path: &str, recursive: bool) -> Result<(), FileError> {
        check_path(path)?;
        self.writable()?;
        if self.stat(path)?.busy {
            return Err(FileError::Busy);
        }
        let all = self.under(path);
        if all.len() > 1 && !recursive {
            return Err(FileError::NotEmpty);
        }
        for k in all {
            self.nodes.remove(&k);
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), FileError> {
        Ok(())
    }
}
