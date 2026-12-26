//! Random operations on `RamVolume` and on `Both` against a model of a tree of
//! files. The disk's moves, letter case and quota figures are not tried here.

use file_share::both::Both;
use file_share::disk::{format, RamDisk, MIN_DISK};
use file_share::ram::{Limits, Pin, RamVolume, CHUNK};
use file_share::sha256::Sha256;
use file_share::{Entry, FileError, Owner, Volume, WriteId};
use std::collections::BTreeMap;

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// No two are one name by any folding.
const NAMES: [&str; 8] = [
    "a",
    "b c.gguf",
    "Ünïcode",
    "файл",
    "模型.bin",
    "😀 smile",
    "ελληνικά",
    "שלום",
];

#[derive(Clone, PartialEq, Eq, Debug)]
enum Node {
    Dir,
    File(Vec<u8>),
}

struct Upload {
    id: WriteId,
    path: String,
    size: Option<u64>,
    data: Vec<u8>,
}

#[derive(Default)]
struct Model {
    nodes: BTreeMap<String, Node>,
    uploads: Vec<Upload>,
    pins: Vec<(String, Pin, Vec<u8>)>,
}

fn under(path: &str, root: &str) -> bool {
    path == root || path.strip_prefix(root).is_some_and(|r| r.starts_with('/'))
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |p| p.0)
}

impl Model {
    fn is_dir(&self, path: &str) -> bool {
        path.is_empty() || path == "USB disk" || self.nodes.get(path) == Some(&Node::Dir)
    }
    fn uploading(&self, root: &str) -> bool {
        self.uploads.iter().any(|u| under(&u.path, root))
    }
    fn pinned(&self, root: &str) -> bool {
        self.pins.iter().any(|p| under(&p.0, root))
    }
    fn children(&self, dir: &str) -> bool {
        self.nodes.keys().any(|k| parent(k) == dir)
    }
}

fn pick(r: &mut Random, model: &Model, disk: bool) -> String {
    // Mostly what is there.
    if r.below(2) == 0 && !model.nodes.is_empty() {
        let n = r.below(model.nodes.len());
        let found = model.nodes.keys().nth(n).unwrap().clone();
        return match r.below(3) {
            0 if found.matches('/').count() < 4 => format!("{found}/{}", NAMES[r.below(8)]),
            _ => found,
        };
    }
    let name = NAMES[r.below(8)];
    match disk && r.below(2) == 0 {
        true => format!("USB disk/{name}"),
        false => name.into(),
    }
}

fn bytes(r: &mut Random) -> Vec<u8> {
    let len = match r.below(12) {
        0 => 0,
        1 => 511 + r.below(3),
        2 => 1 + r.below(20_000),
        _ => 1 + r.below(200),
    };
    let salt = r.below(256);
    (0..len).map(|i| (i * 7 + salt) as u8).collect()
}

fn read_all(v: &mut dyn Volume, path: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut piece = [0; 777];
    loop {
        let n = v.read_at(path, out.len() as u64, &mut piece).unwrap();
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&piece[..n]);
    }
}

fn tree(v: &mut dyn Volume, dir: &str, max: usize, out: &mut BTreeMap<String, Node>) {
    let mut after: Option<String> = None;
    let mut last: Option<String> = None;
    loop {
        let page: Vec<Entry> = v.list(dir, after.as_deref(), max).unwrap();
        assert!(page.len() <= max);
        for e in &page {
            assert!(
                last.as_deref() < Some(e.name.as_str()),
                "order in {dir:?}: {last:?} then {:?}",
                e.name
            );
            last = Some(e.name.clone());
            let path = match dir {
                "" => e.name.clone(),
                _ => format!("{dir}/{}", e.name),
            };
            let stat = v.stat(&path).unwrap();
            assert_eq!((stat.directory, stat.size), (e.directory, e.size), "{path}");
            if e.directory {
                if path != "USB disk" {
                    out.insert(path.clone(), Node::Dir);
                }
                tree(v, &path, max, out);
            } else {
                let data = read_all(v, &path);
                assert_eq!(data.len() as u64, e.size, "{path}");
                out.insert(path, Node::File(data));
            }
        }
        if page.len() < max {
            return;
        }
        after = last.clone();
    }
}

fn same(v: &mut dyn Volume, model: &Model, max: usize, what: &str) {
    let mut got = BTreeMap::new();
    tree(v, "", max, &mut got);
    assert!(got == model.nodes, "{what}: the tree differs");
    let mut open: Vec<_> = v
        .writes()
        .into_iter()
        .map(|p| (p.path, p.written, p.size))
        .collect();
    open.sort();
    let mut want: Vec<_> = model
        .uploads
        .iter()
        .map(|u| (u.path.clone(), u.data.len() as u64, u.size))
        .collect();
    want.sort();
    assert_eq!(open, want, "{what}: the uploads");
}

/// `pin` is not a `Volume` call: it needs the memory itself.
trait Store: Volume {
    fn memory(&mut self) -> &mut RamVolume;
}

impl Store for RamVolume {
    fn memory(&mut self) -> &mut RamVolume {
        self
    }
}

impl Store for Both {
    fn memory(&mut self) -> &mut RamVolume {
        &mut self.memory
    }
}

/// One random operation. `Full` is taken only where `tight` says room is short.
/// Everything that succeeds must be allowed, and everything allowed that does
/// not succeed must say `Full` or be at a limit.
fn step(r: &mut Random, v: &mut dyn Store, model: &mut Model, disk: bool, tight: bool, what: &str) {
    let path = pick(r, model, disk);
    let on_disk = |p: &str| disk && under(p, "USB disk");
    let judge = |result: Result<(), FileError>, allowed: bool, op: &str| -> bool {
        match result {
            Ok(()) => {
                assert!(allowed, "{what}: {op} {path:?} was not to succeed");
                true
            }
            Err(FileError::Full) if tight => false,
            Err(FileError::Busy) if !allowed => false,
            Err(e) => {
                assert!(!allowed, "{what}: {op} {path:?}: {e:?}");
                false
            }
        }
    };
    // Making things more often than undoing them, so that trees grow.
    const OPS: [u8; 24] = [
        0, 0, 0, 1, 1, 1, 1, 3, 3, 3, 3, 3, 5, 5, 5, 5, 6, 7, 8, 8, 8, 9, 9, 12,
    ];
    match OPS[r.below(OPS.len())] {
        0 => {
            let allowed = !model.nodes.contains_key(&path)
                && path != "USB disk"
                && model.is_dir(parent(&path))
                && !model.uploading(&path);
            if judge(v.mkdir(&path), allowed, "mkdir") {
                model.nodes.insert(path, Node::Dir);
            }
        }
        1 | 2 => {
            let replace = r.below(2) == 0;
            let data_len = bytes(r).len() as u64;
            let size = (r.below(3) != 0).then_some(data_len);
            let open = model
                .uploads
                .iter()
                .filter(|u| on_disk(&u.path) == on_disk(&path));
            let most = if on_disk(&path) { 4 } else { 8 };
            let allowed = path != "USB disk"
                && model.is_dir(parent(&path))
                && match model.nodes.get(&path) {
                    Some(Node::Dir) => false,
                    Some(Node::File(_)) => replace && (on_disk(&path) || !model.pinned(&path)),
                    None => true,
                }
                && !model.uploading(&path)
                && open.count() < most;
            match v.create(&path, size, replace) {
                Ok(id) => {
                    assert!(allowed, "{what}: create {path:?}");
                    assert!(model.uploads.iter().all(|u| u.id != id), "{what}: id twice");
                    model.uploads.push(Upload {
                        id,
                        path,
                        size,
                        data: Vec::new(),
                    });
                }
                Err(e) => assert!(!allowed || tight && e == FileError::Full, "{what}: {e:?}"),
            }
        }
        3 | 4 if !model.uploads.is_empty() => {
            let n = r.below(model.uploads.len());
            let u = &mut model.uploads[n];
            let piece = bytes(r);
            let right = u.data.len() as u64;
            let offset = match r.below(10) {
                0 => right + 1,
                1 => right.wrapping_sub(1),
                2 => u64::MAX,
                _ => right,
            };
            let fits = u
                .size
                .is_none_or(|s| offset.saturating_add(piece.len() as u64) <= s);
            match v.write_at(u.id, offset, &piece) {
                Ok(()) => {
                    assert!(offset == right && fits, "{what}: took {offset} of {right}");
                    u.data.extend(piece);
                }
                Err(FileError::BadOffset) => assert!(offset != right || !fits, "{what}"),
                Err(e) => assert!(tight && e == FileError::Full, "{what}: {e:?}"),
            }
        }
        5 if !model.uploads.is_empty() => {
            let n = r.below(model.uploads.len());
            let u = &model.uploads[n];
            let mut hash = Sha256::new();
            hash.update(&u.data);
            let mut digest = hash.finish();
            let wrong = r.below(6) == 0;
            digest[31] ^= u8::from(wrong);
            let digest = (wrong || r.below(2) == 0).then_some(&digest);
            let whole = u.size.is_none_or(|s| s == u.data.len() as u64);
            let pinned = !on_disk(&u.path) && model.pinned(&u.path);
            match v.commit(u.id, digest) {
                Ok(entry) => {
                    assert!(whole && !wrong && !pinned, "{what}: commit {}", u.path);
                    assert_eq!(entry.size, u.data.len() as u64);
                    let u = model.uploads.remove(n);
                    model.nodes.insert(u.path, Node::File(u.data));
                }
                Err(FileError::BadOffset) => assert!(!whole, "{what}"),
                Err(FileError::Digest) => {
                    assert!(wrong && whole, "{what}");
                    model.uploads.remove(n);
                }
                Err(FileError::Busy) => assert!(pinned, "{what}: commit busy"),
                Err(e) => assert!(tight && e == FileError::Full, "{what}: {e:?}"),
            }
        }
        6 if !model.uploads.is_empty() => {
            let n = r.below(model.uploads.len());
            let id = model.uploads.remove(n).id;
            v.abort(id);
            v.abort(id);
            assert_eq!(v.progress(id).err(), Some(FileError::NotFound), "{what}");
            assert!(v.commit(id, None).is_err());
        }
        7 => {
            let recursive = r.below(2) == 0;
            let allowed = model.nodes.contains_key(&path)
                && (recursive || !model.children(&path))
                && !model.uploading(&path)
                && !model.pinned(&path);
            if judge(v.remove(&path, recursive), allowed, "remove") {
                model.nodes.retain(|k, _| !under(k, &path));
            }
        }
        8 => {
            let to = pick(r, model, disk);
            // Moves on the USB disk are another worker's now.
            if on_disk(&path) || on_disk(&to) {
                return;
            }
            let replace = r.below(2) == 0;
            let from_dir = model.nodes.get(&path) == Some(&Node::Dir);
            let allowed = model.nodes.contains_key(&path)
                && (path == to
                    || (!under(&to, &path)
                        && model.is_dir(parent(&to))
                        && match model.nodes.get(&to) {
                            None => true,
                            Some(Node::File(_)) => replace && !from_dir,
                            Some(Node::Dir) => replace && from_dir && !model.children(&to),
                        }
                        && !model.uploading(&path)
                        && !model.uploading(&to)
                        && !model.pinned(&path)
                        && !model.pinned(&to)));
            if judge(v.rename(&path, &to, replace), allowed, "rename") && path != to {
                let moved: Vec<_> = model
                    .nodes
                    .keys()
                    .filter(|k| under(k, &path))
                    .cloned()
                    .collect();
                model.nodes.remove(&to);
                for old in moved {
                    let node = model.nodes.remove(&old).unwrap();
                    model
                        .nodes
                        .insert(format!("{to}{}", &old[path.len()..]), node);
                }
            }
        }
        9..=11 if !on_disk(&path) => match (v.memory().pin(&path), model.nodes.get(&path)) {
            (Ok(p), Some(Node::File(data))) => {
                assert!(p[..] == data[..], "{what}: pinned {path}");
                if !p.is_empty() {
                    assert_eq!(p.as_ptr() as usize % 64, 0, "{what}");
                    assert!(v.stat(&path).unwrap().busy, "{what}");
                    model.pins.push((path.clone(), p, data.clone()));
                }
            }
            (Ok(_), node) => panic!("{what}: pinned {path:?}: {node:?}"),
            (Err(FileError::Full), _) => assert!(tight, "{what}"),
            (Err(_), node) => assert!(!matches!(node, Some(Node::File(_))), "{what}"),
        },
        _ if !model.pins.is_empty() => {
            let n = r.below(model.pins.len());
            let (_, p, data) = model.pins.remove(n);
            assert!(p[..] == data[..], "{what}: a pinned file changed");
        }
        _ => {}
    }
}

fn drain(r: &mut Random, v: &mut dyn Volume, model: &mut Model) {
    for (_, p, data) in model.pins.drain(..) {
        assert!(p[..] == data[..], "a pinned file changed");
    }
    for u in model.uploads.drain(..) {
        v.abort(u.id);
    }
    while let Some(top) = model.nodes.keys().find(|k| parent(k).is_empty()) {
        let top = top.clone();
        v.remove(&top, true).unwrap();
        model.nodes.retain(|k, _| !under(k, &top));
    }
    let _ = r;
}

fn ram_run(seed: u64, limits: Limits, tight: bool, steps: usize) {
    let mut r = Random::new(seed);
    let mut volume = RamVolume::new(limits);
    let mut model = Model::default();
    let empty_free = volume.info().free;
    for n in 0..steps {
        let what = format!("seed {seed} step {n}");
        step(&mut r, &mut volume, &mut model, false, tight, &what);
        assert!(volume.used() <= limits.budget, "{what}: over the budget");
        if n % 7 == 0 {
            let max = 1 + r.below(5);
            same(&mut volume, &model, max, &what);
        }
    }
    same(&mut volume, &model, 3, "at the end");
    drain(&mut r, &mut volume, &mut model);
    assert_eq!(volume.used(), 0, "seed {seed}: memory not given back");
    assert_eq!(volume.info().free, empty_free);
}

#[test]
fn ram_volume_against_a_model() {
    for seed in 0..300 {
        ram_run(seed, Limits::new(1 << 30), false, 600);
    }
}

#[test]
fn ram_volume_with_little_room_and_allocations_that_fail() {
    for seed in 0..300 {
        let mut limits = Limits::new([200, 1000, 5000, 30_000, 100_000][seed % 5]);
        limits.max_entries = [3, 6, 4096][seed % 3];
        limits.largest_allocation = [64, 100, 600, 4096, usize::MAX][seed / 5 % 5];
        ram_run(seed as u64, limits, true, 600);
    }
}

#[test]
fn both_against_a_model() {
    for seed in 0..12 {
        let mut r = Random::new(seed);
        let mut disk = RamDisk::new(MIN_DISK).unwrap();
        format(&mut disk, "VERIFY").unwrap();
        let mut owner = Owner::new();
        owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
        let mut both = Both {
            memory: RamVolume::new(Limits::new(1 << 30)),
            disk: Some(owner),
        };
        let mut model = Model::default();
        for n in 0..500 {
            let what = format!("seed {seed} step {n}");
            step(&mut r, &mut both, &mut model, true, false, &what);
            if n % 25 == 0 {
                let max = 2 + r.below(6);
                same(&mut both, &model, max, &what);
            }
        }
        same(&mut both, &model, 4, "at the end");
        // What the disk holds is there after it was away.
        for u in model.uploads.drain(..) {
            both.abort(u.id);
        }
        let owner = both.disk.as_mut().unwrap();
        let medium = owner.export(false).unwrap();
        owner.import(medium, true).map_err(|e| e.0).unwrap();
        assert_eq!(
            owner.state(),
            file_share::Ownership::LocalReadWrite,
            "seed {seed}: {:?}",
            owner.reason()
        );
        same(&mut both, &model, 4, "after the computer");
        drain(&mut r, &mut both, &mut model);
        assert_eq!(both.memory.used(), 0);
    }
}

#[test]
fn a_file_of_unknown_size_grows_past_a_chunk_and_pins_in_one_piece() {
    let mut volume = RamVolume::new(Limits::new(16 << 20));
    let data: Vec<u8> = (0..3 * CHUNK + 12_345).map(|i| (i / 3) as u8).collect();
    let id = volume.create("big", None, false).unwrap();
    let mut at = 0;
    for piece in data.chunks(700_001) {
        volume.write_at(id, at, piece).unwrap();
        at += piece.len() as u64;
    }
    volume.commit(id, None).unwrap();
    assert!(read_all(&mut volume, "big") == data);
    assert!(volume.pin("big").unwrap()[..] == data[..]);
    assert!(read_all(&mut volume, "big") == data);
    volume.remove("big", false).unwrap();
    assert_eq!(volume.used(), 0);
}

#[test]
fn sizes_that_cannot_be_are_refused() {
    let mut volume = RamVolume::new(Limits::new(1 << 20));
    for size in [1u64 << 20, 5 << 30, u64::MAX - 63, u64::MAX] {
        assert_eq!(volume.create("x", Some(size), false), Err(FileError::Full));
    }
    let mut limits = Limits::new(u64::MAX);
    limits.largest_allocation = 1 << 20;
    let mut volume = RamVolume::new(limits);
    for size in [5u64 << 30, u64::MAX] {
        assert_eq!(volume.create("x", Some(size), false), Err(FileError::Full));
    }
    assert_eq!(volume.used(), 0);
}
