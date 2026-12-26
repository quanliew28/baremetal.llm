extern crate std;

use super::*;
use crate::sha256::Sha256;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::ToString;
use alloc::vec;

fn put(v: &mut dyn Volume, path: &str, data: &[u8]) -> Result<Entry, FileError> {
    let id = v.create(path, Some(data.len() as u64), true)?;
    v.write_at(id, 0, data)?;
    v.commit(id, None)
}

fn read(v: &mut dyn Volume, path: &str) -> Vec<u8> {
    let mut out = vec![0; v.stat(path).unwrap().size as usize + 1];
    let n = v.read_at(path, 0, &mut out).unwrap();
    out.truncate(n);
    out
}

fn digest(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

/// What the volume charged must be what it holds, and no more than allowed.
fn check_accounting(v: &RamVolume) {
    let (mut entries, mut bytes) = (0, 0);
    for child in &v.root.children {
        let (e, b, _) = child.node.totals(&child.name);
        entries += e;
        bytes += b;
    }
    for w in &v.writes.list {
        entries += usize::from(w.data.new_entry);
        bytes += entry_cost(split(&w.path).1) + w.data.cost();
    }
    assert_eq!((v.entries, v.used), (entries, bytes));
    assert!(v.used <= v.limits.budget, "{v:?}");
    assert!(v.entries <= v.limits.max_entries);
}

#[test]
fn a_file_appears_whole_and_a_replaced_one_stays_until_then() {
    let mut v = RamVolume::new(Limits::new(1 << 20));
    v.mkdir("模型").unwrap();
    let path = "模型/a b.gguf";
    put(&mut v, path, b"old").unwrap();
    let first = v.stat(path).unwrap().version;
    assert_eq!(v.create(path, Some(3), false), Err(FileError::Exists));
    let id = v.create(path, Some(6), true).unwrap();
    assert_eq!(v.create(path, None, true), Err(FileError::Busy));
    v.write_at(id, 0, b"new").unwrap();
    assert_eq!(v.write_at(id, 0, b"new"), Err(FileError::BadOffset));
    assert_eq!(v.write_at(id, 4, b"ne"), Err(FileError::BadOffset));
    assert_eq!(v.write_at(id, 3, b"four"), Err(FileError::BadOffset));
    assert_eq!(v.commit(id, None), Err(FileError::BadOffset));
    assert_eq!(v.progress(id).unwrap().written, 3);
    assert_eq!(v.writes().len(), 1);
    assert_eq!(read(&mut v, path), b"old");
    v.write_at(id, 3, b"er").unwrap();
    v.write_at(id, 5, b"!").unwrap();
    let entry = v.commit(id, Some(&digest(b"newer!"))).unwrap();
    assert!(entry.version > first);
    assert_eq!(read(&mut v, path), b"newer!");
    assert_eq!(v.progress(id), Err(FileError::NotFound));
    v.abort(id); // gone already: not an error

    let id = v.create("x", None, false).unwrap();
    v.write_at(id, 0, b"abc").unwrap();
    assert_eq!(v.commit(id, Some(&[0; 32])), Err(FileError::Digest));
    assert_eq!(v.stat("x"), Err(FileError::NotFound));
    assert_eq!(v.writes(), []);
    check_accounting(&v);
}

#[test]
fn versions_never_repeat_even_across_volumes() {
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..2 {
        let mut v = RamVolume::new(Limits::new(1 << 16));
        for data in [b"a", b"a", b"b"] {
            assert!(seen.insert(put(&mut v, "f", data).unwrap().version));
        }
        v.remove("f", false).unwrap();
        assert!(seen.insert(put(&mut v, "f", b"a").unwrap().version));
    }
}

#[test]
fn budget_entry_and_write_limits() {
    let mut v = RamVolume::new(Limits {
        max_entries: 3,
        max_writes: 2,
        ..Limits::new(10_000)
    });
    assert_eq!(v.create("big", Some(10_000), false), Err(FileError::Full));
    assert_eq!(v.create("big", Some(u64::MAX), false), Err(FileError::Full));
    assert_eq!(v.used(), 0);
    let free = v.info().free;
    let longest = "n".repeat(MAX_NAME);
    let id = v.create(&longest, Some(free), false).unwrap();
    assert!(v.info().free < 2 * ENTRY);
    v.abort(id);
    assert_eq!(v.used(), 0);

    let a = v.create("a", None, false).unwrap();
    v.create("b", None, false).unwrap();
    assert_eq!(v.create("c", None, false), Err(FileError::Busy));
    v.write_at(a, 0, &[1; 5000]).unwrap();
    assert_eq!(v.write_at(a, 5000, &[1; 6000]), Err(FileError::Full));
    assert_eq!(v.progress(a).unwrap().written, 5000);
    v.commit(a, None).unwrap();
    v.mkdir("d").unwrap();
    assert_eq!(v.mkdir("e"), Err(FileError::Full));
    assert_eq!(v.create("e", None, false), Err(FileError::Full));
    assert_eq!(v.info().free, 0);
    check_accounting(&v);
}

#[test]
fn an_allocation_that_fails_changes_nothing() {
    let mut v = RamVolume::new(Limits {
        largest_allocation: 1000,
        ..Limits::new(1 << 20)
    });
    assert_eq!(v.create("a", Some(2000), false), Err(FileError::Full));
    assert_eq!(v.used(), 0);
    // Unknown size grows in pieces that the heap can still give.
    let id = v.create("a", None, false).unwrap();
    let data: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
    for (n, piece) in data.chunks(333).enumerate() {
        v.write_at(id, n as u64 * 333, piece).unwrap();
        check_accounting(&v);
    }
    v.commit(id, Some(&digest(&data))).unwrap();
    assert_eq!(read(&mut v, "a"), data);
    let mut part = [0; 10];
    assert_eq!(v.read_at("a", 4995, &mut part), Ok(5));
    assert_eq!(v.read_at("a", 5000, &mut part), Ok(0));
    assert_eq!(v.read_at("a", u64::MAX, &mut part), Ok(0));
    // It cannot be joined into one allocation here.
    assert_eq!(v.pin("a").map(drop), Err(FileError::Full));
    assert_eq!(read(&mut v, "a"), data);
    check_accounting(&v);
}

#[test]
fn a_pinned_file_is_busy_until_the_last_pin_is_dropped() {
    let mut v = RamVolume::new(Limits::new(1 << 22));
    v.mkdir("m").unwrap();
    let data: Vec<u8> = (0..CHUNK + 100).map(|i| (i % 251) as u8).collect();
    // One of each kind: known size, and joined from chunks.
    put(&mut v, "m/known", &data).unwrap();
    let id = v.create("m/unknown", None, false).unwrap();
    v.write_at(id, 0, &data).unwrap();
    v.commit(id, None).unwrap();
    for path in ["m/known", "m/unknown"] {
        let replacing = v.create(path, Some(1), true).unwrap();
        v.write_at(replacing, 0, b"z").unwrap();
        let pin = v.pin(path).unwrap();
        let second = pin.clone();
        assert_eq!(&*pin, &data[..]);
        assert_eq!(pin.as_ptr() as usize % ALIGN, 0);
        assert!(v.stat(path).unwrap().busy);
        assert_eq!(v.commit(replacing, None), Err(FileError::Busy));
        v.abort(replacing);
        assert_eq!(v.create(path, None, true), Err(FileError::Busy));
        assert_eq!(v.remove(path, false), Err(FileError::Busy));
        assert_eq!(v.remove("m", true), Err(FileError::Busy));
        assert_eq!(v.rename(path, "other", false), Err(FileError::Busy));
        assert_eq!(v.rename("m", "n", false), Err(FileError::Busy));
        drop(pin);
        assert_eq!(v.remove(path, false), Err(FileError::Busy));
        drop(second);
        assert!(!v.stat(path).unwrap().busy);
        check_accounting(&v);
    }
    let pin = v.pin("m/known").unwrap();
    // The bytes outlive the volume.
    drop(v);
    assert_eq!(&*pin, &data[..]);
}

#[test]
fn writes_that_stop_are_expired() {
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let a = v.create("a", Some(10), false).unwrap();
    let b = v.create("b", Some(10), false).unwrap();
    assert_eq!(v.expire(1000, 50), 0);
    v.write_at(b, 0, b"x").unwrap();
    assert_eq!(v.expire(1049, 50), 0);
    assert_eq!(v.expire(1050, 50), 1);
    assert_eq!(v.write_at(a, 0, b"x"), Err(FileError::NotFound));
    assert_eq!(v.expire(1098, 50), 0);
    assert_eq!(v.expire(1099, 50), 1);
    assert_eq!(v.used(), 0);
    check_accounting(&v);
}

#[test]
fn directories_renames_and_listing() {
    let mut v = RamVolume::new(Limits::new(1 << 20));
    for d in ["a", "a/b", "c"] {
        v.mkdir(d).unwrap();
    }
    assert_eq!(v.mkdir("a"), Err(FileError::Exists));
    assert_eq!(v.mkdir("z/y"), Err(FileError::NoParent));
    put(&mut v, "a/b/f", b"f").unwrap();
    assert_eq!(v.mkdir("a/b/f/g"), Err(FileError::WrongKind));
    assert_eq!(v.create("a/b", None, true), Err(FileError::WrongKind));
    assert_eq!(v.remove("a", false), Err(FileError::NotEmpty));
    assert_eq!(v.rename("a", "a/b/c", false), Err(FileError::BadPath));
    assert_eq!(v.rename("a/b/f", "c", false), Err(FileError::Exists));
    assert_eq!(v.rename("a/b/f", "c", true), Err(FileError::WrongKind));
    assert_eq!(v.rename("c", "a", true), Err(FileError::NotEmpty));
    v.rename("a", "c", true).unwrap();
    assert_eq!(read(&mut v, "c/b/f"), b"f");
    assert_eq!(v.stat("a"), Err(FileError::NotFound));
    check_accounting(&v);

    // A move may not push anything below it past the limits.
    let deep = ["d"; MAX_DEPTH - 2].join("/");
    for n in 1..=MAX_DEPTH - 2 {
        v.mkdir(&["d"; MAX_DEPTH][..n].join("/")).unwrap();
    }
    assert_eq!(
        v.rename("c", &format!("{deep}/c"), false),
        Err(FileError::BadPath)
    );

    let mut w = RamVolume::new(Limits::new(1 << 20));
    for name in ["é", "b", "a", "C"] {
        w.mkdir(name).unwrap();
    }
    let names = |after, max| -> Vec<String> {
        w.list("", after, max)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect()
    };
    assert_eq!(names(None, 10), ["C", "a", "b", "é"]);
    assert_eq!(names(Some("a"), 1), ["b"]);
    assert_eq!(names(Some("az"), 1), ["b"]);
    assert_eq!(names(Some("é"), 9), Vec::<String>::new());
    assert_eq!(w.list("none", None, 1), Err(FileError::NotFound));
    w.remove("a", true).unwrap();
    check_accounting(&w);
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn path(&mut self) -> String {
        const NAMES: [&str; 6] = ["a", "B", "模型", "é x", "a.gguf", ".."];
        let depth = 1 + self.below(3);
        let parts: Vec<&str> = (0..depth)
            .map(|_| {
                let choices = if self.below(20) == 0 { 6 } else { 5 };
                NAMES[self.below(choices)]
            })
            .collect();
        parts.join("/")
    }
}

/// Path to contents; `None` is a directory.
type Model = BTreeMap<String, Option<Vec<u8>>>;

fn within(path: &str, of: &str) -> bool {
    path == of || path.strip_prefix(of).is_some_and(|r| r.starts_with('/'))
}

fn parent_ok(model: &Model, path: &str) -> bool {
    let parent = split(path).0;
    parent.is_empty() || matches!(model.get(parent), Some(None))
}

fn compare(v: &mut RamVolume, model: &Model) {
    let mut seen = Model::new();
    let mut todo = vec![String::new()];
    while let Some(dir) = todo.pop() {
        for entry in v.list(&dir, None, usize::MAX).unwrap() {
            let path = if dir.is_empty() {
                entry.name.clone()
            } else {
                format!("{dir}/{}", entry.name)
            };
            if entry.directory {
                todo.push(path.clone());
                seen.insert(path, None);
            } else {
                let data = read(v, &path);
                seen.insert(path, Some(data));
            }
        }
    }
    assert_eq!(&seen, model);
}

#[test]
fn random_operations_agree_with_a_model() {
    // Seed, budget, largest allocation: roomy, tight, and a poor heap.
    for (seed, budget, largest) in [
        (1, 1 << 20, usize::MAX),
        (2, 2500, usize::MAX),
        (3, 1 << 20, 200),
        (4, 2000, 100),
    ] {
        let mut r = Random(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(seed));
        let mut v = RamVolume::new(Limits {
            max_entries: 24,
            max_writes: 4,
            largest_allocation: largest,
            ..Limits::new(budget)
        });
        let mut model = Model::new();
        // id → path, declared size, bytes so far.
        let mut open: BTreeMap<u32, (String, Option<u64>, Vec<u8>)> = BTreeMap::new();
        let mut pins: Vec<(String, Pin, Vec<u8>)> = Vec::new();
        let (mut commits, mut fulls, mut now) = (0, 0, 0);
        for step in 0..20_000 {
            let path = r.path();
            let bad = check_path(&path).is_err();
            let busy_below = |open: &BTreeMap<u32, (String, Option<u64>, Vec<u8>)>,
                              pins: &[(String, Pin, Vec<u8>)],
                              p: &str| {
                open.values().any(|w| within(&w.0, p)) || pins.iter().any(|x| within(&x.0, p))
            };
            let pick = open.keys().copied().nth(r.below(open.len().max(1)));
            match r.below(12) {
                0 => {
                    let size = (r.below(3) > 0).then(|| r.below(700) as u64);
                    let replace = r.below(2) == 0;
                    match v.create(&path, size, replace) {
                        Ok(id) => {
                            assert!(!bad && parent_ok(&model, &path));
                            match model.get(&path) {
                                Some(Some(_)) => assert!(replace),
                                other => assert!(other.is_none()),
                            }
                            assert!(!open.values().any(|w| w.0 == path));
                            open.insert(id.0, (path, size, Vec::new()));
                        }
                        Err(e) => fulls += u32::from(e == FileError::Full),
                    }
                }
                1 | 2 => {
                    let Some(id) = pick else { continue };
                    let w = open.get_mut(&id).unwrap();
                    // Often just what is missing, so that files get finished.
                    let len = match w.1 {
                        Some(size) if r.below(2) == 0 => size as usize - w.2.len(),
                        _ => r.below(300),
                    };
                    let data: Vec<u8> = (0..len).map(|i| (i + step) as u8).collect();
                    let offset = w.2.len() as u64 + u64::from(r.below(10) == 0);
                    let fits = w.1.is_none_or(|s| offset + data.len() as u64 <= s);
                    match v.write_at(WriteId(id), offset, &data) {
                        Ok(()) => {
                            assert!(offset == w.2.len() as u64 && fits);
                            w.2.extend(data);
                        }
                        Err(FileError::Full) => {
                            assert!(w.1.is_none());
                            fulls += 1;
                        }
                        Err(e) => assert_eq!(e, FileError::BadOffset),
                    }
                }
                3 => {
                    let Some(id) = pick else { continue };
                    let (path, size, data) = open[&id].clone();
                    let wrong = r.below(8) == 0;
                    let want = if wrong { [7; 32] } else { digest(&data) };
                    let whole = size.is_none_or(|s| s == data.len() as u64);
                    match v.commit(WriteId(id), Some(&want)) {
                        Ok(entry) => {
                            assert!(whole && !wrong && entry.size == data.len() as u64);
                            open.remove(&id);
                            model.insert(path, Some(data));
                            commits += 1;
                        }
                        Err(FileError::Digest) => {
                            assert!(wrong);
                            open.remove(&id);
                        }
                        Err(FileError::BadOffset) => assert!(!whole),
                        Err(FileError::Busy) => assert!(pins.iter().any(|p| p.0 == path)),
                        Err(e) => assert_eq!(e, FileError::Full),
                    }
                }
                4 => {
                    if let Some(id) = pick {
                        if r.below(3) == 0 {
                            v.abort(WriteId(id));
                            open.remove(&id);
                        }
                    }
                }
                5 => match v.mkdir(&path) {
                    Ok(()) => {
                        assert!(!model.contains_key(&path) && parent_ok(&model, &path));
                        model.insert(path, None);
                    }
                    Err(e) => fulls += u32::from(e == FileError::Full),
                },
                6 => {
                    let recursive = r.below(2) == 0;
                    let below = model.keys().any(|k| k != &path && within(k, &path));
                    match v.remove(&path, recursive) {
                        Ok(()) => {
                            assert!(recursive || !below);
                            assert!(!busy_below(&open, &pins, &path));
                            assert!(model.contains_key(&path));
                            model.retain(|k, _| !within(k, &path));
                        }
                        Err(FileError::Busy) => assert!(busy_below(&open, &pins, &path)),
                        Err(FileError::NotEmpty) => assert!(below && !recursive),
                        Err(e) => {
                            assert!(bad && e == FileError::BadPath || !model.contains_key(&path))
                        }
                    }
                }
                7 => {
                    let to = r.path();
                    let replace = r.below(2) == 0;
                    if v.rename(&path, &to, replace).is_ok() && path != to {
                        assert!(model.contains_key(&path) && parent_ok(&model, &to));
                        assert!(!busy_below(&open, &pins, &path));
                        assert!(replace || !model.contains_key(&to));
                        assert!(!within(&to, &path));
                        model.remove(&to);
                        let moved: Vec<String> =
                            model.keys().filter(|k| within(k, &path)).cloned().collect();
                        for old in moved {
                            let value = model.remove(&old).unwrap();
                            model.insert(format!("{to}{}", &old[path.len()..]), value);
                        }
                    }
                }
                8 => {
                    if let Ok(pin) = v.pin(&path) {
                        let data = model[&path].clone().unwrap();
                        assert_eq!(&*pin, &data[..]);
                        pins.push((path, pin, data));
                    }
                }
                9 => {
                    if !pins.is_empty() {
                        let (_, pin, data) = pins.swap_remove(r.below(pins.len()));
                        assert_eq!(&*pin, &data[..]);
                    }
                }
                10 => {
                    now += r.below(20) as u64;
                    v.expire(now, 200);
                    open.retain(|&id, _| v.progress(WriteId(id)).is_ok());
                }
                _ => {
                    let mut part = [0; 50];
                    let at = r.below(800);
                    if let Ok(n) = v.read_at(&path, at as u64, &mut part) {
                        let data = model[&path].as_ref().unwrap();
                        let from = at.min(data.len());
                        assert_eq!(&part[..n], &data[from..(from + 50).min(data.len())]);
                    }
                }
            }
            check_accounting(&v);
            if step % 500 == 0 {
                compare(&mut v, &model);
            }
        }
        compare(&mut v, &model);
        assert!(commits > 100, "seed {seed}: {commits} commits");
        assert!(budget > 100_000 || fulls > 50, "seed {seed}: {fulls} full");
        pins.clear();
        for id in open.keys() {
            v.abort(WriteId(*id));
        }
        for entry in v.list("", None, usize::MAX).unwrap() {
            v.remove(&entry.name.to_string(), true).unwrap();
        }
        assert_eq!(v.used(), 0);
    }
}

#[test]
fn a_smaller_budget_keeps_what_is_there_and_takes_no_more() {
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let id = v.create("a", Some(300_000), false).unwrap();
    v.write_at(id, 0, &[7; 1000]).unwrap();
    v.set_budget(100_000);
    assert_eq!(v.info().free, 0);
    assert_eq!(v.create("b", Some(10), false), Err(FileError::Full));
    // The write that was promised its room still has it.
    v.write_at(id, 1000, &[7; 299_000]).unwrap();
    v.commit(id, None).unwrap();
    assert_eq!(v.stat("a").unwrap().size, 300_000);
    v.set_budget(1 << 20);
    assert!(v.info().free > 700_000);
    assert!(v.create("b", Some(10), false).is_ok());
}

#[test]
fn a_held_write_waits_and_is_read_back() {
    let mut v = RamVolume::new(Limits::new(10 << 20));
    for size in [Some(3 << 20), None] {
        let id = v.create("a", size, true).unwrap();
        let data: alloc::vec::Vec<u8> = (0..(2 << 20) + 5).map(|i| (i % 251) as u8).collect();
        assert_eq!(v.read_staged(id, 7, 0, &mut [0; 1]), Err(FileError::Busy));
        v.hold(id, 7).unwrap();
        assert_eq!(v.read_staged(id, 7, 0, &mut [0; 1]), Ok(0));
        v.write_at(id, 0, &data).unwrap();
        let mut got = alloc::vec![0; 100];
        // Across a chunk's end.
        let at = (1 << 20) - 50;
        assert_eq!(v.read_staged(id, 7, at, &mut got), Ok(100));
        assert_eq!(got, data[at as usize..][..100]);
        assert_eq!(v.read_staged(id, 7, data.len() as u64 - 3, &mut got), Ok(3));
        assert_eq!(v.read_staged(id, 7, data.len() as u64, &mut got), Ok(0));
        for past in [data.len() as u64 + 1, u64::MAX] {
            assert_eq!(
                v.read_staged(id, 7, past, &mut got),
                Err(FileError::BadOffset)
            );
        }
        assert_eq!(v.hold(id, 8), Err(FileError::Busy));
        assert!(v.holds(id, 7) && !v.holds(id, 8));
        assert_eq!(v.read_staged(id, 8, 0, &mut got), Err(FileError::Busy));

        // Held again in time it stays; then the silence ends it.
        assert_eq!(v.expire(0, 100), 0);
        v.hold(id, 7).unwrap();
        assert_eq!(v.expire(150, 100), 0);
        assert_eq!(v.expire(249, 100), 0);
        assert_eq!(v.expire(250, 100), 1);
        assert_eq!(v.hold(id, 7), Err(FileError::NotFound));
        assert_eq!(v.read_staged(id, 7, 0, &mut got), Err(FileError::NotFound));
        assert_eq!(v.used(), 0);
    }
}
