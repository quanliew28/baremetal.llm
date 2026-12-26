//! The power goes after each block written, in each kind of change and in
//! the repair that follows. What is left is judged by `check`, then mounted,
//! which recovers it, and judged again.

use super::*;

/// A disk that stops after `left` more blocks.
struct Cut {
    disk: Sparse,
    left: Arc<Mutex<u64>>,
}

impl BlockDevice for Cut {
    fn info(&self) -> BlockInfo {
        self.disk.info()
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.disk.read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        for (n, block) in buf.chunks_exact(BLOCK).enumerate() {
            let mut left = self.left.lock().unwrap();
            if *left == 0 {
                return Err(BlockError::Io);
            }
            *left -= 1;
            self.disk.write_blocks(lba + n as u64, block)?;
        }
        Ok(())
    }
}

fn copy(disk: &Sparse) -> Sparse {
    Sparse {
        blocks: disk.blocks,
        data: Arc::new(Mutex::new(disk.data.lock().unwrap().clone())),
    }
}

/// Path to contents; `None` is a directory.
type Tree = BTreeMap<String, Option<Vec<u8>>>;

fn tree(disk: &Sparse) -> Tree {
    let mut v = mount(disk.medium(), true);
    let mut all = Tree::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for e in v.list(&dir, None, 999).unwrap() {
            let path = if dir.is_empty() {
                e.name
            } else {
                format!("{dir}/{}", e.name)
            };
            if e.directory {
                dirs.push(path.clone());
                all.insert(path, None);
            } else {
                let data = get(&mut v, &path);
                all.insert(path, Some(data));
            }
        }
    }
    all
}

/// Makes the change with power for `stop` blocks only.
fn cut_at(
    base: &Sparse,
    change: &dyn Fn(&mut DiskVolume) -> Result<(), FileError>,
    stop: u64,
) -> Sparse {
    let disk = copy(base);
    let cut = Cut {
        disk: disk.clone(),
        left: Arc::new(Mutex::new(stop)),
    };
    let mut v = mount(Box::new(cut), false);
    assert!(change(&mut v).is_err(), "cut at {stop}");
    drop(v.unmount());
    disk
}

/// Mounting for writing repairs what a cut left. The power goes during that
/// too, at each block, and the next mount takes it up.
fn repair(disk: &Sparse, judge: &dyn Fn(Tree)) {
    for stop in 0.. {
        let trial = copy(disk);
        let left = Arc::new(Mutex::new(stop));
        let cut = Cut {
            disk: trial.clone(),
            left: left.clone(),
        };
        drop(DiskVolume::mount(Box::new(cut), false));
        let finished = *left.lock().unwrap() > 0;
        drop(mount(trial.medium(), false).unmount());
        assert_eq!(check(&mut trial.clone()), Ok(()), "repair cut at {stop}");
        judge(tree(&trial));
        if finished {
            break;
        }
    }
}

/// The blocks the change writes, and the trees before and after it.
fn measure(
    base: &Sparse,
    change: &dyn Fn(&mut DiskVolume) -> Result<(), FileError>,
) -> (u64, Tree, Tree) {
    let done = copy(base);
    let left = Arc::new(Mutex::new(u64::MAX));
    let cut = Cut {
        disk: done.clone(),
        left: left.clone(),
    };
    let mut v = mount(Box::new(cut), false);
    change(&mut v).unwrap();
    let writes = u64::MAX - *left.lock().unwrap();
    drop(v.unmount());
    assert_eq!(check(&mut done.clone()), Ok(()));
    let (before, after) = (tree(base), tree(&done));
    assert_ne!(before, after);
    (writes, before, after)
}

/// After a cut at any block the tree is the old one or the new one.
fn cuts(base: &Sparse, change: &dyn Fn(&mut DiskVolume) -> Result<(), FileError>) {
    let (writes, before, after) = measure(base, change);
    for stop in 0..writes {
        let disk = cut_at(base, change, stop);
        let judge = |now: Tree| assert!(now == before || now == after, "after {stop}: {now:?}");
        if check(&mut disk.clone()).is_ok() {
            judge(tree(&disk));
        }
        repair(&disk, &judge);
    }
}

/// A tree with a directory full enough that the next name needs more of it.
fn base() -> Sparse {
    let disk = Sparse::formatted(34 << 20);
    let mut v = mount(disk.medium(), false);
    for dir in ["dir", "dir/sub", "other", "empty"] {
        v.mkdir(dir).unwrap();
    }
    put(&mut v, "dir/sub/deep", &pattern(1500, 1)).unwrap();
    put(&mut v, "dir/file", &pattern(3000, 2)).unwrap();
    put(&mut v, "other/target", &pattern(700, 3)).unwrap();
    // Sixteen entries to the sector: these put later names far away.
    for n in 0..9 {
        put(&mut v, &format!("other/filler {n}"), b"").unwrap();
    }
    drop(v.unmount());
    disk
}

#[test]
fn a_finished_write_is_whole_or_not_there() {
    let base = base();
    for (path, replace) in [("other/new file", false), ("dir/file", true)] {
        cuts(&base, &|v| {
            let id = v.create(path, None, replace)?;
            v.write_at(id, 0, &pattern(1000, 7))?;
            v.write_at(id, 1000, &pattern(900, 8))?;
            v.commit(id, None).map(drop)
        });
    }
}

#[test]
fn mkdir_and_removal_are_whole_or_not_there() {
    let base = base();
    cuts(&base, &|v| v.mkdir("other/new directory"));
    cuts(&base, &|v| v.remove("empty", false));
    cuts(&base, &|v| v.remove("dir", true));
    cuts(&base, &|v| v.remove("dir/file", false));
}

#[test]
fn a_rename_is_whole_or_not_there() {
    let base = base();
    // In one sector, and across two: files, directories, a replaced file.
    for (from, to, replace) in [
        ("empty", "vacant", false),
        ("dir/file", "other/moved file", false),
        ("dir/sub", "other/sub moved", false),
        ("dir/file", "other/target", true),
        ("dir", "other/whole tree", false),
    ] {
        cuts(&base, &|v| v.rename(from, to, replace));
    }
}

/// With no chain to tell its entries by, an empty file may keep both names.
/// It always has one.
#[test]
fn an_empty_file_is_never_lost_by_a_rename() {
    let base = base();
    let (from, to) = ("other/filler 0", "dir/sub/moved nothing");
    let change = |v: &mut DiskVolume| v.rename(from, to, false);
    let (writes, before, after) = measure(&base, &change);
    let mut both = before.clone();
    both.extend(after.clone());
    let mut doubled = 0;
    for stop in 0..writes {
        let disk = cut_at(&base, &change, stop);
        drop(mount(disk.medium(), false).unmount());
        assert_eq!(check(&mut disk.clone()), Ok(()), "after {stop}");
        let now = tree(&disk);
        assert!(
            now == before || now == after || now == both,
            "after {stop}: {now:?}"
        );
        doubled += usize::from(now == both);
    }
    // The window is real: the two entries are in different sectors.
    assert!(doubled > 0);
}
