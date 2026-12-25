//! Random changes against a model in memory, with the power cut at random
//! writes. Seeded: a failure names its seed and step, and happens again.
//! HOST TESTED.
//!
//!     cargo test --release -p fs-exfat --test fuzz
//!     cargo test --release -p fs-exfat --test fuzz -- --ignored --nocapture
//!
//! `BMLLM_FUZZ_SEEDS` sets how many seeds the long run takes (200). The last
//! one also gives images to macOS `fsck_exfat -n`: files under `target/`, never
//! a disk.

use block_device::{check_request, BlockDevice, BlockError, BlockInfo};
use fs_exfat::{builder, ExFat, ExFatRw};
use std::collections::BTreeMap;
use storage_api::{FileStore, StorageError};

const BS: usize = 512;

#[derive(Clone)]
enum Write {
    Data(u64, Vec<u8>),
    Flush,
}

struct Recorder {
    image: Vec<u8>,
    log: Vec<Write>,
}

impl BlockDevice for Recorder {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BS as u32,
            block_count: (self.image.len() / BS) as u64,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let at = lba as usize * BS;
        buf.copy_from_slice(&self.image[at..at + buf.len()]);
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        put(&mut self.image, lba, buf);
        self.log.push(Write::Data(lba, buf.to_vec()));
        Ok(())
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        self.log.push(Write::Flush);
        Ok(())
    }
}

fn recorder(image: Vec<u8>) -> Recorder {
    Recorder {
        image,
        log: Vec::new(),
    }
}

fn put(image: &mut [u8], lba: u64, bytes: &[u8]) {
    let at = lba as usize * BS;
    image[at..at + bytes.len()].copy_from_slice(bytes);
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let seed = self.next();
        (0..len)
            .map(|i| (seed >> (i % 57)) as u8 ^ (i >> 8) as u8)
            .collect()
    }
    /// Sizes around the edges of sectors and clusters, and some larger ones.
    fn size(&mut self) -> usize {
        match self.below(40) {
            0 => 0,
            1 => 1,
            2 => 511,
            3 => 512,
            4 => 513,
            5 => 4096 + self.below(3) - 1,
            6..=9 => self.below(200_000),
            // Enough of these fill the volume.
            10..=13 => 1_000_000 + self.below(2_000_000),
            _ => self.below(3000),
        }
    }
}

/// `None` is a directory.
type Tree = BTreeMap<String, Option<Vec<u8>>>;

/// No two differ only in case.
const NAMES: [&str; 8] = [
    "a",
    "b.bin",
    "with a space",
    "café.gguf",
    "写真",
    "😀 face.txt",
    "a-name-long-enough-to-need-several-entries-for-itself-0123456789-0123456789",
    "d",
];

/// For directories: the public API lists plain ASCII ones only.
const DIRS: [&str; 4] = ["a", "d", "sub.dir", "a-long-directory-name-0123456789"];

/// `path` with a name a directory may have.
fn for_dir(path: &str, random: &mut Random) -> String {
    let name = DIRS[random.below(DIRS.len())];
    match parent(path) {
        "" => name.into(),
        dir => format!("{dir}/{name}"),
    }
}

#[derive(Clone, Debug)]
enum Op {
    Replace(String, Vec<u8>),
    Create(String),
    WriteAt(String, u64, Vec<u8>),
    Truncate(String, u64),
    Mkdir(String),
    RemoveFile(String),
    RemoveDir(String),
    Rename(String, String),
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(p, _)| p)
}

fn inside<'a>(dir: &'a str, path: &'a str) -> bool {
    path.strip_prefix(dir).is_some_and(|r| r.starts_with('/'))
}

fn has_dir(tree: &Tree, dir: &str) -> bool {
    dir.is_empty() || matches!(tree.get(dir), Some(None))
}

/// A path that is there, or one that could be: mostly in a directory that is.
fn pick(tree: &Tree, random: &mut Random) -> String {
    if !tree.is_empty() && random.below(2) == 0 {
        return tree.keys().nth(random.below(tree.len())).unwrap().clone();
    }
    let dirs: Vec<&str> = std::iter::once("")
        .chain(tree.iter().filter(|e| e.1.is_none()).map(|e| e.0.as_str()))
        .filter(|d| d.matches('/').count() < 3)
        .collect();
    let dir = match random.below(12) {
        0 => "nowhere",
        _ => dirs[random.below(dirs.len())],
    };
    let name = NAMES[random.below(NAMES.len())];
    match dir {
        "" => name.into(),
        _ => format!("{dir}/{name}"),
    }
}

fn op(tree: &Tree, random: &mut Random) -> Op {
    let path = pick(tree, random);
    match random.below(12) {
        0..=2 => {
            let size = random.size();
            Op::Replace(path, random.bytes(size))
        }
        3 => Op::Create(path),
        4 | 5 => {
            let len = tree.get(&path).and_then(|v| v.as_ref()).map_or(0, Vec::len);
            let at = random.below(len + 2000) as u64;
            let size = random.size().min(20_000);
            Op::WriteAt(path, at, random.bytes(size))
        }
        6 => Op::Truncate(path, random.size() as u64),
        7 => Op::Mkdir(for_dir(&path, random)),
        8 => Op::RemoveFile(path),
        9 => Op::RemoveDir(path),
        _ => {
            let mut to = pick(tree, random);
            if matches!(tree.get(&path), Some(None)) {
                to = for_dir(&to, random);
            }
            Op::Rename(path, to)
        }
    }
}

/// What `op` does to the model; `None`: the volume must refuse it.
fn model(tree: &Tree, op: &Op) -> Option<Tree> {
    let mut out = tree.clone();
    let file = |p: &str| matches!(tree.get(p), Some(Some(_)));
    let free = |p: &str| !tree.contains_key(p) && has_dir(tree, parent(p));
    match op {
        Op::Replace(p, data) => {
            (file(p) || free(p)).then_some(())?;
            out.insert(p.clone(), Some(data.clone()));
        }
        Op::Create(p) => {
            free(p).then_some(())?;
            out.insert(p.clone(), Some(Vec::new()));
        }
        Op::WriteAt(p, at, data) => {
            let bytes = out.get_mut(p)?.as_mut()?;
            if !data.is_empty() {
                let end = *at as usize + data.len();
                bytes.resize(bytes.len().max(end), 0);
                bytes[*at as usize..end].copy_from_slice(data);
            }
        }
        Op::Truncate(p, len) => out.get_mut(p)?.as_mut()?.resize(*len as usize, 0),
        Op::Mkdir(p) => {
            free(p).then_some(())?;
            out.insert(p.clone(), None);
        }
        Op::RemoveFile(p) => {
            file(p).then_some(())?;
            out.remove(p);
        }
        Op::RemoveDir(p) => {
            let empty = !tree.keys().any(|k| inside(p, k));
            (matches!(tree.get(p), Some(None)) && empty).then_some(())?;
            out.remove(p);
        }
        Op::Rename(from, to) => {
            let value = tree.get(from)?;
            // Onto itself is allowed: its own name is free to take.
            let taken = from != to && tree.contains_key(to);
            let into_itself = value.is_none() && inside(from, to);
            (!taken && !into_itself && has_dir(tree, parent(to))).then_some(())?;
            let moved: Vec<String> = tree
                .keys()
                .filter(|k| *k == from || inside(from, k))
                .cloned()
                .collect();
            let values: Vec<_> = moved.iter().map(|k| out.remove(k).unwrap()).collect();
            for (k, v) in moved.iter().zip(values) {
                out.insert(format!("{to}{}", &k[from.len()..]), v);
            }
        }
    }
    Some(out)
}

fn run(fs: &mut ExFatRw<Recorder>, op: &Op) -> Result<(), StorageError> {
    match op {
        // Not `write_atomic`, which takes ASCII names only.
        Op::Replace(p, data) => {
            let mut rest = &data[..];
            fs.write_from(p, data.len() as u64, |out| {
                let (chunk, later) = rest.split_at(out.len());
                out.copy_from_slice(chunk);
                rest = later;
                Ok(())
            })
        }
        Op::Create(p) => fs.create(p),
        Op::WriteAt(p, at, data) => fs.write_at(p, *at, data),
        Op::Truncate(p, len) => fs.truncate(p, *len),
        Op::Mkdir(p) => fs.create_dir(p),
        Op::RemoveFile(p) => fs.remove_file(p),
        Op::RemoveDir(p) => fs.remove_dir(p),
        Op::Rename(from, to) => fs.rename(from, to),
    }
}

/// Every name, with `read` giving a file's bytes.
fn walk<S: FileStore>(
    fs: &mut S,
    mut read: impl FnMut(&mut S, &str, u64) -> Result<Vec<u8>, StorageError>,
) -> Result<Tree, String> {
    let mut out = Tree::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        let list = fs.list(&dir).map_err(|e| format!("list {dir:?}: {e}"))?;
        for entry in list {
            let path = match dir.as_str() {
                "" => entry.name.clone(),
                _ => format!("{dir}/{}", entry.name),
            };
            let value = if entry.is_dir {
                dirs.push(path.clone());
                None
            } else {
                let data = read(fs, &path, entry.size);
                Some(data.map_err(|e| format!("read {path:?}: {e}"))?)
            };
            out.entry(path).or_insert(value);
        }
    }
    Ok(out)
}

/// All of a sound volume: it must also mount for writing.
fn tree(image: &[u8]) -> Result<Tree, String> {
    let mut fs = ExFatRw::mount(recorder(image.to_vec())).map_err(|e| format!("mount: {e}"))?;
    walk(&mut fs, |fs, path, size| {
        let mut data = vec![0; size as usize];
        let mut at = 0;
        while at < data.len() {
            match fs.read_path_at(path, at as u64, &mut data[at..])? {
                0 => return Err(StorageError::Corrupt("short read")),
                n => at += n,
            }
        }
        Ok(data)
    })
}

/// The reader that serves models takes plain ASCII paths only: of other files the
/// length alone is looked at before a repair.
fn masked(path: &str, data: Vec<u8>) -> Vec<u8> {
    match storage_api::validate_path(path).is_ok() {
        true => data,
        false => vec![0; data.len()],
    }
}

/// What a reader finds on a volume as the cut left it.
fn as_left(image: &[u8]) -> Result<Tree, String> {
    let mut fs = ExFat::mount(recorder(image.to_vec())).map_err(|e| format!("mount: {e}"))?;
    walk(
        &mut fs,
        |fs, path, size| match storage_api::validate_path(path).is_ok() {
            true => fs.read_all(path),
            false => Ok(vec![0; size as usize]),
        },
    )
}

fn mask(tree: &Tree) -> Tree {
    tree.iter()
        .map(|(p, v)| (p.clone(), v.clone().map(|d| masked(p, d))))
        .collect()
}

/// The image a cut during `log` can leave: at a random write, any of the writes
/// since the last flush lost, and the last one torn.
fn cut(base: &[u8], log: &[Write], random: &mut Random) -> Vec<u8> {
    let writes = log.iter().filter(|w| matches!(w, Write::Data(..))).count();
    let at = random.below(writes);
    let mut image = base.to_vec();
    let mut pending: Vec<(u64, &[u8])> = Vec::new();
    let mut seen = 0;
    for write in log {
        match write {
            Write::Flush => {
                for (lba, bytes) in pending.drain(..) {
                    put(&mut image, lba, bytes);
                }
            }
            Write::Data(lba, bytes) => {
                pending.push((*lba, bytes));
                if seen == at {
                    break;
                }
                seen += 1;
            }
        }
    }
    let (lba, bytes) = pending.pop().unwrap();
    let all = random.below(3) == 0;
    for (lba, bytes) in pending {
        if all || random.below(2) == 0 {
            put(&mut image, lba, bytes);
        }
    }
    let sectors = bytes.len() / BS;
    let kept = match random.below(3) {
        0 => 0,
        1 => sectors,
        _ => random.below(sectors + 1),
    };
    put(&mut image, lba, &bytes[..kept * BS]);
    image
}

/// Whether `seen` is what a cut during `op` may leave.
fn allowed(seen: &Tree, before: &Tree, after: &Tree, op: &Op) -> bool {
    if seen == before || seen == after {
        return true;
    }
    match op {
        // Not atomic: both names, or for a directory both trees.
        Op::Rename(..) => {
            let mut union = before.clone();
            union.extend(after.clone());
            *seen == union
        }
        // Overwritten bytes are not protected: each is the old or the new one.
        Op::WriteAt(path, ..) => {
            let (Some(Some(old)), Some(Some(new)), Some(Some(got))) =
                (before.get(path), after.get(path), seen.get(path))
            else {
                return false;
            };
            let mut rest = seen.clone();
            rest.insert(path.clone(), Some(old.clone()));
            rest == *before
                && (got.len() == old.len() || got.len() == new.len())
                && got
                    .iter()
                    .enumerate()
                    .all(|(i, b)| Some(b) == old.get(i) || Some(b) == new.get(i))
        }
        _ => false,
    }
}

fn blank() -> Vec<u8> {
    let mut image = vec![0u8; 4 << 20];
    builder::build(image.len() as u64, Some(0), &[], |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    image
}

#[derive(Default)]
struct Count {
    done: u32,
    refused: u32,
    full: u32,
    cuts: u32,
}

/// `keep` is given images that must be sound: after changes, and repaired.
fn fuzz(seed: u64, steps: u32, cuts: u32, count: &mut Count, mut keep: impl FnMut(&[u8])) {
    let mut random = Random(seed);
    let mut image = blank();
    let mut now = Tree::new();
    for step in 0..steps {
        let op = op(&now, &mut random);
        let what = || match &op {
            Op::Replace(p, d) => format!("seed {seed} step {step}: replace {p:?} {}", d.len()),
            Op::WriteAt(p, at, d) => {
                format!("seed {seed} step {step}: write {p:?} at {at} {}", d.len())
            }
            other => format!("seed {seed} step {step}: {other:?}"),
        };
        let expected = model(&now, &op);
        let mut fs = ExFatRw::mount(recorder(image.clone()))
            .unwrap_or_else(|e| panic!("{}: mount before: {e}", what()));
        let result = run(&mut fs, &op);
        let report = fs
            .check()
            .unwrap_or_else(|e| panic!("{}: check: {e}", what()));
        assert_eq!(
            (report.leaked_clusters, report.leftovers),
            (0, 0),
            "{}",
            what()
        );
        let device = fs.into_device();
        let after = match (&result, expected) {
            (Ok(()), Some(after)) => after,
            // No room is the one thing the model does not know.
            (Err(StorageError::QuotaExceeded), Some(_)) => {
                count.full += 1;
                now.clone()
            }
            (Err(_), None) => now.clone(),
            (result, expected) => panic!(
                "{}: {result:?}, the model {}",
                what(),
                if expected.is_some() {
                    "does it"
                } else {
                    "refuses"
                }
            ),
        };
        match result {
            Ok(()) => count.done += 1,
            Err(_) => count.refused += 1,
        }
        let got = tree(&device.image).unwrap_or_else(|e| panic!("{}: {e}", what()));
        assert!(
            got == after,
            "{}: the volume differs from the model",
            what()
        );
        let writes = device.log.iter().any(|w| matches!(w, Write::Data(..)));
        for n in 0..if writes { cuts } else { 0 } {
            let state = cut(&image, &device.log, &mut random);
            let what = || format!("{}: cut {n}", what());
            let seen = as_left(&state).unwrap_or_else(|e| panic!("{}: {e}", what()));
            assert!(
                allowed(&seen, &mask(&now), &mask(&after), &op),
                "{}: after the cut",
                what()
            );
            let (mut fs, _) = ExFatRw::recover(recorder(state))
                .unwrap_or_else(|e| panic!("{}: recover: {e}", what()));
            let report = fs.check().unwrap();
            assert_eq!(
                (report.leaked_clusters, report.leftovers),
                (0, 0),
                "{}",
                what()
            );
            let repaired = fs.into_device().image;
            let seen = tree(&repaired).unwrap_or_else(|e| panic!("{}: {e}", what()));
            assert!(
                allowed(&seen, &now, &after, &op),
                "{}: after repair",
                what()
            );
            keep(&repaired);
            count.cuts += 1;
        }
        keep(&device.image);
        image = device.image;
        now = after;
    }
}

fn report(seeds: u64, count: &Count) {
    println!(
        "{seeds} seeds: {} changes, {} refusals ({} for room), {} cuts",
        count.done, count.refused, count.full, count.cuts
    );
}

#[test]
fn random_changes_and_cuts_match_the_model() {
    let mut count = Count::default();
    for seed in 0..12 {
        fuzz(seed, 150, 2, &mut count, |_| {});
    }
    report(12, &count);
    assert!(count.done > 500 && count.cuts > 1000 && count.refused > 500 && count.full > 0);
}

#[test]
#[ignore = "minutes: cargo test --release -p fs-exfat --test fuzz -- --ignored"]
fn many_seeds() {
    let seeds = std::env::var("BMLLM_FUZZ_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let mut count = Count::default();
    for seed in 100..100 + seeds {
        fuzz(seed, 300, 6, &mut count, |_| {});
    }
    report(seeds, &count);
}

/// Runs `hdiutil`; what it printed.
#[cfg(target_os = "macos")]
fn hdiutil(args: &[&std::ffi::OsStr]) -> String {
    let out = std::process::Command::new("/usr/bin/hdiutil")
        .args(args)
        .output()
        .expect("hdiutil");
    assert!(out.status.success(), "hdiutil {args:?}: {out:?}");
    String::from_utf8(out.stdout).unwrap()
}

/// `fsck_exfat -n` needs a device: the image FILE is attached read-only and not
/// mounted, the node is used only once `hdiutil` says it is that file's, and it
/// is detached again. As `tools/exfat-macos-check.sh` does.
#[cfg(target_os = "macos")]
fn fsck(image: &std::path::Path) -> (bool, String) {
    let attach = [
        "attach",
        "-nomount",
        "-readonly",
        "-imagekey",
        "diskimage-class=CRawDiskImage",
    ];
    let mut args: Vec<&std::ffi::OsStr> = attach.iter().map(|a| a.as_ref()).collect();
    args.push(image.as_os_str());
    let attached = hdiutil(&args);
    let device = attached.split_whitespace().next().expect("a device");
    let mut ours = false;
    let mut owned = false;
    for line in hdiutil(&["info".as_ref()]).lines() {
        if let Some(path) = line.strip_prefix("image-path") {
            let path = path.trim_start_matches([' ', ':']);
            ours = std::path::Path::new(path) == image;
        }
        owned |= ours && line.split_whitespace().next() == Some(device);
    }
    assert!(owned, "{device} is not the image's");
    let out = std::process::Command::new("/sbin/fsck_exfat")
        .args(["-n", device])
        .output()
        .expect("fsck_exfat");
    hdiutil(&["detach".as_ref(), device.as_ref()]);
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let good = out.status.success() && said.contains("appears to be OK");
    (good, said + &String::from_utf8_lossy(&out.stderr))
}

/// macOS's own checker on a sample of the images, which are ordinary files.
#[test]
#[ignore = "needs macOS fsck_exfat"]
#[cfg(target_os = "macos")]
fn macos_checker_accepts_a_sample() {
    let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .canonicalize()
        .unwrap();
    let path = directory.join("fuzz-exfat.img");
    let mut checked = 0;
    for seed in 0..8 {
        let mut n = 0u32;
        fuzz(seed, 200, 1, &mut Count::default(), |image| {
            n += 1;
            if !n.is_multiple_of(29) {
                return;
            }
            std::fs::write(&path, image).unwrap();
            let (good, said) = fsck(&path);
            assert!(good, "seed {seed} image {n}: {said}");
            checked += 1;
        });
    }
    std::fs::remove_file(&path).unwrap();
    println!("fsck_exfat accepted {checked} images");
    assert!(checked > 50);
}

/// What `fsck_exfat` refused in a fresh volume: the bitmap and the up-case
/// table need FAT chains, and the table must reach all 65536 units.
#[test]
fn a_built_volume_has_chains_and_a_whole_upcase_table() {
    let mut image = vec![0u8; 4 << 20];
    let built = builder::build(image.len() as u64, Some(0), &[], |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
    let fat = built.fat_offset as usize * BS;
    for first in [built.bitmap_first_cluster, built.upcase_first_cluster] {
        let mut cluster = first;
        for _ in 0..1000 {
            cluster = word(fat + cluster as usize * 4);
            if cluster == 0xffff_ffff {
                break;
            }
            assert!(cluster >= 2, "chain of {first} breaks");
        }
        assert_eq!(cluster, 0xffff_ffff);
    }
    let table = built.data_offset as usize
        + (built.upcase_first_cluster - 2) as usize * built.cluster_bytes as usize;
    // 128 units, then "the other 65408 are themselves".
    assert_eq!(word(table + 256), 0xff80_ffff);
}
