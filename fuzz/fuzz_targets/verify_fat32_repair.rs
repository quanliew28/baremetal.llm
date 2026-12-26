//! Mount, check and repair of a damaged FAT32 volume.
//!
//! An input is not an image: it is a real formatted and used volume, a power
//! cut somewhere in a log of later changes, and patches to the places that
//! carry structure. So every input gets past the boot sector unless a patch
//! breaks it on purpose.
//!
//! `[base, cut lo, cut hi, patches...]`, a patch being 8 bytes:
//! `[kind, a0, a1, a2, v0, v1, v2, v3]`.
//!
//! What must hold: no panic; `check` writes nothing; a disk `Owner` does not
//! trust is never written; a volume that passes `check` still passes after use;
//! a cut with no patches mounts, passes `check` and keeps the untouched files.
#![no_main]

use block_device::{BlockDevice, BlockError, BlockInfo};
use file_share::disk::{format, DiskVolume, MIN_DISK};
use file_share::{check, Owner, Ownership, Volume};
use libfuzzer_sys::fuzz_target;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

type Sector = [u8; 512];
const BLOCKS: u64 = MIN_DISK / 512;
const KEEP: &str = "keep/Ünï code file.bin";

#[derive(Default)]
struct State {
    over: HashMap<u64, Sector>,
    writes: usize,
    log: Option<Vec<(u64, Sector)>>,
}

/// A sparse disk: the base image under what was written.
struct Dev {
    base: Arc<HashMap<u64, Sector>>,
    state: Arc<Mutex<State>>,
}

impl Dev {
    fn sector(&self, state: &State, lba: u64) -> Sector {
        state
            .over
            .get(&lba)
            .or_else(|| self.base.get(&lba))
            .copied()
            .unwrap_or([0; 512])
    }
}

impl BlockDevice for Dev {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: 512,
            block_count: BLOCKS,
            read_only: false,
        }
    }

    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        let state = self.state.lock().unwrap();
        for (i, out) in buf.chunks_exact_mut(512).enumerate() {
            out.copy_from_slice(&self.sector(&state, lba + i as u64));
        }
        Ok(())
    }

    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        let mut state = self.state.lock().unwrap();
        state.writes += 1;
        for (i, data) in buf.chunks_exact(512).enumerate() {
            let sector: Sector = data.try_into().unwrap();
            state.over.insert(lba + i as u64, sector);
            if let Some(log) = &mut state.log {
                log.push((lba + i as u64, sector));
            }
        }
        Ok(())
    }
}

struct Base {
    image: Arc<HashMap<u64, Sector>>,
    /// Sector writes of changes made after the image.
    log: Vec<(u64, Sector)>,
}

fn put(volume: &mut DiskVolume, path: &str, data: &[u8], replace: bool) {
    let id = volume
        .create(path, Some(data.len() as u64), replace)
        .unwrap();
    volume.write_at(id, 0, data).unwrap();
    volume.commit(id, None).unwrap();
}

fn keep_bytes() -> Vec<u8> {
    (0..3000u32).map(|i| (i % 251) as u8).collect()
}

fn build(populated: bool) -> Base {
    let state = Arc::new(Mutex::new(State::default()));
    let empty = Arc::new(HashMap::new());
    let mut dev = Dev {
        base: empty.clone(),
        state: state.clone(),
    };
    format(&mut dev, "FUZZ").unwrap();
    let mut volume = DiskVolume::mount(Box::new(dev), false)
        .map_err(|e| e.0)
        .unwrap();
    volume.mkdir("keep").unwrap();
    put(&mut volume, KEEP, &keep_bytes(), false);
    if populated {
        volume.mkdir("a").unwrap();
        volume.mkdir("a/深い フォルダ").unwrap();
        volume.mkdir("b").unwrap();
        put(
            &mut volume,
            "a/a long file name number one.txt",
            &[1; 1500],
            false,
        );
        put(&mut volume, "a/深い フォルダ/Ω.gguf", &[2; 5000], false);
        put(&mut volume, "b/empty", &[], false);
        put(&mut volume, "b/x", &[3; 512], false);
        for i in 0..20 {
            put(
                &mut volume,
                &format!("b/filler number {i}"),
                &[4; 10],
                false,
            );
        }
    }
    let image = Arc::new(state.lock().unwrap().over.clone());
    state.lock().unwrap().log = Some(Vec::new());
    // The changes a cut may fall inside: a new file, a replacement, moves
    // between directories, a removed tree and a file never committed.
    put(&mut volume, "new after the image.bin", &[5; 4000], false);
    if populated {
        put(&mut volume, "b/x", &[6; 2000], true);
        volume
            .rename(
                "a/a long file name number one.txt",
                "b/moved across directories.txt",
                false,
            )
            .unwrap();
        volume
            .rename("a/深い フォルダ", "b/deep moved", false)
            .unwrap();
        volume.rename("b/empty", "a/empty moved", false).unwrap();
        volume.remove("b/deep moved", true).unwrap();
    }
    let open = volume.create("open.bin", Some(3000), false).unwrap();
    volume.write_at(open, 0, &[7; 1600]).unwrap();
    let log = state.lock().unwrap().log.take().unwrap();
    Base { image, log }
}

static BASES: LazyLock<[Base; 2]> = LazyLock::new(|| [build(false), build(true)]);

struct Geometry {
    reserved: u64,
    fat: u64,
}

fn geometry(base: &HashMap<u64, Sector>) -> Geometry {
    let boot = &base[&0];
    Geometry {
        reserved: u16::from_le_bytes([boot[14], boot[15]]).into(),
        fat: u32::from_le_bytes(boot[36..40].try_into().unwrap()).into(),
    }
}

fn patch(dev: &Dev, g: &Geometry, p: &[u8]) {
    let index = u64::from(u32::from_le_bytes([p[1], p[2], p[3], 0]));
    let value = [p[4], p[5], p[6], p[7]];
    let data = g.reserved + 2 * g.fat;
    let mut state = dev.state.lock().unwrap();
    let mut edit = |lba: u64, at: usize, bytes: &[u8]| {
        let lba = lba % BLOCKS;
        let mut sector = dev.sector(&state, lba);
        let n = bytes.len().min(512 - at);
        sector[at..at + n].copy_from_slice(&bytes[..n]);
        state.over.insert(lba, sector);
    };
    match p[0] % 8 {
        // A FAT entry of a low cluster: in both, the first or the second.
        kind @ 0..=2 => {
            let cluster = index % 256;
            let (lba, at) = (cluster / 128, (cluster % 128) as usize * 4);
            if kind != 2 {
                edit(g.reserved + lba, at, &value);
            }
            if kind != 1 {
                edit(g.reserved + g.fat + lba, at, &value);
            }
        }
        // Part of a directory entry among the first data clusters.
        3 | 4 => {
            let lba = data + index % 96;
            let slot = usize::from(p[3] >> 1) % 16 * 32;
            let field = usize::from(p[2]) % 32;
            let len = if p[0] % 8 == 3 { 1 } else { 4.min(32 - field) };
            edit(lba, slot + field, &value[..len]);
        }
        // A whole entry copied over another: the same chain under two names.
        5 => {
            let from = data + u64::from(p[1]) % 96;
            let to = data + u64::from(p[3]) % 96;
            let source = usize::from(p[2]) % 16 * 32;
            let target = usize::from(p[4]) % 16 * 32;
            let mut entry = [0; 32];
            entry.copy_from_slice(&dev.sector(&state, from)[source..source + 32]);
            let mut sector = dev.sector(&state, to);
            sector[target..target + 32].copy_from_slice(&entry);
            // The move mark, on either or neither.
            sector[target + 12] |= p[5] & 1;
            state.over.insert(to, sector);
        }
        // The boot sector and FSInfo, their copies too.
        6 => edit(
            index % 8,
            usize::from(p[4]) + usize::from(p[5] & 1) * 256,
            &p[6..8],
        ),
        // Any sector of the metadata.
        _ => edit(index % (data + 96), usize::from(p[4]) * 2, &p[5..8]),
    }
}

fn walk(volume: &mut dyn Volume, dir: &str, depth: usize, left: &mut usize) {
    let Ok(entries) = volume.list(dir, None, 64) else {
        return;
    };
    for entry in entries {
        if *left == 0 {
            return;
        }
        *left -= 1;
        let path = if dir.is_empty() {
            entry.name.clone()
        } else {
            format!("{dir}/{}", entry.name)
        };
        let _ = volume.stat(&path);
        if entry.directory {
            if depth < 6 {
                walk(volume, &path, depth + 1, left);
            }
        } else {
            let mut buf = [0; 1024];
            let _ = volume.read_at(&path, 0, &mut buf);
            let _ = volume.read_at(&path, entry.size.saturating_sub(7), &mut buf);
        }
    }
}

fn use_it(volume: &mut DiskVolume) {
    walk(volume, "", 0, &mut 200);
    let _ = volume.mkdir("made");
    if let Ok(id) = volume.create("made/new file", Some(1500), false) {
        let _ = volume.write_at(id, 0, &[8; 1500]);
        let _ = volume.commit(id, None);
    }
    if let Ok(id) = volume.create("b/x", None, true) {
        let _ = volume.write_at(id, 0, &[9; 700]);
        volume.abort(id);
    }
    let _ = volume.rename("b/x", "made/x", true);
    let _ = volume.rename("a", "made/a", false);
    let _ = volume.remove("made/a", true);
    let _ = volume.remove("b", true);
}

fuzz_target!(|input: &[u8]| {
    if input.len() < 3 {
        return;
    }
    let base = &BASES[usize::from(input[0] & 1)];
    let cut = usize::from(u16::from_le_bytes([input[1], input[2]])) % (base.log.len() + 1);
    let patches = &input[3..];
    let patches = &patches[..patches.len().min(64 * 8) / 8 * 8];

    let state = Arc::new(Mutex::new(State::default()));
    for (lba, sector) in &base.log[..cut] {
        state.lock().unwrap().over.insert(*lba, *sector);
    }
    let dev = |state: &Arc<Mutex<State>>| Dev {
        base: base.image.clone(),
        state: state.clone(),
    };
    let g = geometry(&base.image);
    for p in patches.chunks_exact(8) {
        patch(&dev(&state), &g, p);
    }
    let damaged = state.lock().unwrap().over.clone();
    let fresh = || {
        Arc::new(Mutex::new(State {
            over: damaged.clone(),
            ..State::default()
        }))
    };

    let sound = check(&mut dev(&state)).is_ok();
    assert_eq!(state.lock().unwrap().writes, 0, "check wrote");

    // The way the phone takes a disk back from a computer.
    let taken = fresh();
    let mut owner = Owner::new();
    let verdict = owner
        .attach(Box::new(dev(&taken)))
        .map_err(|e| e.0)
        .unwrap();
    if verdict == Ownership::LocalReadWrite {
        assert!(sound, "admitted a disk that check refuses");
    } else if sound {
        // `check` is looser than the mount in places (the media byte of the
        // first FAT entry), which then has to keep the disk out.
        assert_eq!(owner.reason(), Some("the filesystem would not mount"));
    }
    if verdict != Ownership::LocalReadWrite {
        walk(&mut owner, "", 0, &mut 100);
        let _ = owner.accept();
        walk(&mut owner, "", 0, &mut 100);
        assert!(owner.mkdir("x").is_err(), "a suspect disk was changed");
        assert_eq!(
            taken.lock().unwrap().writes,
            0,
            "a suspect disk was written"
        );
    }
    drop(owner);

    // The filesystem's own repair, then use.
    let repaired = fresh();
    if let Ok(mut volume) = DiskVolume::mount(Box::new(dev(&repaired)), false).map_err(|e| e.0) {
        if patches.is_empty() {
            walk(&mut volume, "", 0, &mut 200);
            let mut buf = vec![0; 3000];
            assert_eq!(volume.read_at(KEEP, 0, &mut buf), Ok(3000), "cut {cut}");
            assert_eq!(buf, keep_bytes(), "cut {cut}");
            let (mut medium, _) = volume.unmount();
            if let Err(damage) = check(&mut *medium) {
                panic!(
                    "cut {cut} of base {}: after repair: {}",
                    input[0] & 1,
                    damage.0
                );
            }
            volume = DiskVolume::mount(medium, false).map_err(|e| e.0).unwrap();
        }
        let whole = check_copy(base, &repaired);
        use_it(&mut volume);
        let (mut medium, _) = volume.unmount();
        let after = check(&mut *medium);
        if whole {
            if let Err(damage) = after {
                panic!("a whole volume was damaged by use: {}", damage.0);
            }
        }
    } else {
        assert!(!patches.is_empty(), "cut {cut} does not mount");
    }
});

fn check_copy(base: &Base, state: &Arc<Mutex<State>>) -> bool {
    let over = state.lock().unwrap().over.clone();
    check(&mut Dev {
        base: base.image.clone(),
        state: Arc::new(Mutex::new(State {
            over,
            ..State::default()
        })),
    })
    .is_ok()
}
