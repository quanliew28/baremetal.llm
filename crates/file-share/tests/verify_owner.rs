//! The hand-over of the USB disk (CONTRACTS.md, "Who owns the USB disk"):
//! random orders of everything a person, a computer and a client can do, and
//! what must hold after each.

use block_device::{BlockDevice, BlockError, BlockInfo};
use file_share::disk::{format, DiskVolume, Medium, RamDisk, MIN_DISK};
use file_share::ram::{Limits, RamVolume};
use file_share::{check, FileError, Owner, Ownership, Volume, WriteId};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// A disk that counts its writes, so that "nothing here wrote it" can be told,
/// and is dropped with whoever holds it.
struct Counting {
    disk: RamDisk,
    writes: Arc<AtomicUsize>,
}

impl BlockDevice for Counting {
    fn info(&self) -> BlockInfo {
        self.disk.info()
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        self.disk.read_blocks(lba, buf)
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.disk.write_blocks(lba, buf)
    }
}

fn medium() -> (Medium, Arc<AtomicUsize>) {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "VERIFY").unwrap();
    let writes = Arc::new(AtomicUsize::new(0));
    let medium = Box::new(Counting {
        disk,
        writes: writes.clone(),
    });
    (medium, writes)
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn put(volume: &mut dyn Volume, path: &str, data: &[u8]) -> Result<(), FileError> {
    let id = volume.create(path, Some(data.len() as u64), true)?;
    volume.write_at(id, 0, data)?;
    volume.commit(id, None).map(drop)
}

fn read(volume: &mut dyn Volume, path: &str) -> Result<Vec<u8>, FileError> {
    let size = volume.stat(path)?.size as usize;
    let mut out = vec![0; size];
    let mut at = 0;
    while at < size {
        let n = volume.read_at(path, at as u64, &mut out[at..])?;
        assert!(n > 0, "{path} is shorter than it says");
        at += n;
    }
    Ok(out)
}

fn bytes(r: &mut Random) -> Vec<u8> {
    let len = [0, 1, 511, 512, 513, 4000, 20_000][r.below(7)];
    let salt = r.below(256);
    (0..len).map(|i| (i * 11 + salt) as u8).collect()
}

/// What a computer does while it has the disk. `Some(map)`: it behaved, and
/// these are its files; `None`: it left something that need not be whole.
fn computer(
    r: &mut Random,
    medium: Medium,
    files: &BTreeMap<String, Vec<u8>>,
) -> (Medium, Option<BTreeMap<String, Vec<u8>>>, bool) {
    let mut files = files.clone();
    let mut medium = medium;
    let choice = match check(&mut *medium).is_ok() {
        true => r.below(5),
        false => 0,
    };
    match choice {
        // Looks and ejects.
        0 => (medium, Some(files), true),
        // Writes properly and ejects, or is unplugged after.
        1 | 2 => {
            let mut volume = DiskVolume::mount(medium, false).map_err(|e| e.0).unwrap();
            let name = format!("pc {}.txt", r.below(4));
            let data = bytes(r);
            put(&mut volume, &name, &data).unwrap();
            files.insert(name, data);
            let (medium, done) = volume.unmount();
            done.unwrap();
            (medium, Some(files), r.below(4) != 0)
        }
        // Writes rubbish somewhere in the metadata.
        _ => {
            let mut sector = [0; 512];
            let lba = match r.below(3) {
                0 => r.below(8) as u64,
                1 => 32 + r.below(4) as u64,
                _ => r.below(2000) as u64,
            };
            medium.read_blocks(lba, &mut sector).unwrap();
            for _ in 0..1 + r.below(20) {
                sector[r.below(512)] ^= 1 << r.below(8);
            }
            medium.write_blocks(lba, &sector).unwrap();
            (medium, None, r.below(2) == 0)
        }
    }
}

#[test]
fn random_hand_overs_never_lose_a_committed_file_without_saying() {
    for seed in 1..=60u64 {
        let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let (first, writes) = medium();
        let mut owner = Owner::new();
        owner.attach(first).map_err(|e| e.0).unwrap();
        let mut out: Option<Medium> = None;
        // What the phone's side was told is there. `None`: the computer or a
        // person has had the last word since, and it is learnt anew.
        let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut upload: Option<(WriteId, String, Vec<u8>, usize)> = None;
        for n in 0..300 {
            let what = format!("seed {seed} step {n}");
            let state = owner.state();
            let before = writes.load(Ordering::Relaxed);
            let writable = state == Ownership::LocalReadWrite;
            match r.below(16) {
                0 | 1 => {
                    let name = format!("f{}.bin", r.below(5));
                    let data = bytes(&mut r);
                    let busy = upload.as_ref().is_some_and(|u| u.1 == name);
                    match put(&mut owner, &name, &data) {
                        Ok(()) => {
                            assert!(writable, "{what}: wrote in {state:?}");
                            files.insert(name, data);
                        }
                        Err(e) => assert!(!writable || busy, "{what}: {e:?}"),
                    }
                }
                2 => {
                    if upload.is_none() {
                        let name = format!("u{}.bin", r.below(3));
                        let data = bytes(&mut r);
                        match owner.create(&name, Some(data.len() as u64), true) {
                            Ok(id) => {
                                assert!(writable, "{what}");
                                upload = Some((id, name, data, 0));
                            }
                            Err(e) => assert!(!writable, "{what}: {e:?}"),
                        }
                    }
                }
                3 | 4 => {
                    if let Some((id, name, data, at)) = &mut upload {
                        if *at < data.len() {
                            let end = (*at + 1 + r.below(3000)).min(data.len());
                            owner
                                .write_at(*id, *at as u64, &data[*at..end])
                                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                            *at = end;
                        } else {
                            owner.commit(*id, None).unwrap_or_else(|e| {
                                panic!("{what}: {e:?}");
                            });
                            files.insert(name.clone(), data.clone());
                            upload = None;
                        }
                    }
                }
                5 => {
                    let name = format!("f{}.bin", r.below(5));
                    if owner.remove(&name, false).is_ok() {
                        assert!(writable, "{what}");
                        files.remove(&name);
                    }
                }
                6 => {
                    let abort = r.below(2) == 0;
                    let open = upload.is_some();
                    match owner.export(abort) {
                        Ok(medium) => {
                            assert!(abort || !open, "{what}: exported over an upload");
                            assert!(out.is_none(), "{what}: two media");
                            out = Some(medium);
                            upload = None;
                        }
                        Err(e) => assert!(
                            !matches!(
                                state,
                                Ownership::LocalReadWrite | Ownership::ExportPreparing
                            ) || open && !abort,
                            "{what}: {e:?} in {state:?}"
                        ),
                    }
                }
                7 => {
                    let _ = owner.prepare_export();
                }
                8 => owner.cancel_export(),
                9 | 10 => {
                    if let Some(mut medium) = out.take() {
                        // A computer that was given a damaged disk need not
                        // leave a whole one.
                        let sound = check(&mut *medium).is_ok();
                        let (medium, result, clean) = computer(&mut r, medium, &files);
                        // The computer's own writes are not the phone's.
                        let state = owner
                            .import(medium, clean)
                            .unwrap_or_else(|_| panic!("{what}: import refused"));
                        match result.filter(|_| sound) {
                            Some(found) => {
                                files = found;
                                let want = if clean {
                                    Ownership::LocalReadWrite
                                } else {
                                    Ownership::RecoveryRequired
                                };
                                assert_eq!(state, want, "{what}: {:?}", owner.reason());
                            }
                            None => {
                                if !clean {
                                    assert_eq!(state, Ownership::RecoveryRequired, "{what}");
                                }
                                // Unknown until a reformat.
                                files.clear();
                                if state == Ownership::LocalReadWrite {
                                    owner.reformat("AGAIN").unwrap();
                                }
                            }
                        }
                        continue;
                    }
                }
                11 => {
                    if let Ok(medium) = owner.export_for_repair() {
                        assert!(
                            matches!(
                                state,
                                Ownership::LocalReadOnly | Ownership::RecoveryRequired
                            ),
                            "{what}"
                        );
                        assert!(out.is_none(), "{what}: two media");
                        out = Some(medium);
                        upload = None;
                    }
                }
                12 => {
                    if owner.accept().is_ok() {
                        assert_eq!(state, Ownership::RecoveryRequired, "{what}");
                        assert_eq!(owner.state(), Ownership::LocalReadOnly);
                    }
                }
                13 if r.below(4) == 0 => {
                    let open = upload.is_some();
                    if owner.reformat("NEW").is_ok() {
                        assert!(!open, "{what}: formatted over an upload");
                        assert_eq!(owner.state(), Ownership::LocalReadWrite, "{what}");
                        files.clear();
                        continue;
                    }
                }
                14 => {
                    // Without a clock an idle upload goes on the second call.
                    let gone = owner.expire(1000, 10) + owner.expire(2000, 10);
                    if gone > 0 {
                        upload = None;
                    }
                }
                _ => {
                    if let Ok(medium) = owner.detach() {
                        assert!(upload.is_none() && out.is_none(), "{what}");
                        assert_eq!(owner.state(), Ownership::Offline);
                        assert!(owner.stat("").is_err());
                        owner.attach(medium).map_err(|e| e.0).unwrap();
                        if owner.state() != Ownership::LocalReadWrite {
                            files.clear();
                        }
                    }
                }
            }
            // Outside `LocalReadWrite` nothing here writes, but for an upload
            // that was under way before an export, and a reformat or a clean
            // up that the states themselves ask for.
            let after = writes.load(Ordering::Relaxed);
            if matches!(
                state,
                Ownership::LocalReadOnly | Ownership::RecoveryRequired
            ) && owner.state() == state
            {
                assert_eq!(after, before, "{what}: wrote a {state:?} disk");
            }
            if state == Ownership::HostOwned && owner.state() == state {
                assert_eq!(after, before, "{what}: wrote the computer's disk");
                assert!(owner.stat("").is_err(), "{what}");
                assert!(owner.list("", None, 9).is_err(), "{what}");
                assert!(owner.create("x", None, true).is_err(), "{what}");
                assert!(owner.mkdir("x").is_err(), "{what}");
                assert!(owner.writes().is_empty(), "{what}");
            }
            if matches!(
                owner.state(),
                Ownership::LocalReadWrite | Ownership::ExportPreparing
            ) {
                for (name, data) in &files {
                    let got = read(&mut owner, name);
                    assert!(got.as_ref() == Ok(data), "{what}: {name} lost or changed");
                }
            }
        }
        drop(owner);
        drop(out);
        assert_eq!(
            Arc::strong_count(&writes),
            1,
            "seed {seed}: the medium is held"
        );
    }
}

#[test]
fn a_write_id_from_before_the_hand_over_names_nothing_after_it() {
    let (first, _) = medium();
    let mut owner = Owner::new();
    owner.attach(first).map_err(|e| e.0).unwrap();
    let old = owner.create("alice.bin", Some(5), false).unwrap();
    let medium = owner.export(true).unwrap();
    owner.import(medium, true).map_err(|e| e.0).unwrap();
    let new = owner.create("bob.bin", Some(5), false).unwrap();
    assert_ne!(old, new);
    // Alice goes on where she was, which is nowhere.
    assert_eq!(owner.write_at(old, 0, b"alice"), Err(FileError::NotFound));
    assert_eq!(owner.progress(new).unwrap().written, 0);
}

#[test]
fn write_ids_in_memory_are_not_reused() {
    let mut volume = RamVolume::new(Limits::new(1 << 20));
    let mut seen = Vec::new();
    for _ in 0..100 {
        let id = volume.create("a", Some(1), true).unwrap();
        assert!(!seen.contains(&id));
        seen.push(id);
        volume.abort(id);
    }
}

#[test]
fn what_check_passes_mounts() {
    let (mut disk, _) = medium();
    let mut boot = [0; 512];
    disk.read_blocks(0, &mut boot).unwrap();
    let reserved = u64::from(u16::from_le_bytes([boot[14], boot[15]]));
    let fat = u64::from(u32::from_le_bytes(boot[36..40].try_into().unwrap()));
    for at in [reserved, reserved + fat] {
        let mut sector = [0; 512];
        disk.read_blocks(at, &mut sector).unwrap();
        sector[0] = 0xf0;
        disk.write_blocks(at, &sector).unwrap();
    }
    if check(&mut *disk).is_ok() {
        assert!(DiskVolume::mount(disk, false).is_ok());
    }
}
