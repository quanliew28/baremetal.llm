//! The repeated operations of Phase 29.7 that no other test repeats: catalogue
//! refreshes, uploads cancelled and begun again, hand-overs of the USB disk,
//! and full storage. `BMLLM_CYCLES` sets how often; the default is 1,000.

use file_share::both::Both;
use file_share::disk::{format, RamDisk, MIN_DISK};
use file_share::ram::{Limits, RamVolume};
use file_share::{FileError, Owner, Ownership, Volume};
use model_store::shared;

fn cycles() -> usize {
    let set = std::env::var("BMLLM_CYCLES").ok();
    set.and_then(|v| v.parse().ok()).unwrap_or(1000)
}

fn both() -> Both {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    Both {
        memory: RamVolume::new(Limits::new(4 << 20)),
        disk: Some(owner),
    }
}

fn put(v: &mut Both, path: &str, data: &[u8]) -> Result<(), FileError> {
    let id = v.create(path, Some(data.len() as u64), true)?;
    let done = v
        .write_at(id, 0, data)
        .and_then(|()| v.commit(id, None).map(drop));
    if done.is_err() {
        v.abort(id);
    }
    done
}

fn owner(v: &mut Both) -> &mut Owner {
    v.disk.as_mut().unwrap()
}

fn free(v: &Both) -> [u64; 2] {
    [v.info_at("").free, v.info_at("USB disk").free]
}

#[test]
fn catalogue_refreshes_follow_the_files() {
    let mut v = both();
    let paths = ["a.gguf", "USB disk/b.gguf"];
    for n in 0..cycles() {
        let path = paths[n / 2 % 2];
        // Added, then removed: the list follows each time.
        if n % 2 == 0 {
            put(&mut v, path, b"GGUF").unwrap();
        } else {
            v.remove(path, false).unwrap();
        }
        let found = shared::scan(&v);
        assert_eq!(found.len(), usize::from(n % 2 == 0), "refresh {n}");
    }
}

#[test]
fn uploads_cancelled_and_begun_again_keep_no_room() {
    let mut v = both();
    put(&mut v, "kept", b"kept").unwrap();
    put(&mut v, "USB disk/kept", b"kept").unwrap();
    let start = free(&v);
    let data = vec![7u8; 100_000];
    for n in 0..cycles() {
        for path in ["up", "USB disk/up"] {
            let id = v.create(path, Some(data.len() as u64), true).unwrap();
            let part = n * 997 % data.len();
            v.write_at(id, 0, &data[..part]).unwrap();
            assert_eq!(v.stat(path), Err(FileError::NotFound), "cycle {n}");
            v.abort(id);
            assert_eq!(v.progress(id), Err(FileError::NotFound), "cycle {n}");
            assert_eq!(v.write_at(id, part as u64, b"x"), Err(FileError::NotFound));
        }
        assert!(v.writes().is_empty(), "cycle {n}");
        assert_eq!(free(&v), start, "cycle {n}");
    }
}

#[test]
fn the_disk_goes_to_the_computer_and_back_again_and_again() {
    let mut v = both();
    put(&mut v, "USB disk/kept", b"kept").unwrap();
    let start = free(&v)[1];
    for n in 0..cycles() {
        // Every other time with an upload under way, which is ended.
        let open = (n % 2 == 0).then(|| {
            let id = v.create("USB disk/up", Some(4096), true).unwrap();
            v.write_at(id, 0, &[1; 512]).unwrap();
            assert_eq!(owner(&mut v).export(false).err(), Some(FileError::Busy));
            id
        });
        let medium = owner(&mut v).export(true).unwrap();
        assert_eq!(v.stat("USB disk/kept"), Err(FileError::Busy), "cycle {n}");
        // Every seventh time the computer does not eject it.
        let clean = n % 7 != 6;
        let state = owner(&mut v)
            .import(medium, clean)
            .map_err(|e| e.0)
            .unwrap();
        if let Some(id) = open {
            assert!(v.writes().iter().all(|w| w.id != id), "cycle {n}");
        }
        assert_eq!(v.stat("USB disk/kept").unwrap().size, 4, "cycle {n}");
        if clean {
            assert_eq!(state, Ownership::LocalReadWrite, "cycle {n}");
        } else {
            assert_eq!(state, Ownership::RecoveryRequired, "cycle {n}");
            assert!(v.create("USB disk/no", None, false).is_err(), "cycle {n}");
            // To the computer to be repaired, and back.
            let medium = owner(&mut v).export_for_repair().unwrap();
            let state = owner(&mut v).import(medium, true).map_err(|e| e.0);
            assert_eq!(state, Ok(Ownership::LocalReadWrite), "cycle {n}");
        }
        assert_eq!(free(&v)[1], start, "cycle {n}");
    }
}

#[test]
fn full_storage_refuses_and_is_whole_after_room_is_made() {
    let mut v = both();
    let data = vec![3u8; 1 << 20];
    // Each round fills both sides; a tenth as many rounds as cycles.
    for round in 0..cycles().div_ceil(10) {
        for folder in ["", "USB disk/"] {
            let mut stored = 0;
            let error = loop {
                match put(&mut v, &format!("{folder}f{stored}"), &data) {
                    Ok(()) => stored += 1,
                    Err(e) => break e,
                }
            };
            assert_eq!(error, FileError::Full, "round {round}");
            assert!(stored > 0 && v.writes().is_empty(), "round {round}");
            for n in 0..stored {
                v.remove(&format!("{folder}f{n}"), false).unwrap();
            }
        }
    }
}
