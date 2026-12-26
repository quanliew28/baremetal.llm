extern crate std;

use super::*;
use crate::disk::tests::{get, populate, put, Sparse};
use crate::Ownership::*;
use alloc::vec;

fn online(disk: &Sparse) -> Owner {
    let mut o = Owner::new();
    assert_eq!(o.attach(disk.medium()).map_err(|e| e.0), Ok(LocalReadWrite));
    o
}

/// Exported and come back, after `damage` was done to it outside.
fn after(damage: impl FnOnce(&Sparse), clean: bool) -> (Owner, Sparse) {
    let disk = Sparse::formatted(40 << 20);
    let mut o = online(&disk);
    populate(&mut o);
    let medium = o.export(false).unwrap();
    damage(&disk);
    o.import(medium, clean).map_err(|e| e.0).unwrap();
    (o, disk)
}

fn refuses_changes(o: &mut Owner, why: FileError) {
    assert_eq!(o.create("x", Some(1), true), Err(why));
    assert_eq!(o.mkdir("x"), Err(why));
    assert_eq!(o.remove("README.TXT", false), Err(why));
    assert_eq!(o.rename("README.TXT", "y", false), Err(why));
}

#[test]
fn the_volumes_can_live_in_a_kernel_static() {
    fn send<T: Send>() {}
    send::<Owner>();
    send::<crate::ram::RamVolume>();
    send::<crate::ram::Pin>();
}

#[test]
fn offline_has_nothing() {
    let mut o = Owner::new();
    assert_eq!(o.state(), Offline);
    assert_eq!(o.info().ownership, Offline);
    refuses_changes(&mut o, FileError::Io);
    assert_eq!(o.stat(""), Err(FileError::Io));
    assert_eq!(o.export(true).map(drop), Err(FileError::Busy));
    assert_eq!(o.prepare_export(), Err(FileError::Busy));
    assert_eq!(o.accept(), Err(FileError::Busy));
    assert_eq!(o.reformat("x"), Err(FileError::Busy));
    assert_eq!(o.detach().map(drop), Err(FileError::Busy));
    let disk = Sparse::formatted(40 << 20);
    let refused = o.import(disk.medium(), true).map_err(|e| e.0);
    assert_eq!(refused, Err(FileError::Busy));
    assert_eq!(o.expire(0, 0), 0);
    assert_eq!(o.state(), Offline);
}

#[test]
fn local_to_host_and_back() {
    let disk = Sparse::formatted(40 << 20);
    let mut o = online(&disk);
    let files = populate(&mut o);
    assert_eq!(
        o.attach(disk.medium()).map_err(|e| e.0),
        Err(FileError::Busy)
    );
    assert_eq!(
        o.import(disk.medium(), true).map_err(|e| e.0),
        Err(FileError::Busy)
    );
    assert_eq!(o.accept(), Err(FileError::Busy));

    let open = o.create("half", Some(4), false).unwrap();
    assert_eq!(o.export(false).map(drop), Err(FileError::Busy));
    assert_eq!(o.state(), LocalReadWrite);
    assert_eq!(o.detach().map(drop), Err(FileError::Busy));
    assert_eq!(o.reformat("x"), Err(FileError::Busy));

    o.prepare_export().unwrap();
    assert_eq!(o.state(), ExportPreparing);
    refuses_changes(&mut o, FileError::Busy);
    assert_eq!(o.info().free, 0);
    // The transfer under way may still finish, and reading goes on.
    o.write_at(open, 0, b"done").unwrap();
    o.commit(open, None).unwrap();
    assert_eq!(get(&mut o, "half"), b"done");
    o.cancel_export();
    assert_eq!(o.state(), LocalReadWrite);
    o.cancel_export();

    let cut = o.create("cut", Some(4), false).unwrap();
    let medium = o.export(true).unwrap();
    assert_eq!(o.state(), HostOwned);
    assert_eq!(o.info().ownership, HostOwned);
    refuses_changes(&mut o, FileError::Busy);
    assert_eq!(o.stat(""), Err(FileError::Busy));
    assert_eq!(o.list("", None, 1), Err(FileError::Busy));
    assert_eq!(o.read_at("half", 0, &mut [0]), Err(FileError::Busy));
    assert_eq!(o.write_at(cut, 0, b"x"), Err(FileError::Busy));
    assert_eq!(o.sync(), Err(FileError::Busy));
    assert_eq!(o.writes(), []);
    assert_eq!(o.export(true).map(drop), Err(FileError::Busy));
    assert_eq!(o.detach().map(drop), Err(FileError::Busy));
    assert_eq!(o.reformat("x"), Err(FileError::Busy));
    assert_eq!(
        o.attach(disk.medium()).map_err(|e| e.0),
        Err(FileError::Busy)
    );
    o.cancel_export();
    assert_eq!(o.state(), HostOwned);

    assert_eq!(o.import(medium, true).map_err(|e| e.0), Ok(LocalReadWrite));
    assert_eq!(o.reason(), None);
    assert_eq!(o.stat("cut"), Err(FileError::NotFound));
    for (path, data) in &files {
        assert_eq!(&get(&mut o, path), data);
    }
    o.detach().unwrap();
    assert_eq!(o.state(), Offline);
}

#[test]
fn an_unclean_return_waits_for_a_person() {
    let (mut o, disk) = after(|_| {}, false);
    assert_eq!(o.state(), RecoveryRequired);
    assert!(o.reason().is_some());
    refuses_changes(&mut o, FileError::ReadOnly);
    assert_eq!(o.prepare_export(), Err(FileError::ReadOnly));
    assert_eq!(o.export(true).map(drop), Err(FileError::ReadOnly));
    assert_eq!(get(&mut o, "models/small/x.gguf").len(), 70_000);

    // A label that will not do changes nothing, however often it is asked.
    assert_eq!(o.reformat("a.b"), Err(FileError::BadPath));
    assert_eq!(o.state(), RecoveryRequired);

    let before = disk.data.lock().unwrap().clone();
    o.accept().unwrap();
    assert_eq!(o.state(), LocalReadOnly);
    assert_eq!(o.accept(), Err(FileError::Busy));
    refuses_changes(&mut o, FileError::ReadOnly);
    assert_eq!(o.export(true).map(drop), Err(FileError::ReadOnly));
    assert_eq!(*disk.data.lock().unwrap(), before);

    o.reformat("NEW").unwrap();
    assert_eq!(o.state(), LocalReadWrite);
    assert_eq!(o.list("", None, 9), Ok(vec![]));
    put(&mut o, "x", b"1").unwrap();
}

/// Each damage a check must notice, and that noticing writes nothing.
#[test]
fn damage_is_noticed_and_never_written_over() {
    type Damage = fn(&Sparse);
    let root_entry = |d: &Sparse| d.layout().2 + 32;
    let cases: [(&str, Damage); 11] = [
        ("dirty bit", |d| d.set_fat(1, 0x07ff_ffff)),
        ("error bit", |d| d.set_fat(1, 0x0bff_ffff)),
        ("dirty byte", |d| d.patch(65, &[1])),
        ("FATs differ", |d| {
            let (_, second, ..) = d.layout();
            d.patch(second + 4000, &[1]);
        }),
        ("lost cluster", |d| d.set_fat(60_000, 0x0fff_ffff)),
        ("loop", |d| d.set_fat(2, 2)),
        ("out of range", |d| d.set_fat(2, 0x0fff_0000)),
        ("backup boot", |d| {
            let mut boot = d.block(6);
            boot[44] = 9;
            d.patch(6 * 512, &boot);
        }),
        ("boot sector", |d| d.patch(510, &[0])),
        ("total size", |d| d.patch(32, &u32::MAX.to_le_bytes())),
        ("dot dot", |d| {
            // `populate`'s first directory is at cluster 3; its `..` entry.
            let (_, _, data, cluster) = d.layout();
            d.patch(data + cluster + 32 + 26, &[7]);
        }),
    ];
    for (name, damage) in cases {
        let mut kept = None;
        let (mut o, disk) = after(
            |d| {
                damage(d);
                kept = Some(d.data.lock().unwrap().clone());
            },
            true,
        );
        assert_eq!(o.state(), RecoveryRequired, "{name}");
        assert_eq!(o.create("x", None, true).ok(), None, "{name}");
        let _ = o.list("", None, 100);
        assert_eq!(Some(&*disk.data.lock().unwrap()), kept.as_ref(), "{name}");
    }
    // A size that its chain cannot hold.
    let (o, _) = after(
        |d| {
            let at = root_entry(d);
            for slot in 0..8 {
                let at = at + slot * 32;
                let block = d.block(at / 512);
                let attr = block[(at % 512) as usize + 11];
                if attr == 0x20 {
                    d.patch(at + 28, &1_000_000u32.to_le_bytes());
                }
            }
        },
        true,
    );
    assert_eq!(o.state(), RecoveryRequired);
}

#[test]
fn a_person_can_send_a_suspect_disk_back_to_the_computer() {
    let disk = Sparse::formatted(40 << 20);
    let mut o = Owner::new();
    let refused = |o: &mut Owner| o.export_for_repair().map(drop);
    assert_eq!(refused(&mut o), Err(FileError::Busy));
    let mut o = online(&disk);
    assert_eq!(refused(&mut o), Err(FileError::Busy));
    o.prepare_export().unwrap();
    assert_eq!(refused(&mut o), Err(FileError::Busy));
    o.cancel_export();
    let medium = o.export(false).unwrap();
    assert_eq!(refused(&mut o), Err(FileError::Busy));

    // Dirty: recovery required, out for repair, repaired there, and back.
    disk.set_fat(1, 0x07ff_ffff);
    assert_eq!(
        o.import(medium, true).map_err(|e| e.0),
        Ok(RecoveryRequired)
    );
    let medium = o.export_for_repair().unwrap();
    assert_eq!(o.state(), HostOwned);
    assert_eq!(o.reason(), None);
    refuses_changes(&mut o, FileError::Busy);
    disk.set_fat(1, 0x0fff_ffff);
    assert_eq!(o.import(medium, true).map_err(|e| e.0), Ok(LocalReadWrite));

    // From read-only too, and a disk that would not mount at all.
    let medium = o.export(false).unwrap();
    o.import(medium, false).map_err(|e| e.0).unwrap();
    o.accept().unwrap();
    let medium = o.export_for_repair().unwrap();
    let boot = disk.block(0);
    disk.patch(0, &[0; 512]);
    assert_eq!(
        o.import(medium, true).map_err(|e| e.0),
        Ok(RecoveryRequired)
    );
    assert_eq!(o.stat(""), Err(FileError::Corrupt));
    let medium = o.export_for_repair().unwrap();
    disk.patch(0, &boot);
    assert_eq!(o.import(medium, true).map_err(|e| e.0), Ok(LocalReadWrite));
}

#[test]
fn a_disk_that_will_not_mount_can_only_be_reformatted() {
    let (mut o, _) = after(|d| d.patch(0, &[0; 512]), true);
    assert_eq!(o.state(), RecoveryRequired);
    assert_eq!(o.stat(""), Err(FileError::Corrupt));
    assert_eq!(o.mkdir("x"), Err(FileError::Corrupt));
    assert_eq!(o.accept(), Err(FileError::Corrupt));
    o.reformat("").unwrap();
    assert_eq!(o.state(), LocalReadWrite);

    let (mut o, _) = after(|d| d.patch(0, &[0; 512]), true);
    o.detach().unwrap();
    assert_eq!(o.state(), Offline);
}

struct Random(u64);

impl Random {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn random_damage_never_panics_and_is_never_written_over() {
    let disk = Sparse::formatted(40 << 20);
    let mut o = online(&disk);
    let files = populate(&mut o);
    drop(o.detach().unwrap());
    let good = disk.data.lock().unwrap().clone();
    let (fat, second, data, _) = disk.layout();
    let mut r = Random(0x2545_F491_4F6C_DD1D);
    let (mut refused, rounds) = (0, 400);
    for round in 0..rounds {
        *disk.data.lock().unwrap() = good.clone();
        for _ in 0..1 + r.next(6) {
            // Mostly where it matters: boot sector, FAT starts, directories.
            let both = r.next(2) == 0;
            let at = match r.next(4) {
                0 => r.next(96),
                1 => fat + r.next(2048),
                _ => data + r.next(8192),
            };
            let value = match r.next(3) {
                0 => r.next(1 << 32) as u32,
                1 => r.next(400) as u32,
                _ => disk.u32(at & !3) ^ (1 << r.next(32)),
            };
            let bytes = &value.to_le_bytes()[..1 + r.next(4) as usize];
            disk.patch(at, bytes);
            if both && (fat..fat + 2048).contains(&at) {
                disk.patch(at - fat + second, bytes);
            }
        }
        let damaged = disk.data.lock().unwrap().clone();
        let mut o = Owner::new();
        let state = o.attach(disk.medium()).map_err(|e| e.0).unwrap();
        // Reading must not panic either way.
        let mut dirs = vec![alloc::string::String::new()];
        let mut seen = 0;
        while let Some(dir) = dirs.pop() {
            for e in o.list(&dir, None, 200).unwrap_or_default() {
                let path = if dir.is_empty() {
                    e.name
                } else {
                    alloc::format!("{dir}/{}", e.name)
                };
                seen += 1;
                if e.directory && seen < 200 && path.len() < 100 {
                    dirs.push(path);
                } else {
                    let _ = o.read_at(&path, 0, &mut [0; 5000]);
                }
            }
        }
        let _ = o.info();
        if state == RecoveryRequired {
            refused += 1;
            assert_eq!(o.create("x", None, true).ok(), None, "round {round}");
            assert_eq!(*disk.data.lock().unwrap(), damaged, "round {round}");
        } else {
            // What passes the check can be used and passes it again.
            if put(&mut o, "after.bin", &[1; 3000]).is_ok() {
                let mut medium = o.detach().unwrap();
                assert_eq!(check(&mut *medium), Ok(()), "round {round}");
            }
        }
    }
    assert!(
        refused > rounds / 4 && refused < rounds,
        "{refused} of {files:?}",
        files = files.len()
    );
}
