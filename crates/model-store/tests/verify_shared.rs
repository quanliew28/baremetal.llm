//! Models among the shared files: a file changed between listing and loading,
//! damaged files, and a file that is in use against every change.

mod support;

use backend_aarch64::Aarch64;
use file_share::both::Both;
use file_share::disk::{format, DiskVolume, RamDisk, MIN_DISK};
use file_share::ram::{Limits as RamLimits, RamVolume};
use file_share::{FileError, Owner, Volume};
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::Limits;
use model_store::shared::{self, VolumeStore};
use model_store::MemoryBudget;
use platform_api::{CpuFeatures, InlinePool};
use std::panic::{catch_unwind, AssertUnwindSafe};
use support::synthetic_model;

fn put(volume: &mut dyn Volume, path: &str, data: &[u8], replace: bool) -> Result<(), FileError> {
    let id = volume.create(path, Some(data.len() as u64), replace)?;
    volume.write_at(id, 0, data)?;
    volume.commit(id, None).map(drop)
}

fn both() -> Both {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "VERIFY").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    Both {
        memory: RamVolume::new(RamLimits::new(64 << 20)),
        disk: Some(owner),
    }
}

/// Every way the content at `m/a.gguf` can stop being what was listed.
#[test]
fn every_change_after_the_listing_is_seen() {
    type Change = (&'static str, fn(&mut Both, &str, &[u8]));
    let changes: [Change; 6] = [
        ("same bytes again", |v, p, d| put(v, p, d, true).unwrap()),
        ("other bytes, same size", |v, p, d| {
            let mut other = d.to_vec();
            *other.last_mut().unwrap() ^= 1;
            put(v, p, &other, true).unwrap();
        }),
        ("removed", |v, p, _| v.remove(p, false).unwrap()),
        ("removed and written", |v, p, d| {
            v.remove(p, false).unwrap();
            put(v, p, d, false).unwrap();
        }),
        ("its folder removed", |v, p, _| {
            v.remove(p.rsplit_once('/').unwrap().0, true).unwrap()
        }),
        ("shorter", |v, p, d| {
            put(v, p, &d[..d.len() - 1], true).unwrap()
        }),
    ];
    let model = synthetic_model();
    for root in ["", "USB disk/"] {
        for (what, change) in changes {
            let mut v = both();
            let path = format!("{root}m/a.gguf");
            v.mkdir(&format!("{root}m")).unwrap();
            put(&mut v, &path, &model, false).unwrap();
            let listed = shared::scan(&v).remove(0);
            assert!(listed.unchanged(&v));
            change(&mut v, &path, &model);
            assert!(!listed.unchanged(&v), "{root}{what}");
        }
    }
}

#[test]
fn another_file_moved_into_place_is_seen() {
    let model = synthetic_model();
    let mut other = model.clone();
    *other.last_mut().unwrap() ^= 1;
    let mut v = RamVolume::new(RamLimits::new(64 << 20));
    put(&mut v, "a.gguf", &model, false).unwrap();
    put(&mut v, "b", &other, false).unwrap();
    let listed = shared::scan(&v).remove(0);
    v.rename("b", "a.gguf", true).unwrap();
    assert!(!listed.unchanged(&v));
    // A folder of the same shape in the place of the old one.
    for dir in ["one", "two"] {
        v.mkdir(dir).unwrap();
        put(&mut v, &format!("{dir}/x.gguf"), &model, false).unwrap();
    }
    let listed = shared::scan(&v)
        .into_iter()
        .find(|m| m.name == "one/x.gguf")
        .unwrap();
    v.rename("one", "gone", false).unwrap();
    assert!(!listed.unchanged(&v));
    v.rename("two", "one", false).unwrap();
    assert!(!listed.unchanged(&v));
}

#[test]
fn what_a_computer_did_to_the_disk_is_seen() {
    let model = synthetic_model();
    let mut v = both();
    put(&mut v, "USB disk/a.gguf", &model, false).unwrap();
    let listed = shared::scan(&v).remove(0);
    let owner = v.disk.as_mut().unwrap();
    let medium = owner.export(false).unwrap();
    assert!(!listed.unchanged(&v));
    let mut pc = DiskVolume::mount(medium, false).map_err(|e| e.0).unwrap();
    let mut other = model.clone();
    *other.last_mut().unwrap() ^= 1;
    put(&mut pc, "a.gguf", &other, true).unwrap();
    let (medium, done) = pc.unmount();
    done.unwrap();
    v.disk
        .as_mut()
        .unwrap()
        .import(medium, true)
        .map_err(|e| e.0)
        .unwrap();
    assert!(!listed.unchanged(&v));
}

#[test]
fn a_pinned_file_stands_against_every_change() {
    let model = synthetic_model();
    let mut v = both();
    v.mkdir("d").unwrap();
    v.mkdir("d/e").unwrap();
    put(&mut v, "d/e/m.gguf", &model, false).unwrap();
    put(&mut v, "other", b"other", false).unwrap();
    // An upload over it that was begun before it came into use.
    let early = v.create("d/e/m.gguf", Some(3), true).unwrap();
    v.write_at(early, 0, b"new").unwrap();
    let pin = v.memory.pin("d/e/m.gguf").unwrap();
    let second = pin.clone();
    let held = |v: &mut Both| {
        let mut got = vec![0; model.len()];
        assert_eq!(v.read_at("d/e/m.gguf", 0, &mut got), Ok(model.len()));
        assert!(got == model && pin[..] == model[..]);
        assert!(v.stat("d/e/m.gguf").unwrap().busy);
    };
    assert_eq!(v.commit(early, None), Err(FileError::Busy));
    v.abort(early);
    held(&mut v);
    let busy = Err(FileError::Busy);
    assert_eq!(v.create("d/e/m.gguf", Some(1), true).map(drop), busy);
    assert_eq!(v.create("d/e/m.gguf", None, true).map(drop), busy);
    assert_eq!(v.remove("d/e/m.gguf", false), busy);
    assert_eq!(v.remove("d/e", true), busy);
    assert_eq!(v.remove("d", true), busy);
    assert_eq!(v.rename("d/e/m.gguf", "x", false), busy);
    assert_eq!(v.rename("d/e", "x", false), busy);
    assert_eq!(v.rename("d", "x", false), busy);
    assert_eq!(v.rename("other", "d/e/m.gguf", true), busy);
    assert_eq!(v.mkdir("d/e/m.gguf"), Err(FileError::Exists));
    assert!(v.rename("d/e/m.gguf", "USB disk/x", true).is_err());
    assert_eq!(v.memory.expire(0, 0) + v.memory.expire(1 << 40, 0), 0);
    held(&mut v);
    drop(second);
    held(&mut v);
    drop(pin);
    v.remove("d", true).unwrap();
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

fn damage(r: &mut Random, model: &[u8], header: usize) -> Vec<u8> {
    const NUMBERS: [u64; 14] = [
        0,
        1,
        2,
        3,
        7,
        31,
        255,
        65_536,
        0x7fff_ffff,
        0xffff_ffff,
        1 << 32,
        1 << 62,
        u64::MAX - 31,
        u64::MAX,
    ];
    let mut out = model.to_vec();
    for _ in 0..1 + r.below(3) {
        let at = r.below(header);
        match r.below(5) {
            0 => out[at] ^= 1 << r.below(8),
            1 => out[at] = [0, 1, 0x7f, 0xff][r.below(4)],
            kind @ (2 | 3) => {
                let n = NUMBERS[r.below(NUMBERS.len())].to_le_bytes();
                let len = if kind == 2 { 4 } else { 8 };
                out[at..at + len].copy_from_slice(&n[..len]);
            }
            _ => {
                let from = r.below(header);
                let len = 1 + r.below(64);
                let piece = model[from..from + len].to_vec();
                out[at..at + len].copy_from_slice(&piece);
            }
        }
    }
    out
}

/// What the phone does from the listing to the first token.
fn open(bytes: &[u8]) {
    let mut v = RamVolume::new(RamLimits::new(64 << 20));
    put(&mut v, "m.gguf", bytes, false).unwrap();
    let m = shared::scan(&v).remove(0);
    let Ok(info) = shared::inspect(&mut VolumeStore(&mut v), &m) else {
        return;
    };
    if shared::refusal(&info).is_some() {
        return;
    }
    let budget = MemoryBudget::new(64 << 20, 0);
    let Ok(copy) = shared::load_copy(&mut VolumeStore(&mut v), &m, budget) else {
        return;
    };
    let views: Vec<&[u8]> = copy.shards().iter().map(|s| s.bytes()).collect();
    let _ = shared::identify(&mut VolumeStore(&mut v), &m, &views);
    let Ok(gguf) = copy.parse_gguf(&Limits::default()) else {
        return;
    };
    let Ok(model) = Model::load(&gguf) else {
        return;
    };
    let options = SessionOptions {
        kv_type: KvType::F32,
        context_len: 16,
        max_bytes: 16 << 20,
    };
    let Ok(mut session) = Session::new(&model, options) else {
        return;
    };
    let backend = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let _ = session.prefill(&[1, 2, 3], &backend, &InlinePool, &mut NoHook);
}

fn panics(bytes: &[u8]) -> bool {
    catch_unwind(AssertUnwindSafe(|| open(bytes))).is_err()
}

#[test]
fn a_file_cut_anywhere_is_refused_without_a_panic() {
    let model = synthetic_model();
    open(&model);
    let cut: Vec<usize> = (0..model.len()).filter(|&n| panics(&model[..n])).collect();
    assert!(cut.is_empty(), "panics when cut at {cut:?}");
}

#[test]
fn damaged_headers_never_panic() {
    let model = synthetic_model();
    // Up to the first tensor's data.
    let header = support::align_up(
        model
            .windows(20)
            .rposition(|w| w.ends_with(b"ffn_down.weight"))
            .unwrap()
            + 64,
        32,
    );
    let mut r = Random(0x1234_5678_9abc_def1);
    for n in 0..60_000 {
        let damaged = damage(&mut r, &model, header);
        assert!(!panics(&damaged), "mutation {n} panics");
    }
}
