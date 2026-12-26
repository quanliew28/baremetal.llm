//! Models in the shared files: the catalogue over a `Volume`, the checks
//! before memory is taken, the choice of how to load, and that both ways give
//! the same tokens.

mod support;

use backend_aarch64::Aarch64;
use file_share::both::Both;
use file_share::disk::{format, RamDisk, MIN_DISK};
use file_share::ram::{Limits as RamLimits, Pin, RamVolume};
use file_share::{FileError, Owner, Volume};
use inference_core::{repack_q4_0x4, repack_q8_0x4, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use model_store::shared::{self, Facts, LoadMode, SharedModel, VolumeStore};
use model_store::{Integrity, MemoryBudget, ModelError};
use platform_api::{CpuFeatures, InlinePool};
use std::path::PathBuf;
use support::{split_gguf_bytes, synthetic_model};

fn ram() -> RamVolume {
    RamVolume::new(RamLimits::new(1 << 30))
}

fn put(volume: &mut dyn Volume, path: &str, data: &[u8]) {
    let id = volume.create(path, Some(data.len() as u64), false).unwrap();
    for (i, piece) in data.chunks(1 << 16).enumerate() {
        volume.write_at(id, (i << 16) as u64, piece).unwrap();
    }
    volume.commit(id, None).unwrap();
}

fn names(models: &[SharedModel]) -> Vec<&str> {
    models.iter().map(|m| m.name.as_str()).collect()
}

fn inspect(volume: &mut dyn Volume, model: &SharedModel) -> Result<(), ModelError> {
    shared::inspect(&mut VolumeStore(volume), model).map(drop)
}

#[test]
fn gguf_files_at_any_depth_and_on_the_usb_disk_are_listed() {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    let mut both = Both {
        memory: ram(),
        disk: Some(owner),
    };
    for dir in ["My models", "My models/deep"] {
        both.mkdir(dir).unwrap();
    }
    let model = synthetic_model();
    for path in [
        "b.GGUF",
        "My models/deep/a b (1).gguf",
        "USB disk/q.gguf",
        "._b.gguf",
        "notes.txt",
        ".gguf",
    ] {
        put(&mut both, path, &model);
    }
    // A file that is still being written is not there.
    let half = both.create("half.gguf", Some(100), false).unwrap();
    both.write_at(half, 0, b"GGUF").unwrap();

    let found = shared::scan(&both);
    assert_eq!(
        names(&found),
        ["My models/deep/a b (1).gguf", "USB disk/q.gguf", "b.GGUF"]
    );
    for m in &found {
        assert!(m.unchanged(&both));
        inspect(&mut both, m).unwrap();
    }

    // The computer has the disk: its files are not there.
    let medium = both.disk.as_mut().unwrap().export(true).unwrap();
    assert_eq!(shared::scan(&both).len(), 2);
    both.disk
        .as_mut()
        .unwrap()
        .import(medium, true)
        .map_err(|e| e.0)
        .unwrap();

    // A replaced file is another version, so it is listed and inspected anew.
    let id = both.create("b.GGUF", Some(3), true).unwrap();
    both.write_at(id, 0, b"abc").unwrap();
    both.commit(id, None).unwrap();
    let b = found.iter().find(|m| m.name == "b.GGUF").unwrap();
    assert!(!b.unchanged(&both));
}

#[test]
fn the_scan_is_bounded_in_depth_and_number() {
    let mut v = ram();
    let mut dir = String::new();
    for level in 0..=shared::SCAN_DEPTH {
        dir.push_str(if level == 0 { "d" } else { "/d" });
        v.mkdir(&dir).unwrap();
        put(&mut v, &format!("{dir}/m.gguf"), b"x");
    }
    // The last directory is one level too deep.
    assert_eq!(shared::scan(&v).len(), shared::SCAN_DEPTH);

    let mut v = ram();
    for i in 0..shared::SCAN_MODELS + 20 {
        put(&mut v, &format!("m{i:03}.gguf"), b"x");
    }
    let found = shared::scan(&v);
    assert_eq!(found.len(), shared::SCAN_MODELS);
    assert_eq!(found[0].name, "m000.gguf");
}

#[test]
fn shards_are_one_model_and_a_missing_one_is_said() {
    let model = synthetic_model();
    let parts = split_gguf_bytes(&model, 2);
    let mut v = ram();
    v.mkdir("s").unwrap();
    for (i, part) in parts.iter().enumerate() {
        put(&mut v, &format!("s/m-{:05}-of-00002.gguf", i + 1), part);
    }
    put(&mut v, "lone-00002-of-00002.gguf", &parts[1]);
    let found = shared::scan(&v);
    assert_eq!(names(&found), ["lone", "s/m"]);
    assert_eq!(found[0].split_error, Some("missing_shard"));
    assert_eq!(
        inspect(&mut v, &found[0]),
        Err(ModelError::Split("missing_shard"))
    );
    assert_eq!(found[1].files.len(), 2);
    assert_eq!(
        found[1].size(),
        parts.iter().map(|p| p.len() as u64).sum::<u64>()
    );
    inspect(&mut v, &found[1]).unwrap();

    // A second shard cut short is found before anything is loaded.
    let short = &parts[1][..parts[1].len() - 40];
    let mut v = ram();
    put(&mut v, "m-00001-of-00002.gguf", &parts[0]);
    put(&mut v, "m-00002-of-00002.gguf", short);
    let found = shared::scan(&v);
    assert!(inspect(&mut v, &found[0]).is_err());
}

fn only(data: &[u8]) -> (RamVolume, SharedModel) {
    let mut v = ram();
    put(&mut v, "m.gguf", data);
    let model = shared::scan(&v).remove(0);
    (v, model)
}

#[test]
fn a_damaged_or_truncated_header_is_an_error() {
    let good = synthetic_model();
    let (mut v, m) = only(&good);
    inspect(&mut v, &m).unwrap();
    // Every length short of the last tensor's end. The file ends with less
    // than 32 bytes of padding, which may be cut.
    for len in 0..good.len() - 32 {
        let (mut v, m) = only(&good[..len]);
        assert!(inspect(&mut v, &m).is_err(), "cut at {len}");
    }
    // One byte changed, anywhere in the header: an answer, never a panic.
    for at in 0..600 {
        for bits in [0x01, 0x80, 0xff] {
            let mut bad = good.clone();
            bad[at] ^= bits;
            let (mut v, m) = only(&bad);
            let _ = inspect(&mut v, &m);
        }
    }
}

#[test]
fn random_header_bytes_are_an_error() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for round in 0..3000 {
        let mut data = b"GGUF\x03\0\0\0".to_vec();
        // Half of the rounds with believable counts, to get past them.
        if round % 2 == 0 {
            data.extend_from_slice(&(next() % 5).to_le_bytes());
            data.extend_from_slice(&(next() % 5).to_le_bytes());
        }
        for _ in 0..next() % 64 {
            data.extend_from_slice(&next().to_le_bytes());
        }
        let (mut v, m) = only(&data);
        let _ = inspect(&mut v, &m);
    }
}

#[test]
fn what_the_engine_cannot_run_is_said_from_the_header() {
    let good = synthetic_model();
    let (mut v, m) = only(&good);
    let info = shared::inspect(&mut VolumeStore(&mut v), &m).unwrap();
    assert_eq!(shared::refusal(&info), None);

    let mut other = info.clone();
    other.tokenizer = Some("bert".into());
    assert_eq!(
        shared::refusal(&other).unwrap(),
        "This phone cannot read a bert tokenizer."
    );

    // "llama" -> "mamba", the same length.
    let mut data = good.clone();
    let at = data.windows(5).position(|w| w == b"llama").unwrap();
    data[at..at + 5].copy_from_slice(b"mamba");
    let (mut v, m) = only(&data);
    let info = shared::inspect(&mut VolumeStore(&mut v), &m).unwrap();
    let said = shared::refusal(&info).unwrap();
    assert!(said.contains("cannot run a mamba model"), "{said}");
}

#[test]
fn a_repacked_copy_else_in_place_else_a_refusal() {
    let fits = Facts {
        total: 1000,
        file_bytes: 700,
        largest_file: 700,
        free: 1000,
        largest_block: 731,
        in_memory: true,
        repacks: true,
    };
    let mode = |f: Facts| shared::choose(&f).map(|c| c.mode);
    assert_eq!(mode(fits), Ok(LoadMode::Copy));
    // No block for the copy, then not enough free bytes for it.
    for short in [
        Facts {
            largest_block: 730,
            ..fits
        },
        Facts { free: 999, ..fits },
    ] {
        assert_eq!(mode(short), Ok(LoadMode::InPlace));
    }
    // Where it lies it needs no weights of its own.
    assert_eq!(mode(Facts { free: 300, ..fits }), Ok(LoadMode::InPlace));
    assert_eq!(
        mode(Facts {
            repacks: false,
            ..fits
        }),
        Ok(LoadMode::InPlace)
    );
    let refused = shared::choose(&Facts { free: 299, ..fits }).unwrap_err();
    assert_eq!(
        refused,
        "A copy needs 1000 bytes with a block of 700, or 300 where it lies; 299 are free and the largest block is 731."
    );
    // The USB disk's files are not in one piece.
    let disk = Facts {
        in_memory: false,
        ..fits
    };
    assert_eq!(mode(disk), Ok(LoadMode::Copy));
    assert_eq!(
        mode(Facts {
            repacks: false,
            ..disk
        }),
        Ok(LoadMode::Copy)
    );
    assert!(mode(Facts { free: 999, ..disk }).is_err());
    // What is tried when the first way runs out of memory after all.
    let other = |f: Facts, m| f.other(m).map(|c| c.mode);
    assert_eq!(other(fits, LoadMode::Copy), Some(LoadMode::InPlace));
    assert_eq!(other(fits, LoadMode::InPlace), Some(LoadMode::Copy));
    assert_eq!(other(disk, LoadMode::Copy), None);
}

#[test]
fn a_sidecar_is_checked_and_the_copy_is_the_file() {
    let data = synthetic_model();
    let mut v = ram();
    v.mkdir("my models").unwrap();
    put(&mut v, "my models/a model.gguf", &data);
    let m = shared::scan(&v).remove(0);
    let budget = MemoryBudget::new(1 << 30, 0);
    let copy = shared::load_copy(&mut VolumeStore(&mut v), &m, budget).unwrap();
    assert_eq!(copy.shards()[0].bytes(), &data[..]);
    let check = |v: &mut RamVolume| shared::identify(&mut VolumeStore(v), &m, &[&data]);
    let (identity, integrity) = check(&mut v).unwrap();
    assert!(matches!(integrity, Integrity::Unverified { .. }));

    put(
        &mut v,
        "my models/a model.gguf.sha256",
        identity.as_str().as_bytes(),
    );
    let m2 = shared::scan(&v).remove(0);
    assert!(matches!(
        check(&mut v).unwrap().1,
        Integrity::Verified { .. }
    ));
    assert!(matches!(
        shared::verify(&mut VolumeStore(&mut v), &m2).unwrap().1,
        Integrity::Verified { .. }
    ));
    let other = [b'0'; 64];
    v.remove("my models/a model.gguf.sha256", false).unwrap();
    put(&mut v, "my models/a model.gguf.sha256", &other);
    assert!(matches!(
        check(&mut v),
        Err(ModelError::ChecksumMismatch { .. })
    ));
    assert!(matches!(
        shared::verify(&mut VolumeStore(&mut v), &m2).unwrap().1,
        Integrity::Mismatch { .. }
    ));
    let none = MemoryBudget::new(data.len() as u64 - 1, 0);
    assert!(matches!(
        shared::load_copy(&mut VolumeStore(&mut v), &m, none),
        Err(ModelError::OutOfBudget { .. })
    ));
}

/// The tokens of a greedy reply, on the backend the phone uses.
fn greedy(model: &Model<'_>) -> Vec<u32> {
    let backend = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let pool = InlinePool;
    let options = SessionOptions {
        kv_type: inference_core::KvType::F32,
        context_len: 64,
        max_bytes: u64::MAX,
    };
    let mut s = Session::new(model, options).unwrap();
    let prompt = [1u32, 450, 4996, 17, 1701, 432, 7, 9];
    s.prefill(&prompt, &backend, &pool, &mut NoHook).unwrap();
    let mut out = Vec::new();
    for _ in 0..32 {
        let next = s
            .logits()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        out.push(next);
        s.decode(next, &backend, &pool, &mut NoHook).unwrap();
    }
    out
}

fn same_tokens(file: &str) {
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(file);
    let Ok(data) = std::fs::read(&path) else {
        assert!(
            std::env::var_os("BMLLM_REQUIRE_MODELS").is_none(),
            "{file} missing and BMLLM_REQUIRE_MODELS is set"
        );
        println!("skipping: {file} missing");
        return;
    };
    let mut v = ram();
    put(&mut v, file, &data);
    drop(data);
    let m = shared::scan(&v).remove(0);
    let info = shared::inspect(&mut VolumeStore(&mut v), &m).unwrap();
    assert_eq!(shared::refusal(&info), None);

    let pin: Pin = v.pin(m.path()).unwrap();
    // In use as a model: nothing may change it.
    assert_eq!(v.remove(file, false), Err(FileError::Busy));
    assert_eq!(v.rename(file, "x.gguf", false), Err(FileError::Busy));
    assert_eq!(v.create(file, None, true), Err(FileError::Busy));
    let in_place = {
        let gguf = Gguf::parse(&pin, &Limits::default()).unwrap();
        greedy(&Model::load(&gguf).unwrap())
    };

    let budget = MemoryBudget::new(1 << 31, 0);
    let mut copy = shared::load_copy(&mut VolumeStore(&mut v), &m, budget).unwrap();
    let mut views: Vec<&mut [u8]> = copy
        .shards_mut()
        .iter_mut()
        .map(|s| s.bytes_mut())
        .collect();
    let limits = Limits::default();
    let q4 = repack_q4_0x4(&mut views, &limits, &mut || true).unwrap();
    let q8 = repack_q8_0x4(&mut views, &limits, &mut || true).unwrap();
    assert!(q4.tensors() + q8.tensors() > 0, "{file}: nothing repacked");
    let gguf = copy.parse_gguf(&limits).unwrap();
    let mut model = Model::load(&gguf).unwrap();
    model.adopt_q4_0x4(&q4).unwrap();
    model.adopt_q8_0x4(&q8).unwrap();
    let copied = greedy(&model);
    assert_eq!(in_place, copied, "{file}");

    drop(pin);
    v.remove(file, false).unwrap();
}

#[test]
fn smollm2_in_place_gives_the_tokens_of_a_copy() {
    same_tokens("smollm2-135m-instruct-q4_0.gguf");
}

#[test]
fn stories15m_in_place_gives_the_tokens_of_a_copy() {
    same_tokens("stories15M-q8_0.gguf");
}

#[test]
fn verifying_in_pieces_gives_the_digest_of_the_whole_and_may_be_given_up() {
    let mut volume = ram();
    let data = synthetic_model();
    put(&mut volume, "m.gguf", &data);
    let model = shared::scan(&volume).remove(0);
    let whole = shared::verify(&mut VolumeStore(&mut volume), &model).unwrap();

    let mut work = shared::Verifying::new(model.clone()).unwrap();
    let mut before = 0;
    let done = loop {
        let step = work.step(&mut VolumeStore(&mut volume), 1).unwrap();
        if let Some(done) = step {
            break done;
        }
        let (done, total) = work.progress();
        // One piece a step, never back.
        assert!(done > before && done - before <= 64 << 10, "{done}");
        assert_eq!(total, data.len() as u64);
        before = done;
    };
    assert_eq!(done, whole);

    // Given up half way: nothing holds the file.
    let mut work = shared::Verifying::new(model).unwrap();
    work.step(&mut VolumeStore(&mut volume), 1).unwrap();
    drop(work);
    volume.remove("m.gguf", false).unwrap();
}
