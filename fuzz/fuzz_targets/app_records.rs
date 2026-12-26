//! The records of the apps as read from a store: manifests, versions, states,
//! trusted tests, health, experiment records and experience. A real store is
//! made once; each input changes some of its records, with length and checksum
//! made to fit unless the input says otherwise, and then everything reads it.
#![no_main]
use std::collections::BTreeMap;
use std::sync::OnceLock;

use app_host::evolve::{reconcile, Evolution, Policy, Records, Script};
use app_host::experience::{Experience, Query};
use app_host::manager::{Config, Manager};
use app_host::model::{AppId, Origin};
use app_host::score::Objective;
use app_host::store::AppStore;
use app_host::trial::TrustedTest;
use applang::builtins::HostCall;
use applang::program::Use;
use applang::vm::{Host, Limits};
use applang::Value;
use libfuzzer_sys::fuzz_target;
use persist::codec::crc32;
use persist::testing::MemStore;
use persist::SlotStore;
use storage_api::FileStore;

const SLOW: &str = r#"app "Slow"
uses storage

state total = 0
state seen = [1, {"a": "b"}]
state note = ""

view:
    text(str(total))
    button("Add", add)
    input(note)

on answer(text):
    note = text

on fetched(text):
    note = text

on add():
    for i in range(20):
        total += weight()

fn weight():
    s = 0
    for i in range(20):
        s += i
    return s

test "adds":
    tap("Add")
    expect(total == 3800)
"#;

const DIRS: [&str; 6] = [
    "apps",
    "apps/slow",
    "trusted",
    "health",
    "evolve",
    "experience",
];

struct Quiet;

impl Host for Quiet {
    fn call(&mut self, _: HostCall, _: &[Value]) -> Result<Value, String> {
        Ok(Value::Int(0))
    }
}

fn config() -> Config {
    Config {
        limits: Limits {
            fuel: 20_000,
            memory: 64 << 10,
            ..Limits::default()
        },
        ..Config::default()
    }
}

fn id() -> AppId {
    AppId::new("slow").expect("an id")
}

/// The records of a store in use, by path, without the slot framing.
fn base() -> &'static [(String, Vec<u8>)] {
    static BASE: OnceLock<Vec<(String, Vec<u8>)>> = OnceLock::new();
    BASE.get_or_init(|| {
        let mut files = MemStore::default();
        {
            let mut m = Manager::start(&mut files, config()).expect("start");
            m.set_time(Some(1));
            let id = m
                .install(SLOW, Origin::Fixture, "seed", &[Use::Storage])
                .expect("install")
                .id;
            let test = TrustedTest::parse(
                "adds",
                "tap Add\ntick 1\nenter note \"hi\"\nclock 1.5\nanswer a\nfetched b\n\
                 expect state total 3800\nexpect text 3800\nexpect button Add\nexpect no-trap",
            )
            .expect("steps");
            m.save_trusted(&id, vec![test]).expect("trusted");
            m.open(&id).expect("open");
            for turn in 0..4u64 {
                m.turn(turn * 100_000_000, 1 << 20, &mut Quiet);
            }
            m.tap("Add");
            m.turn(500_000_000, 1 << 20, &mut Quiet);
            m.save_all();
            let fast = SLOW.replace(
                "    for i in range(20):\n        total += weight()",
                "    w = weight()\n    for i in range(20):\n        total += w",
            );
            let mut e = Evolution::new(id.clone(), Objective::Instructions, Policy::AutoPromote);
            e.start(true);
            let mut p = Script::of([fast]);
            for turn in 0..30 {
                e.step(&mut m, &mut p, turn);
            }
        }
        let mut out = BTreeMap::new();
        for dir in DIRS {
            for entry in files.list(dir).unwrap_or_default() {
                if entry.is_dir {
                    continue;
                }
                let name = entry.name.trim_end_matches(".g0").trim_end_matches(".g1");
                let path = format!("{dir}/{name}");
                let record = SlotStore::new(&mut files).read_all(&path).expect("record");
                out.insert(path, record);
            }
        }
        for kind in [
            "apps/slow/m",
            "apps/slow/v2",
            "apps/slow/d2",
            "trusted/slow",
            "health/slow",
            "evolve/e1",
            "experience/log",
        ] {
            assert!(out.contains_key(kind), "no {kind} in {:?}", out.keys());
        }
        for (path, record) in &out {
            let mut again = record.clone();
            seal(path, &mut again);
            assert_eq!(*record, again, "{path} is sealed as the crate does it");
        }
        out.into_iter().collect()
    })
}

/// Length and checksum of the header the file at `path` has: of the apps'
/// records, or of the experiments' and the experience.
fn seal(path: &str, record: &mut [u8]) {
    let short = path.starts_with("evolve") || path.starts_with("experience");
    let (length, crc, header) = if short { (6, 10, 14) } else { (7, 11, 15) };
    if record.len() < header {
        return;
    }
    let size = ((record.len() - header) as u32).to_le_bytes();
    record[length..length + 4].copy_from_slice(&size);
    let mut covered = record[..crc].to_vec();
    covered.extend_from_slice(&record[header..]);
    let sum = crc32(&covered).to_le_bytes();
    record[crc..header].copy_from_slice(&sum);
}

/// One change: which file, how, where, and the bytes of it.
fn apply(files: &mut [(String, Vec<u8>)], input: &mut &[u8]) -> bool {
    let [file, how, low, high, length, rest @ ..] = *input else {
        return false;
    };
    let (bytes, rest) = rest.split_at(usize::from(*length).min(rest.len()));
    *input = rest;
    let n = files.len();
    let (path, record) = &mut files[usize::from(*file) % n];
    let at = usize::from(u16::from_le_bytes([*low, *high])) % (record.len() + 1);
    match how % 5 {
        0 => {
            for (to, from) in record.iter_mut().skip(at).zip(bytes) {
                *to = *from;
            }
        }
        1 => {
            record.splice(at..at, bytes.iter().copied());
        }
        2 => record.truncate(at),
        3 => {
            let end = (at + usize::from(bytes.first().copied().unwrap_or(1))).min(record.len());
            record.drain(at..end);
        }
        // Any bytes at all, as they are.
        _ => {
            *record = bytes.to_vec();
            return true;
        }
    }
    // Bit 7 leaves the header as it then is.
    if how & 0x80 == 0 {
        seal(path, record);
    }
    true
}

fn read_everything(m: &mut Manager<'_>) {
    let ids: Vec<AppId> = m.list().iter().map(|a| a.id.clone()).collect();
    for id in &ids {
        let numbers = m
            .manifest(id)
            .map(|a| a.versions.clone())
            .unwrap_or_default();
        for n in numbers {
            let _ = m.details(id, n);
        }
        let _ = m.versions(id);
        if m.open(id).is_ok() {
            for turn in 0..3u64 {
                m.turn(turn * 100_000_000, 1 << 16, &mut Quiet);
            }
            m.tap("Add");
            m.turn(400_000_000, 1 << 16, &mut Quiet);
            m.save_all();
        }
    }
    let _ = reconcile(m, "fuzz", "none");
    let (experience, _) = Experience::load(m.files());
    let query = Query {
        words: String::from("weight slow total"),
        ..Query::default()
    };
    let _ = experience.search(&query, 8);
    let _ = Records::new(m.files()).list();
}

fuzz_target!(|data: &[u8]| {
    let mut records = base().to_vec();
    let mut input = data;
    for _ in 0..8 {
        if !apply(&mut records, &mut input) {
            break;
        }
    }
    let mut files = MemStore::default();
    for dir in DIRS {
        files.create_dir_all(dir).expect("dir");
    }
    for (path, record) in &records {
        files.write_atomic(path, record).expect("write");
    }
    {
        let mut store = AppStore::new(&mut files);
        let id = id();
        let _ = store.read_manifest(&id);
        for n in 1..3 {
            let _ = store.read_version_with(&id, n);
            let _ = store.load_states(&id, n);
        }
        let _ = store.read_trusted(&id);
        let _ = store.read_health(&id);
        let _ = store.usage();
    }
    let Ok(mut m) = Manager::start(&mut files, config()) else {
        return;
    };
    read_everything(&mut m);
    // Changes on top of what was read.
    let ids: Vec<AppId> = m.list().iter().map(|a| a.id.clone()).collect();
    for id in ids {
        let _ = m.take_back(&id);
        let _ = m.update(&id, SLOW, Origin::User, "", &[Use::Storage]);
        let _ = m.remove(&id);
    }
});
