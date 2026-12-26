//! Settings, chats and the model selection on an exFAT image: they survive a
//! reopen, and a save cut at any write leaves the last good version.

use block_device::{MemBlockDevice, PowerCut};
use fs_exfat::{builder, ExFat, ExFatRw};
use fs_fat32::Fat32;
use persist::{
    ConversationRecord, InferenceSettings, ModelSelection, ModelSource, PersistError, Quotas,
    RamStore, Role, SlotStore, Store, SETTINGS_PATH,
};
use storage_api::{FileStore, StorageError};

fn blank() -> Vec<u8> {
    let mut image = vec![0u8; 1 << 20];
    builder::build(1 << 20, Some(0), &[], |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    image
}

#[derive(Debug, PartialEq)]
struct State {
    settings: Option<InferenceSettings>,
    model: Option<ModelSelection>,
    chats: Vec<ConversationRecord>,
}

fn state(files: &mut dyn FileStore) -> State {
    let mut slots = SlotStore::new(files);
    let mut store = Store::open(&mut slots, Quotas::default());
    let settings = store.load_settings().unwrap();
    let model = store.load_model().unwrap();
    let chats = store
        .list_conversations()
        .unwrap()
        .iter()
        .map(|c| store.load_conversation(c.id).unwrap().unwrap())
        .collect();
    assert_eq!(store.issues(), [], "a load found damage");
    State {
        settings,
        model,
        chats,
    }
}

fn read(image: &[u8]) -> State {
    let mut copy = image.to_vec();
    let mut fs = ExFat::mount(MemBlockDevice::new(&mut copy, 512)).unwrap();
    state(&mut fs)
}

fn save(files: &mut dyn FileStore, change: Save) -> Result<(), PersistError> {
    let mut slots = SlotStore::new(files);
    change(&mut Store::open(&mut slots, Quotas::default()))
}

fn settings(tokens: u32) -> InferenceSettings {
    InferenceSettings {
        max_new_tokens: tokens,
        ..InferenceSettings::default()
    }
}

fn chat(id: u32, turns: usize) -> ConversationRecord {
    let mut c = ConversationRecord::new_chat(
        id,
        "a chat",
        "model.gguf",
        inference_core::chat::ChatTemplate::ChatMl,
        1,
        turns as u64,
    );
    for i in 0..turns {
        c.push_message(Role::User, "what survives?".repeat(20), vec![i as u32; 50]);
    }
    c
}

fn model(name: &str) -> ModelSelection {
    ModelSelection {
        model_id: format!("models/{name}"),
        quant: "Q4_0".into(),
        source: ModelSource::Filesystem,
        sha256_hex: "0a".repeat(32),
    }
}

type Save = fn(&mut Store) -> Result<(), PersistError>;

/// Each record is saved more than once, so that both slots are in use.
const CHANGES: &[(&str, Save)] = &[
    ("first settings", |s| s.save_settings(&settings(10))),
    ("first model", |s| s.save_model(&model("a.gguf"))),
    ("first chat", |s| s.save_conversation(&chat(1, 1))),
    ("settings again", |s| s.save_settings(&settings(20))),
    ("model again", |s| s.save_model(&model("b.gguf"))),
    ("longer chat", |s| s.save_conversation(&chat(1, 4))),
    ("settings, third", |s| s.save_settings(&settings(30))),
    ("second chat", |s| s.save_conversation(&chat(2, 2))),
    ("remove a chat", |s| s.remove_conversation(1)),
];

#[test]
fn a_save_cut_at_any_write_keeps_the_last_good_version() {
    let mut image = blank();
    for &(name, change) in CHANGES {
        let before = read(&image);
        let mut done = image.clone();
        let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut done, 512)).unwrap();
        save(&mut fs, change).unwrap();
        let after = read(&done);
        assert_ne!(before, after, "{name}");
        for cut in 0.. {
            let mut torn = image.clone();
            let device = PowerCut::new(MemBlockDevice::new(&mut torn, 512), cut, 1);
            let mut fs = ExFatRw::mount(device).unwrap();
            let result = save(&mut fs, change);
            let device = fs.into_device();
            if !device.cut() {
                result.unwrap();
                break;
            }
            let seen = read(&torn);
            assert!(
                seen == before || seen == after,
                "{name}, cut {cut}: {seen:?}"
            );
            // After the repair the save can be made again.
            let (mut fs, _) = ExFatRw::recover(MemBlockDevice::new(&mut torn, 512)).unwrap();
            if state(&mut fs) == before {
                save(&mut fs, change).unwrap();
            }
            assert_eq!(state(&mut fs), after, "{name}, cut {cut}: saved again");
        }
        image = done;
    }
    let last = read(&image);
    assert_eq!(last.settings, Some(settings(30)));
    assert_eq!(last.model, Some(model("b.gguf")));
    assert_eq!(last.chats, [chat(2, 2)]);
}

/// The media need not be atomic at all: damage to the newest copy, whatever
/// its cause, gives back the one before.
#[test]
fn a_damaged_newest_copy_gives_the_previous_generation() {
    let mut files = RamStore::new(1 << 20);
    save(&mut files, |s| s.save_settings(&settings(1))).unwrap();
    save(&mut files, |s| s.save_settings(&settings(2))).unwrap();
    let newest = format!("{SETTINGS_PATH}.g1");
    let good = files.read_all(&newest).unwrap();
    for len in 0..good.len() {
        files.write_atomic(&newest, &good[..len]).unwrap();
        assert_eq!(
            state(&mut files).settings,
            Some(settings(1)),
            "cut at {len}"
        );
    }
    for at in 0..good.len() {
        let mut bad = good.clone();
        bad[at] ^= 0x40;
        files.write_atomic(&newest, &bad).unwrap();
        assert_eq!(state(&mut files).settings, Some(settings(1)), "byte {at}");
    }
    // The next save goes over the damaged copy, not the good one.
    save(&mut files, |s| s.save_settings(&settings(3))).unwrap();
    assert_eq!(state(&mut files).settings, Some(settings(3)));
    // Both damaged: an error that says so, not stale or partial data.
    for suffix in [".g0", ".g1"] {
        files
            .write_atomic(&format!("{SETTINGS_PATH}{suffix}"), b"junk")
            .unwrap();
    }
    let mut slots = SlotStore::new(&mut files);
    assert!(matches!(
        slots.size(SETTINGS_PATH),
        Err(StorageError::Corrupt(_))
    ));
}

#[test]
fn files_saved_before_slots_are_read_and_taken_over() {
    let mut files = RamStore::new(1 << 20);
    {
        let mut store = Store::open(&mut files, Quotas::default());
        store.save_settings(&settings(5)).unwrap();
    }
    assert_eq!(state(&mut files).settings, Some(settings(5)));
    save(&mut files, |s| s.save_settings(&settings(6))).unwrap();
    assert_eq!(files.size(SETTINGS_PATH), Err(StorageError::NotFound));
    assert_eq!(state(&mut files).settings, Some(settings(6)));
}

/// A FAT32 disk written as the kernel wrote it before there were slots: each
/// record under its own name.
#[test]
fn a_fat32_disk_written_without_slots_is_read_and_taken_over() {
    let path = std::env::temp_dir().join(format!("bmllm-persist-old-{}", std::process::id()));
    mkdisk::build_image(&path, Some(40), &[]).unwrap();
    let mut image = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    {
        let mut fs = Fat32::mount(MemBlockDevice::new(&mut image, 512)).unwrap();
        let mut old = Store::open(&mut fs, Quotas::default());
        old.save_settings(&settings(7)).unwrap();
        old.save_model(&model("a.gguf")).unwrap();
        old.save_conversation(&chat(1, 2)).unwrap();
    }
    let expected = State {
        settings: Some(settings(7)),
        model: Some(model("a.gguf")),
        chats: vec![chat(1, 2)],
    };
    let mut fs = Fat32::mount(MemBlockDevice::new(&mut image, 512)).unwrap();
    assert_eq!(state(&mut fs), expected);
    save(&mut fs, |s| s.save_conversation(&chat(1, 3))).unwrap();
    save(&mut fs, |s| s.save_conversation(&chat(2, 1))).unwrap();
    let after = state(&mut fs);
    assert_eq!(after.chats, [chat(1, 3), chat(2, 1)]);
    assert_eq!(
        (after.settings, after.model),
        (expected.settings, expected.model)
    );
}
