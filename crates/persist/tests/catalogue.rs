//! The model catalogue and chat names, over the slotted store on RAM.

use persist::{
    export_text, same_content, Checksum, ConversationRecord, Message, ModelSelection, ModelSource,
    ModelState, PersistError, RamStore, Role, SlotStore, Store, CATALOGUE_ENTRIES,
};
use storage_api::FileStore;

const SHA: &str = "aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11";

fn put(files: &mut RamStore, path: &str, bytes: &[u8]) {
    files.create_dir_all("models").unwrap();
    files.write_atomic(path, bytes).unwrap();
}

fn pick(path: &str, sha: &str) -> ModelSelection {
    ModelSelection {
        model_id: path.into(),
        quant: "Q4_0".into(),
        source: ModelSource::Filesystem,
        sha256_hex: sha.into(),
    }
}

fn catalogue(files: &mut RamStore) -> Vec<(persist::CatalogueEntry, ModelState)> {
    Store::open(&mut SlotStore::new(files), Default::default())
        .catalogue()
        .unwrap()
}

#[test]
fn a_loaded_model_is_remembered_and_its_loss_or_change_shows() {
    let mut files = RamStore::new(8 << 20);
    // Larger than any record: the slotted store must not read it to size it.
    put(&mut files, "models/a.gguf", &vec![1; 3 << 20]);
    put(&mut files, "models/b.gguf", b"bbbb");
    put(
        &mut files,
        "models/b.gguf.sha256",
        format!("{SHA}  b.gguf\n").as_bytes(),
    );
    for path in ["models/a.gguf", "models/b.gguf", "models/a.gguf"] {
        let mut slots = SlotStore::new(&mut files);
        Store::open(&mut slots, Default::default())
            .save_model(&pick(path, SHA))
            .unwrap();
    }
    let seen = catalogue(&mut files);
    let summary: Vec<_> = seen
        .iter()
        .map(|(e, s)| (e.path.as_str(), e.size, e.checksum, e.loads, *s))
        .collect();
    assert_eq!(
        summary,
        [
            (
                "models/a.gguf",
                3 << 20,
                Checksum::Missing,
                2,
                ModelState::Present
            ),
            (
                "models/b.gguf",
                4,
                Checksum::Matched,
                1,
                ModelState::Present
            ),
        ]
    );
    put(&mut files, "models/a.gguf", b"short");
    files.remove("models/b.gguf").unwrap();
    let seen = catalogue(&mut files);
    assert_eq!(seen[0].1, ModelState::SizeChanged(5));
    assert_eq!(seen[1].1, ModelState::Missing);
}

#[test]
fn a_bad_sidecar_is_not_the_same_as_none_and_the_list_is_bounded() {
    let mut files = RamStore::new(8 << 20);
    put(&mut files, "models/x.gguf", b"x");
    put(
        &mut files,
        "models/x.gguf.sha256",
        "0".repeat(64).as_bytes(),
    );
    let mut slots = SlotStore::new(&mut files);
    Store::open(&mut slots, Default::default())
        .save_model(&pick("models/x.gguf", SHA))
        .unwrap();
    assert_eq!(catalogue(&mut files)[0].0.checksum, Checksum::Mismatched);
    for i in 0..CATALOGUE_ENTRIES + 3 {
        let path = format!("models/{i}.gguf");
        put(&mut files, &path, b"m");
        let mut slots = SlotStore::new(&mut files);
        Store::open(&mut slots, Default::default())
            .save_model(&pick(&path, SHA))
            .unwrap();
    }
    let seen = catalogue(&mut files);
    assert_eq!(seen.len(), CATALOGUE_ENTRIES);
    assert_eq!(
        seen[0].0.path,
        format!("models/{}.gguf", CATALOGUE_ENTRIES + 2)
    );
}

#[test]
fn a_selection_is_saved_even_when_the_model_cannot_be_listed() {
    let mut files = RamStore::new(1 << 20);
    let mut slots = SlotStore::new(&mut files);
    let mut store = Store::open(&mut slots, Default::default());
    store.save_model(&pick("models/gone.gguf", SHA)).unwrap();
    assert!(store.load_model().unwrap().is_some());
    assert!(store.catalogue().unwrap().is_empty());
    assert!(!store.issues().is_empty());
}

#[test]
fn content_identity() {
    assert!(same_content("", SHA));
    assert!(same_content(SHA, &SHA.to_uppercase()));
    assert!(!same_content(SHA, "bb"));
}

fn chat(id: u32, title: &str) -> ConversationRecord {
    ConversationRecord {
        id,
        title: title.into(),
        model_id: "m".into(),
        template: 1,
        created: 1,
        updated: 2,
        messages: vec![
            Message {
                role: Role::User,
                text: "hello".into(),
                token_ids: vec![1],
            },
            Message {
                role: Role::Assistant,
                text: "hi".into(),
                token_ids: vec![2],
            },
        ],
        tokens_saved: true,
        template_tokens: Vec::new(),
    }
}

#[test]
fn a_name_outlives_the_next_save_of_the_chat_and_goes_with_it() {
    let mut files = RamStore::new(1 << 20);
    let mut slots = SlotStore::new(&mut files);
    let mut store = Store::open(&mut slots, Default::default());
    store.save_conversation(&chat(1, "hello")).unwrap();
    store.rename_conversation(1, "  Greetings ").unwrap();
    store.save_conversation(&chat(1, "hello")).unwrap();
    assert_eq!(
        store.load_conversation(1).unwrap().unwrap().title,
        "Greetings"
    );
    assert_eq!(store.list_conversations().unwrap()[0].title, "Greetings");
    store.rename_conversation(1, "").unwrap();
    assert_eq!(store.list_conversations().unwrap()[0].title, "hello");
    assert_eq!(
        store.rename_conversation(2, "no"),
        Err(PersistError::NotFound)
    );
    assert!(store.rename_conversation(1, "a\nb").is_err());
    assert!(store.rename_conversation(1, &"n".repeat(121)).is_err());
    store.rename_conversation(1, "kept").unwrap();
    store.remove_conversation(1).unwrap();
    store.save_conversation(&chat(1, "new one")).unwrap();
    assert_eq!(store.list_conversations().unwrap()[0].title, "new one");
}

#[test]
fn an_export_is_the_words_without_the_token_ids() {
    assert_eq!(
        export_text(&chat(1, "hello")),
        "hello\nmodel: m\n\n[you]\nhello\n\n[assistant]\nhi\n"
    );
}

#[test]
fn a_chat_saved_under_its_name_keeps_its_own_title() {
    let mut files = RamStore::new(1 << 20);
    let mut slots = SlotStore::new(&mut files);
    let mut store = Store::open(&mut slots, Default::default());
    store.save_conversation(&chat(1, "own title")).unwrap();
    store.rename_conversation(1, "a name").unwrap();
    // What the app does when a named chat is opened and goes on.
    let loaded = store.load_conversation(1).unwrap().unwrap();
    assert_eq!(loaded.title, "a name");
    store.save_conversation(&loaded).unwrap();
    store.rename_conversation(1, "").unwrap();
    assert_eq!(store.list_conversations().unwrap()[0].title, "own title");
    // Also when the app still holds the name that was taken away.
    store.save_conversation(&loaded).unwrap();
    assert_eq!(store.list_conversations().unwrap()[0].title, "own title");
}
#[test]
fn reused_title() {
    let mut files = RamStore::new(1 << 20);
    let mut slots = SlotStore::new(&mut files);
    let mut s = Store::open(
        &mut slots,
        persist::Quotas {
            conversation_files: 1,
            ..Default::default()
        },
    );
    s.save_conversation(&chat(1, "first")).unwrap();
    s.rename_conversation(1, "old name").unwrap();
    s.save_conversation(&chat(2, "second")).unwrap();
    s.remove_conversation(2).unwrap();
    let id = s.next_conversation_id().unwrap();
    s.save_conversation(&chat(id, "new")).unwrap();
    assert_eq!(s.load_conversation(id).unwrap().unwrap().title, "new");
}

#[test]
fn plain_range_reads_never_request_the_entire_model() {
    use storage_api::{DirEntry, StorageError, StoreInfo};
    struct Large;
    impl FileStore for Large {
        fn info(&mut self) -> StoreInfo {
            unreachable!()
        }
        fn list(&mut self, _: &str) -> Result<Vec<DirEntry>, StorageError> {
            unreachable!()
        }
        fn size(&mut self, p: &str) -> Result<u64, StorageError> {
            if p == "model" {
                Ok(3 << 20)
            } else {
                Err(StorageError::NotFound)
            }
        }
        fn read_at(&mut self, p: &str, at: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
            assert_eq!((p, at, buf.len()), ("model", 12345, 1));
            buf[0] = 42;
            Ok(1)
        }
        fn write_atomic(&mut self, _: &str, _: &[u8]) -> Result<(), StorageError> {
            unreachable!()
        }
        fn remove(&mut self, _: &str) -> Result<(), StorageError> {
            unreachable!()
        }
        fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
            unreachable!()
        }
    }
    let mut files = Large;
    let mut slots = SlotStore::new(&mut files);
    let mut buf = [0];
    assert_eq!(slots.read_at("model", 12345, &mut buf).unwrap(), 1);
    assert_eq!(buf, [42]);
}
