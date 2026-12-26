use persist::codec::{frame, Kind, MAGIC};
use persist::testing::{CorruptingStore, CrashOutcome, Damage, MemStore};
use persist::{
    BenchSummary, ConversationRecord, InferenceSettings, IssueKind, LogLevel, LogRecord, Message,
    ModelSelection, ModelSource, PersistError, Quotas, RamStore, Role, Store, UiPrefs, BENCH_DIR,
    LOG_DIR, PREFS_PATH, QUARANTINE_DIR, ROOT, SETTINGS_PATH,
};
use storage_api::{FileStore, StorageError};

fn conversation(id: u32, title: &str) -> ConversationRecord {
    ConversationRecord {
        id,
        title: title.into(),
        model_id: "stories.gguf".into(),
        template: 1,
        created: 11,
        updated: 12,
        messages: vec![
            Message {
                role: Role::System,
                text: "Be brief.".into(),
                token_ids: vec![],
            },
            Message {
                role: Role::User,
                text: "Hello 世界".into(),
                token_ids: vec![0, 127, 128],
            },
            Message {
                role: Role::Assistant,
                text: "Hi!".into(),
                token_ids: vec![268_435_456, u32::MAX],
            },
        ],
        tokens_saved: true,
        template_tokens: vec![5, 300],
    }
}

fn bench(timestamp: u64) -> BenchSummary {
    BenchSummary {
        timestamp,
        model_name: "stories".into(),
        model_sha256: "0a".repeat(32),
        quant: "Q4_0".into(),
        backend: "scalar".into(),
        workers: 1,
        prompt_tokens: 32,
        output_tokens: 64,
        prefill_tok_s: 41.5,
        decode_tok_s: 7.25,
        ttft_ms: 52.75,
        evidence: "host-development".into(),
        build_id: "debug".into(),
    }
}

fn log(ts: u64) -> LogRecord {
    LogRecord {
        ts,
        level: LogLevel::Warn,
        text: format!("log {ts}"),
    }
}

#[test]
fn all_categories_survive_reopen() {
    let mut files = MemStore::default();
    let settings = InferenceSettings {
        temperature: 0.7,
        top_k: 37,
        top_p: 0.93,
        seed: u64::MAX,
        context_len: 1024,
        max_new_tokens: 128,
        workers: 3,
        backend: 1,
        stop_at_eos: false,
    };
    let prefs = UiPrefs {
        theme: 3,
        font: 2,
        split_pane: false,
        ..UiPrefs::default()
    };
    let model = ModelSelection {
        model_id: "models/stories.gguf".into(),
        quant: "Q4_0".into(),
        source: ModelSource::Filesystem,
        sha256_hex: "0a".repeat(32),
    };
    let chat = conversation(1, "My saved chat");
    {
        let mut store = Store::open(&mut files, Quotas::default());
        assert_eq!(store.next_conversation_id(), Ok(chat.id));
        store.save_settings(&settings).unwrap();
        store.save_prefs(&prefs).unwrap();
        store.save_model(&model).unwrap();
        store.save_conversation(&chat).unwrap();
        assert_eq!(store.append_benchmark(&bench(10)), Ok(1));
        store.append_log(&log(10)).unwrap();
        store.append_log(&log(11)).unwrap();
    }
    files.reboot();
    let mut store = Store::open(&mut files, Quotas::default());
    assert_eq!(store.load_settings(), Ok(Some(settings)));
    assert_eq!(store.load_prefs(), Ok(Some(prefs)));
    assert_eq!(store.load_model(), Ok(Some(model)));
    assert_eq!(store.list_conversations().unwrap()[0].title, chat.title);
    assert_eq!(store.load_conversation(chat.id), Ok(Some(chat)));
    assert_eq!(store.next_conversation_id(), Ok(2));
    assert_eq!(store.load_benchmarks(), Ok(vec![(1, bench(10))]));
    assert_eq!(store.load_logs(), Ok(vec![log(10), log(11)]));
    assert!(store.issues().is_empty());
}

#[test]
fn settings_v1_migrates_on_save() {
    // Fixed v1 bytes including CRC rather than encoding v1 through the v2 writer.
    let v1 = [
        0x42, 0x4d, 0x4c, 0x50, 1, 0, 1, 0, 36, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 128, 63, 9,
        0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 64, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0x39, 0xa2, 0xb7,
        0xcb,
    ];
    let mut files = MemStore::default();
    files.create_dir_all(ROOT).unwrap();
    files.write_atomic(SETTINGS_PATH, &v1).unwrap();
    let settings = Store::open(&mut files, Quotas::default())
        .load_settings()
        .unwrap()
        .unwrap();
    assert_eq!(
        settings,
        InferenceSettings {
            top_k: 17,
            seed: 9,
            ..InferenceSettings::default()
        }
    );
    assert_eq!(files.read_all(SETTINGS_PATH).unwrap(), v1);
    Store::open(&mut files, Quotas::default())
        .save_settings(&settings)
        .unwrap();
    let v2 = files.read_all(SETTINGS_PATH).unwrap();
    assert_eq!(v2[6..8], [2, 0]);
    assert_eq!(InferenceSettings::decode(&v2), Ok(settings));
}

#[test]
fn newer_files_survive_load_save_retention_and_gc() {
    let mut files = MemStore::default();
    let future_settings = frame(Kind::Settings, 3, b"future settings").unwrap();
    let future_bench = frame(Kind::BenchEntry, 2, b"future bench").unwrap();
    let future_log = frame(Kind::LogRecord, 2, b"future log").unwrap();
    files.create_dir_all(BENCH_DIR).unwrap();
    files.create_dir_all(LOG_DIR).unwrap();
    files.write_atomic(SETTINGS_PATH, &future_settings).unwrap();
    files
        .write_atomic("bmllm/bench/b00000001.bin", &future_bench)
        .unwrap();
    let mut mixed_log = log(1).encode().unwrap();
    mixed_log.extend_from_slice(b"damaged frame");
    mixed_log.extend_from_slice(&future_log);
    files
        .write_atomic("bmllm/logs/l00000001.bin", &mixed_log)
        .unwrap();

    let quotas = Quotas {
        benchmark_files: 1,
        log_segments: 1,
        ..Quotas::default()
    };
    let mut store = Store::open(&mut files, quotas);
    let error = PersistError::NewerVersion {
        kind: Kind::Settings,
        found: 3,
        supported: 2,
    };
    assert_eq!(store.load_settings(), Err(error.clone()));
    assert_eq!(
        store.save_settings(&InferenceSettings::default()),
        Err(error)
    );
    assert!(store.load_benchmarks().unwrap().is_empty());
    assert_eq!(store.load_logs(), Ok(vec![log(1)]));
    assert!(store.append_benchmark(&bench(2)).unwrap_err().is_quota());
    assert!(store.append_log(&log(2)).unwrap_err().is_quota());
    store.gc().unwrap();
    assert_eq!(store.issues().len(), 3);
    assert!(store
        .issues()
        .iter()
        .all(|issue| matches!(issue.kind, IssueKind::ReadOnlyNewer(_))));

    assert_eq!(files.read_all(SETTINGS_PATH).unwrap(), future_settings);
    assert_eq!(
        files.read_all("bmllm/bench/b00000001.bin").unwrap(),
        future_bench
    );
    assert_eq!(
        files.read_all("bmllm/logs/l00000001.bin").unwrap(),
        mixed_log
    );
    assert_eq!(files.list(QUARANTINE_DIR), Err(StorageError::NotFound));
}

#[test]
fn bit_flips_and_truncation_are_quarantined_without_losing_other_data() {
    for damage in [
        Damage::FlipBit { offset: 17, bit: 3 },
        Damage::Truncate { bytes: 14 },
    ] {
        let mut files = MemStore::default();
        let settings = InferenceSettings::default();
        let prefs = UiPrefs::default();
        {
            let mut store = Store::open(&mut files, Quotas::default());
            store.save_settings(&settings).unwrap();
            store.save_prefs(&prefs).unwrap();
        }
        let mut damaged = CorruptingStore {
            inner: &mut files,
            path: SETTINGS_PATH,
            damage,
        };
        let raw = damaged.read_all(SETTINGS_PATH).unwrap();
        let mut store = Store::open(&mut damaged, Quotas::default());
        assert_eq!(store.load_settings(), Ok(None));
        assert!(matches!(store.issues()[0].kind, IssueKind::Quarantined(_)));
        assert_eq!(store.load_prefs(), Ok(Some(prefs)));
        assert_eq!(files.size(SETTINGS_PATH), Err(StorageError::NotFound));
        assert_eq!(
            files.read_all("bmllm/quarantine/settings.bin").unwrap(),
            raw
        );
        assert_eq!(
            Store::open(&mut files, Quotas::default()).load_settings(),
            Ok(None)
        );
    }
}

#[test]
fn read_only_and_full_quarantine_keep_original_bytes() {
    let mut files = MemStore::default();
    files.create_dir_all(ROOT).unwrap();
    files.write_atomic(SETTINGS_PATH, b"bad").unwrap();
    let quotas = Quotas {
        quarantine_files: 0,
        ..Quotas::default()
    };
    let mut store = Store::open(&mut files, quotas);
    assert_eq!(store.load_settings(), Ok(None));
    assert!(
        matches!(&store.issues()[0].kind, IssueKind::Ignored { recovery, .. } if recovery.is_quota())
    );
    assert_eq!(files.read_all(SETTINGS_PATH).unwrap(), b"bad");
    files.set_read_only(true);
    let mut store = Store::open(&mut files, Quotas::default());
    assert_eq!(store.load_settings(), Ok(None));
    assert_eq!(
        store.save_prefs(&UiPrefs::default()),
        Err(StorageError::ReadOnly.into())
    );
    assert!(matches!(
        store.issues()[0].kind,
        IssueKind::Ignored {
            recovery: PersistError::Storage(StorageError::ReadOnly),
            ..
        }
    ));
    assert_eq!(files.read_all(SETTINGS_PATH).unwrap(), b"bad");
}

#[test]
fn a_refused_save_leaves_conversations_and_settings_intact() {
    let chat = conversation(1, "short");
    let chat_size = chat.encode().unwrap().len();
    let mut files = MemStore::default();
    let settings = InferenceSettings::default();
    {
        let mut store = Store::open(&mut files, Quotas::default());
        store.save_settings(&settings).unwrap();
        store.save_conversation(&chat).unwrap();
    }
    let count_limit = Quotas {
        conversation_files: 0,
        ..Quotas::default()
    };
    let file_limit = Quotas {
        conversation_bytes: chat_size,
        ..Quotas::default()
    };
    let total_limit = Quotas {
        conversations_total_bytes: chat_size,
        ..Quotas::default()
    };
    let mut bigger = chat.clone();
    // A title is fixed at the first save; a model name is not.
    bigger.model_id.push('!');
    for (quotas, record) in [
        (count_limit, conversation(2, "next")),
        (file_limit, bigger.clone()),
        (total_limit, bigger),
    ] {
        let mut store = Store::open(&mut files, quotas);
        assert!(store.save_conversation(&record).unwrap_err().is_quota());
        assert_eq!(store.load_conversation(1), Ok(Some(chat.clone())));
    }
    let mut store = Store::open(
        &mut files,
        Quotas {
            settings_bytes: 0,
            ..Quotas::default()
        },
    );
    let modified = InferenceSettings {
        seed: 2,
        ..settings.clone()
    };
    assert!(store.save_settings(&modified).unwrap_err().is_quota());
    files.set_capacity(Some(0));
    let mut store = Store::open(&mut files, Quotas::default());
    assert!(store.save_settings(&modified).unwrap_err().is_quota());
    assert_eq!(store.load_settings(), Ok(Some(settings)));
}

#[test]
fn a_full_history_drops_the_chat_changed_longest_ago() {
    let chat = |id, updated| ConversationRecord {
        updated,
        ..conversation(id, "chat")
    };
    let size = chat(1, 1).encode().unwrap().len();
    let ids = |store: &mut Store<'_>| -> Vec<u32> {
        let list = store.list_conversations().unwrap();
        list.iter().map(|c| c.id).collect()
    };
    for quotas in [
        Quotas {
            conversation_files: 3,
            ..Quotas::default()
        },
        Quotas {
            conversations_total_bytes: 3 * size,
            ..Quotas::default()
        },
    ] {
        let mut files = MemStore::default();
        let mut store = Store::open(&mut files, quotas);
        for (id, updated) in [(1, 30), (2, 10), (3, 20)] {
            store.save_conversation(&chat(id, updated)).unwrap();
        }
        // Not by number: 2 was changed longest ago.
        store.save_conversation(&chat(4, 40)).unwrap();
        assert_eq!(ids(&mut store), [1, 3, 4]);
        // Saving a chat again removes nothing.
        store.save_conversation(&chat(3, 50)).unwrap();
        assert_eq!(ids(&mut store), [1, 3, 4]);
        // The open chat stays although it is the oldest.
        store
            .save_conversation_keeping(&chat(5, 60), Some(1))
            .unwrap();
        assert_eq!(ids(&mut store), [1, 3, 5]);
        assert_eq!(store.list_conversations().unwrap()[0].messages, 3);
        // A newer build's record is never removed.
        drop(store);
        let newer = frame(Kind::Conversation, 99, b"future").unwrap();
        for id in [1, 3] {
            files
                .write_atomic(&format!("bmllm/conv/c{id:08x}.bin"), &newer)
                .unwrap();
        }
        let mut store = Store::open(
            &mut files,
            Quotas {
                conversation_files: 3,
                ..Quotas::default()
            },
        );
        store.save_conversation(&chat(6, 70)).unwrap();
        assert_eq!(ids(&mut store), [6]);
        assert!(files.size("bmllm/conv/c00000001.bin").is_ok());
    }
}

#[test]
fn a_version_1_chat_opens_without_its_tokens() {
    let chat = conversation(1, "old");
    let v2 = chat.encode().unwrap();
    // Version 1 ended after the messages: drop the flag, the count and the
    // three bytes of the two template tokens.
    let payload = &v2[persist::codec::HEADER_LEN..v2.len() - 4];
    let v1 = frame(Kind::Conversation, 1, &payload[..payload.len() - 5]).unwrap();
    let old = ConversationRecord::decode(&v1).unwrap();
    assert!(!old.tokens_saved && old.template_tokens.is_empty());
    assert_eq!(old.messages, chat.messages);
}

#[test]
fn the_ram_store_is_bounded_and_replaces_whole_files() {
    let mut files = RamStore::new(1000);
    assert_eq!(files.write_atomic("a/b", b"x"), Err(StorageError::NotFound));
    files.create_dir_all("a").unwrap();
    files.write_atomic("a/b", &[1; 600]).unwrap();
    // Both generations count while a file is replaced.
    assert_eq!(
        files.write_atomic("a/b", &[2; 600]),
        Err(StorageError::QuotaExceeded)
    );
    assert_eq!(files.read_all("a/b").unwrap(), [1; 600]);
    files.write_atomic("a/b", &[2; 300]).unwrap();
    assert_eq!(files.info().free_bytes, Some(700));
    assert_eq!(files.list("a").unwrap().len(), 1);
    assert_eq!(files.write_atomic("a", b"x"), Err(StorageError::BadPath));
    assert_eq!(files.create_dir_all("a/b"), Err(StorageError::BadPath));
    files.remove("a/b").unwrap();
    assert_eq!(files.remove("a/b"), Err(StorageError::NotFound));
    assert_eq!(files.info().free_bytes, Some(1000));
    // The typed store works over it.
    let mut files = RamStore::new(1 << 20);
    let mut store = Store::open(&mut files, Quotas::default());
    let chat = conversation(7, "kept");
    store.save_conversation(&chat).unwrap();
    assert_eq!(store.load_conversation(7), Ok(Some(chat)));
    assert!(store.take_issues().is_empty());
}

#[test]
fn history_evicts_oldest_and_rejects_an_entry_that_cannot_fit() {
    let mut files = MemStore::default();
    let quotas = Quotas {
        benchmarks_total_bytes: 2 * bench(1).encode().unwrap().len(),
        log_segments: 2,
        log_segment_bytes: log(1).encode().unwrap().len(),
        ..Quotas::default()
    };
    let mut store = Store::open(&mut files, quotas);
    for id in 1..=3 {
        store.append_benchmark(&bench(id)).unwrap();
        store.append_log(&log(id)).unwrap();
    }
    assert_eq!(
        store.load_benchmarks(),
        Ok(vec![(2, bench(2)), (3, bench(3))])
    );
    assert_eq!(store.load_logs(), Ok(vec![log(2), log(3)]));
    let bigger = BenchSummary {
        model_name: "x".repeat(512),
        ..bench(4)
    };
    let bigger_log = LogRecord {
        text: "x".repeat(512),
        ..log(4)
    };
    assert!(store.append_benchmark(&bigger).unwrap_err().is_quota());
    assert!(store.append_log(&bigger_log).unwrap_err().is_quota());
    assert_eq!(
        store.load_benchmarks(),
        Ok(vec![(2, bench(2)), (3, bench(3))])
    );
    assert_eq!(store.load_logs(), Ok(vec![log(2), log(3)]));
}

fn crash_at_each_mutation(
    start: &MemStore,
    operation: impl Fn(&mut MemStore),
    recover: impl Fn(&mut MemStore),
) {
    let mut complete = start.clone();
    complete.reboot();
    operation(&mut complete);
    let count = complete.mutations();
    assert!(count > 0);
    recover(&mut complete);
    for n in 1..=count {
        for outcome in [CrashOutcome::Old, CrashOutcome::New] {
            let mut files = start.clone();
            files.crash_at(n, outcome);
            operation(&mut files);
            assert_eq!(
                files.list(""),
                Err(StorageError::Device("simulated crash")),
                "mutation {n} {outcome:?}"
            );
            files.reboot();
            recover(&mut files);
        }
    }
}

#[test]
fn interrupted_creation_and_replacement_are_old_or_new() {
    let new = InferenceSettings {
        seed: 628,
        ..InferenceSettings::default()
    };
    let quotas = Quotas::default();
    for old in [None, Some(InferenceSettings::default())] {
        let mut files = MemStore::default();
        if let Some(old) = &old {
            Store::open(&mut files, quotas).save_settings(old).unwrap();
        }
        crash_at_each_mutation(
            &files,
            |files| {
                let _ = Store::open(files, quotas).save_settings(&new);
            },
            |files| {
                let mut store = Store::open(files, quotas);
                let value = store.load_settings().unwrap();
                assert!(value == old || value.as_ref() == Some(&new));
                assert!(store.issues().is_empty());
            },
        );
    }
    let mut files = MemStore::default();
    let old = conversation(1, "old");
    let new = conversation(1, "new");
    let other = conversation(2, "other");
    let mut store = Store::open(&mut files, quotas);
    store.save_conversation(&old).unwrap();
    store.save_conversation(&other).unwrap();
    crash_at_each_mutation(
        &files,
        |files| {
            let _ = Store::open(files, quotas).save_conversation(&new);
        },
        |files| {
            let mut store = Store::open(files, quotas);
            let value = store.load_conversation(1).unwrap().unwrap();
            assert!(value == old || value == new);
            assert_eq!(store.load_conversation(2), Ok(Some(other.clone())));
            assert!(store.issues().is_empty());
        },
    );
}

#[test]
fn interrupted_history_appends_only_evict_after_commit() {
    for records_per_segment in [1, 2] {
        let quotas = Quotas {
            benchmark_files: 1,
            log_segments: 1,
            log_segment_bytes: records_per_segment * log(1).encode().unwrap().len(),
            ..Quotas::default()
        };
        let mut files = MemStore::default();
        let mut store = Store::open(&mut files, quotas);
        store.append_benchmark(&bench(1)).unwrap();
        store.append_log(&log(1)).unwrap();
        crash_at_each_mutation(
            &files,
            |files| {
                let _ = Store::open(files, quotas).append_benchmark(&bench(2));
            },
            |files| {
                let mut store = Store::open(files, quotas);
                let before = store.load_benchmarks().unwrap();
                assert!(
                    before == vec![(1, bench(1))]
                        || before == vec![(2, bench(2))]
                        || before == vec![(1, bench(1)), (2, bench(2))]
                );
                store.gc().unwrap();
                assert_eq!(
                    store.load_benchmarks().unwrap(),
                    vec![before.last().unwrap().clone()]
                );
                assert!(store.issues().is_empty());
            },
        );
        crash_at_each_mutation(
            &files,
            |files| {
                let _ = Store::open(files, quotas).append_log(&log(2));
            },
            |files| {
                let mut store = Store::open(files, quotas);
                let before = store.load_logs().unwrap();
                assert!(
                    before == vec![log(1)]
                        || before == vec![log(1), log(2)]
                        || records_per_segment == 1 && before == vec![log(2)]
                );
                store.gc().unwrap();
                let expected = if records_per_segment == 1 {
                    vec![before.last().unwrap().clone()]
                } else {
                    before
                };
                assert_eq!(store.load_logs().unwrap(), expected);
                assert!(store.issues().is_empty());
            },
        );
    }
}

#[test]
fn interrupted_quarantine_reuses_durable_copy_and_preserves_log_prefix() {
    let mut files = MemStore::default();
    let quotas = Quotas::default();
    files.create_dir_all(LOG_DIR).unwrap();
    files
        .write_atomic(SETTINGS_PATH, b"invalid settings")
        .unwrap();
    let mut damaged_log = log(1).encode().unwrap();
    damaged_log.extend_from_slice(&MAGIC);
    let segment = "bmllm/logs/l00000001.bin";
    files.write_atomic(segment, &damaged_log).unwrap();
    crash_at_each_mutation(
        &files,
        |files| {
            let _ = Store::open(files, quotas).gc();
        },
        |files| {
            let mut store = Store::open(files, quotas);
            assert_eq!(store.load_logs(), Ok(vec![log(1)]));
            assert_eq!(store.load_settings(), Ok(None));
            assert_eq!(files.list(QUARANTINE_DIR).unwrap().len(), 2);
            assert_eq!(files.size(SETTINGS_PATH), Err(StorageError::NotFound));
            assert_eq!(files.read_all(segment).unwrap(), log(1).encode().unwrap());
            assert_eq!(
                files
                    .read_all("bmllm/quarantine/logs-l00000001.bin")
                    .unwrap(),
                damaged_log
            );
            assert_eq!(
                files.read_all("bmllm/quarantine/settings.bin").unwrap(),
                b"invalid settings"
            );
        },
    );
}

#[test]
fn oversized_corrupt_single_object_is_ignored_and_replaced_by_save() {
    let mut files = MemStore::default();
    files.create_dir_all(ROOT).unwrap();
    let garbage = vec![0xaa; 1024 * 1024 + 1];
    files.write_atomic(SETTINGS_PATH, &garbage).unwrap();
    let quotas = Quotas::default();
    {
        let mut store = Store::open(&mut files, quotas);
        assert_eq!(store.load_settings(), Ok(None));
        assert!(matches!(store.issues()[0].kind, IssueKind::Ignored { .. }));
    }
    assert_eq!(files.read_all(SETTINGS_PATH).unwrap(), garbage);
    Store::open(&mut files, quotas)
        .save_settings(&InferenceSettings::default())
        .unwrap();
    let mut store = Store::open(&mut files, quotas);
    assert_eq!(
        store.load_settings(),
        Ok(Some(InferenceSettings::default()))
    );
    assert!(store.issues().is_empty());
}

#[test]
fn a_device_read_failure_is_distinct_from_corruption() {
    let mut files = MemStore::default();
    files.create_dir_all(ROOT).unwrap();
    files
        .write_atomic(PREFS_PATH, &UiPrefs::default().encode().unwrap())
        .unwrap();
    files.crash_at(1, CrashOutcome::Old);
    assert!(files.remove(PREFS_PATH).is_err());
    let mut store = Store::open(&mut files, Quotas::default());
    assert_eq!(
        store.load_prefs(),
        Err(StorageError::Device("simulated crash").into())
    );
    assert!(matches!(store.issues()[0].kind, IssueKind::Io(_)));
    files.reboot();
    assert_eq!(
        Store::open(&mut files, Quotas::default()).load_prefs(),
        Ok(Some(UiPrefs::default()))
    );
}
