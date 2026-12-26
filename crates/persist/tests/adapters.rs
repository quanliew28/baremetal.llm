use inference_core::chat::ChatTemplate;
use inference_core::SamplerConfig;
use persist::adapters::{
    font_ids, template_from_id, template_id_is_known, template_to_id, theme_ids, TEMPLATE_CHATML,
    TEMPLATE_RAW, TEMPLATE_ZEPHYR,
};
use persist::testing::MemStore;
use persist::{
    ConversationRecord, InferenceSettings, Message, Quotas, Role, Store, TuiSettings, UiPrefs,
};

#[test]
fn template_ids_round_trip_and_unknown_falls_back_to_raw() {
    for (template, id) in [
        (ChatTemplate::Raw, TEMPLATE_RAW),
        (ChatTemplate::ChatMl, TEMPLATE_CHATML),
        (ChatTemplate::Zephyr, TEMPLATE_ZEPHYR),
    ] {
        assert_eq!(template_to_id(template), id);
        assert_eq!(template_from_id(id), template);
        assert!(template_id_is_known(id));
    }
    assert!(!template_id_is_known(99));
    assert_eq!(template_from_id(99), ChatTemplate::Raw);
}

#[test]
fn conversation_adapter_keeps_text_tokens_and_template_across_reopen() {
    let mut files = MemStore::default();
    let mut chat = ConversationRecord::new_chat(
        7,
        "Adapter chat",
        "models/stories.gguf",
        ChatTemplate::ChatMl,
        100,
        200,
    );
    assert_eq!(chat.template(), ChatTemplate::ChatMl);
    chat.push_message(Role::System, "Be brief.", vec![]);
    chat.push_message(Role::User, "Hello", vec![1, 10, 11, 2]);
    chat.push_message(Role::Assistant, "Hi!", vec![20, 21, 2]);
    assert_eq!(chat.token_history(), vec![1, 10, 11, 2, 20, 21, 2]);

    {
        let mut store = Store::open(&mut files, Quotas::default());
        store.save_conversation(&chat).unwrap();
    }
    let mut store = Store::open(&mut files, Quotas::default());
    let loaded = store.load_conversation(7).unwrap().unwrap();
    assert_eq!(loaded.template(), ChatTemplate::ChatMl);
    assert_eq!(loaded.token_history(), chat.token_history());
    let transcript = loaded.transcript();
    assert_eq!(transcript.len(), 3);
    assert_eq!(transcript[0].role, Role::System);
    assert_eq!(transcript[1].text, "Hello");
    assert_eq!(transcript[2].role, Role::Assistant);
    assert_eq!(transcript[2].text, "Hi!");
    // Only text + token ids + template were stored, not KV-cache state.
    assert_eq!(loaded.messages[1].token_ids, vec![1, 10, 11, 2]);
}

#[test]
fn conversation_created_from_raw_bytes_uses_record_fields_only() {
    let record = ConversationRecord {
        id: 1,
        title: "raw".into(),
        model_id: "m.gguf".into(),
        template: 42,
        created: 0,
        updated: 0,
        messages: vec![Message {
            role: Role::User,
            text: "hi".into(),
            token_ids: vec![5],
        }],
        tokens_saved: true,
        template_tokens: vec![],
    };
    let bytes = record.encode().unwrap();
    let decoded = ConversationRecord::decode(&bytes).unwrap();
    assert_eq!(decoded.template, 42);
    assert!(!template_id_is_known(decoded.template));
    assert_eq!(decoded.template(), ChatTemplate::Raw);
    assert_eq!(decoded.token_history(), vec![5]);
}

#[test]
fn sampler_config_bridges_without_losing_fields() {
    let config = SamplerConfig {
        temperature: 0.6,
        top_k: 40,
        top_p: 0.9,
        seed: 123_456_789,
    };
    let settings = InferenceSettings::from_sampler_config(&config);
    assert_eq!(
        settings,
        InferenceSettings {
            temperature: 0.6,
            top_k: 40,
            top_p: 0.9,
            seed: 123_456_789,
            ..InferenceSettings::default()
        }
    );
    assert_eq!(settings.to_sampler_config(), config);

    let mut changed = settings.clone();
    changed.apply_sampler_config(&SamplerConfig::GREEDY);
    assert_eq!(changed.to_sampler_config(), SamplerConfig::GREEDY);
    assert_eq!(changed.context_len, settings.context_len);
    assert_eq!(changed.stop_at_eos, settings.stop_at_eos);
}

#[test]
fn tui_settings_dto_round_trips_through_both_records() {
    let dto = TuiSettings {
        temperature: 0.3,
        top_k: 12,
        top_p: 0.85,
        seed: 99,
        context_len: 2048,
        max_new_tokens: 96,
        workers: 4,
        backend: 1,
        theme: theme_ids::CYBERPUNK,
        font: font_ids::LARGE,
        telemetry_refresh_ms: 750,
        pacing_interval_s: 30,
        keyboard_large_targets: true,
        split_pane: false,
        bench_model: 2,
        warmup_runs: 2,
        measured_runs: 5,
        prompt_tokens: 128,
        output_tokens: 32,
        stop_at_eos: false,
        ui_enabled: false,
        screen_minutes: 15,
    };
    let (settings, prefs) = dto.to_persisted();
    assert_eq!(dto.sampler_config(), settings.to_sampler_config());
    assert_eq!(
        TuiSettings::from_persisted(Some(settings.clone()), Some(prefs.clone())),
        dto
    );
    assert_eq!(
        TuiSettings::from_persisted(None, None),
        TuiSettings::default()
    );

    let mut files = MemStore::default();
    {
        let mut store = Store::open(&mut files, Quotas::default());
        store.save_settings(&settings).unwrap();
        store.save_prefs(&prefs).unwrap();
    }
    let mut store = Store::open(&mut files, Quotas::default());
    let loaded =
        TuiSettings::from_persisted(store.load_settings().unwrap(), store.load_prefs().unwrap());
    assert_eq!(loaded, dto);
}

#[test]
fn theme_and_font_ids_match_tui_order() {
    assert_eq!(theme_ids::PHOSPHOR_GREEN, 0);
    assert_eq!(theme_ids::AMBER_TERMINAL, 1);
    assert_eq!(theme_ids::MONOCHROME, 2);
    assert_eq!(theme_ids::CYBERPUNK, 3);
    assert_eq!(font_ids::AUTO, 0);
    assert_eq!(font_ids::SMALL, 1);
    assert_eq!(font_ids::LARGE, 2);
    // DTO defaults agree with the persisted record defaults.
    let (settings, prefs) = TuiSettings::default().to_persisted();
    assert_eq!(settings, InferenceSettings::default());
    assert_eq!(prefs, UiPrefs::default());
}
