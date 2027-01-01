//! Context choices on a real model: without one nothing changes, a switch
//! replays the history, a failed one keeps the session. Run in release:
//!
//! BMLLM_TEST_MODELS=<dir> cargo test --release --test context
//!
//! Skipped where the model is not there.

use std::path::PathBuf;
use std::sync::Arc;

use bmllm_android::{
    apply_context, context_panel, create_context_session, forget_context, HostOptions, ModelHandle,
    SessionHandle,
};

const MODEL: &str = "smollm2-135m-instruct-q4_0.gguf";
const CONTEXT: usize = 512;

fn model() -> Option<Arc<ModelHandle>> {
    let dir = std::env::var_os("BMLLM_TEST_MODELS")
        .map_or_else(|| PathBuf::from("../../models"), PathBuf::from);
    let path = dir.join(MODEL);
    if cfg!(debug_assertions) || !path.exists() {
        println!("SKIPPED: {MODEL} (release builds with the model only)");
        return None;
    }
    Some(Arc::new(
        bmllm_android::open_model(path.to_str().unwrap()).unwrap(),
    ))
}

fn open(model: &Arc<ModelHandle>, choice: &str, host: &HostOptions) -> Box<SessionHandle> {
    create_context_session(Arc::clone(model), CONTEXT, 4, "aarch64", choice, host).unwrap()
}

/// One greedy turn; the token ids of the reply.
fn say(session: &SessionHandle, prompt: &str) -> Vec<u32> {
    let mut out = Vec::new();
    bmllm_android::generate_greedy(session, prompt, 12, &mut out).unwrap();
    out
}

fn panel(model: &Arc<ModelHandle>, s: &SessionHandle, choice: &str, host: &HostOptions) -> String {
    context_panel(model, Some(s), CONTEXT, "aarch64", choice, host).unwrap()
}

fn number(json: &str, key: &str) -> u64 {
    let at = json.find(&format!("\"{key}\":")).expect(key) + key.len() + 3;
    json[at..]
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .expect(key)
}

#[test]
fn a_switch_replays_the_history_and_a_failed_one_changes_nothing() {
    let Some(model) = model() else { return };
    let host = HostOptions::default();
    let (first, second) = ("Name three colours.", "Which was the second one?");

    let straight = open(&model, "", &host);
    let a1 = say(&straight, first);
    let a2 = say(&straight, second);

    // The same conversation, moved to a full cache opened through the choice.
    let moved = open(&model, "", &host);
    assert_eq!(say(&moved, first), a1);
    let before = number(&panel(&model, &moved, "", &host), "logical_tokens");
    apply_context(&moved, CONTEXT, "preset=full", &host).unwrap();
    let after = panel(&model, &moved, "", &host);
    assert_eq!(number(&after, "logical_tokens"), before);
    assert_eq!(number(&after, "history_tokens"), before);
    assert_eq!(say(&moved, second), a2, "the replayed history differs");

    // Refused choices leave the session as it was.
    for bad in [
        "preset=hybrid",
        "preset=full\npersistence=manual",
        "nonsense",
    ] {
        assert!(apply_context(&moved, CONTEXT, bad, &host).is_err(), "{bad}");
    }
    let kept = panel(&model, &moved, "", &host);
    assert_eq!(
        number(&kept, "history_tokens"),
        number(&kept, "logical_tokens")
    );
    assert!(number(&kept, "logical_tokens") > before);

    // Too short for the history that exists.
    assert!(apply_context(&moved, CONTEXT, "preset=full\ncontext-length=8", &host).is_err());
    assert!(!say(&moved, "Thanks.").is_empty());
}

#[test]
fn managed_choices_run_and_forgetting_removes_the_page_files() {
    let Some(model) = model() else { return };
    let dir = std::env::temp_dir().join(format!("bmllm-context-{}", std::process::id()));
    let host = HostOptions {
        files_dir: dir.to_str().unwrap().to_string(),
        ..HostOptions::default()
    };
    let paged = "preset=horizon\ncontext-length=2048\nwindow=192\npage-size=64\nsinks=16\ncontext-storage=file\nfactual=orbital\ntop-k-pages=1";
    let session = open(&model, "", &host);
    say(&session, "Hello.");
    apply_context(&session, CONTEXT, paged, &host).unwrap();
    say(&session, "My locker code is 4471.");
    let story =
        "Tell me a long story about a lighthouse keeper and the sea, with many details. ".repeat(8);
    say(&session, &story);
    say(&session, &story);
    let json = panel(&model, &session, "", &host);
    assert_eq!(number(&json, "requested_tokens"), 2048);
    assert!(number(&json, "storage_bytes") > 0, "{json}");
    assert!(number(&json, "attention_slots") < number(&json, "logical_tokens"));
    assert!(number(&json, "records") > 0);
    let files = || {
        std::fs::read_dir(dir.join("context-pages")).map_or(0, |d| {
            d.flatten()
                .map(|e| std::fs::read_dir(e.path()).map_or(0, Iterator::count))
                .sum()
        })
    };
    assert!(files() > 0);
    say(&session, "What is my locker code?");

    // Sliding and quantized also take the history over.
    for choice in [
        "preset=sliding\ncontext-length=2048\nwindow=256",
        "preset=quantized\ncontext-length=2048",
        "",
    ] {
        apply_context(&session, 2048, choice, &host).unwrap_or_else(|e| panic!("{choice}: {e}"));
        assert!(!say(&session, "Go on.").is_empty(), "{choice}");
    }
    assert_eq!(files(), 0, "the replaced session's pages stayed");

    apply_context(&session, 2048, paged, &host).unwrap();
    assert!(files() > 0);
    forget_context(&session).unwrap();
    assert_eq!(files(), 0);
    let json = panel(&model, &session, "", &host);
    assert_eq!(number(&json, "logical_tokens"), 0);
    assert_eq!(number(&json, "records"), 0);
    drop(session);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_panel_explains_refusals() {
    let Some(model) = model() else { return };
    let host = HostOptions::default();
    let json = context_panel(&model, None, CONTEXT, "aarch64", "preset=hybrid", &host).unwrap();
    assert!(
        json.contains("\"remedy\":\"allow experimental modes"),
        "{json}"
    );
    assert!(json.contains("\"sessions\":{\"available\":false"));
    assert_eq!(number(&json, "attention_slots"), 0);
    assert!(number(&json, "native_context") >= 512);
}
