//! Saving and restoring through the calls the app makes. Run in release:
//!
//! BMLLM_TEST_MODELS=<dir> cargo test --release --test saved
//!
//! Skipped where the model is not there.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bmllm_android::{
    apply_context, checkpoint_context, create_context_session, delete_saved, forget_context,
    list_saved, reset, restore_context, save_context, set_template_history, set_thinking,
    HostOptions, ModelHandle, SessionHandle,
};

const MODEL: &str = "smollm2-135m-instruct-q4_0.gguf";
const OTHER: &str = "smollm2-135m-instruct-q8_0.gguf";
const QWEN: &str = "qwen3.5-0.8b-q4_0.gguf";
const CONTEXT: usize = 512;

const SHORT: &str = "preset=sliding\ncontext-length=2048\nwindow=192\nsinks=16";
const PAGED: &str = "preset=horizon\ncontext-length=2048\nwindow=192\npage-size=64\nsinks=16\ntop-k-pages=2\nfactual=orbital";

fn model(name: &str) -> Option<Arc<ModelHandle>> {
    let dir = std::env::var_os("BMLLM_TEST_MODELS")
        .map_or_else(|| PathBuf::from("../../models"), PathBuf::from);
    let path = dir.join(name);
    if cfg!(debug_assertions) || !path.exists() {
        println!("SKIPPED: {name} (release builds with the model only)");
        return None;
    }
    Some(Arc::new(
        bmllm_android::open_model(path.to_str().unwrap()).unwrap(),
    ))
}

/// A files directory of its own, removed at the end.
struct Files(HostOptions);

impl Files {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("bmllm-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Files(HostOptions {
            files_dir: dir.to_str().unwrap().to_string(),
            consent: true,
            ..HostOptions::default()
        })
    }

    fn saved(&self) -> PathBuf {
        Path::new(&self.0.files_dir).join("saved-sessions")
    }

    fn ids(&self) -> Vec<String> {
        let json = list_saved(&self.0.files_dir);
        json.split("\"id\":\"")
            .skip(1)
            .map(|s| s[..16].to_string())
            .collect()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0.files_dir);
    }
}

fn open(model: &Arc<ModelHandle>, choice: &str, host: &HostOptions) -> Box<SessionHandle> {
    create_context_session(Arc::clone(model), CONTEXT, 4, "aarch64", choice, host).unwrap()
}

fn say(session: &SessionHandle, prompt: &str) -> Vec<u32> {
    let mut out = Vec::new();
    bmllm_android::generate_greedy(session, prompt, 24, &mut out).unwrap();
    out
}

fn story() -> String {
    "Tell me a long story about a lighthouse keeper and the sea, with many details. ".repeat(8)
}

const FACT: &str = "My locker code is 4471.";
const NEXT: [&str; 2] = ["What is my locker code?", "And what did the keeper see?"];

fn begin(session: &SessionHandle) {
    say(session, FACT);
    say(session, &story());
    say(session, &story());
}

fn go_on(session: &SessionHandle) -> Vec<Vec<u32>> {
    NEXT.iter().map(|p| say(session, p)).collect()
}

/// Saves after three turns, throws every handle away, restores into new ones
/// and compares with a run that was never interrupted.
fn round_trip(name: &str, choice: &str, files_in_pages: bool) {
    let Some(first) = model(MODEL) else { return };
    let files = Files::new(name);
    let choice = if files_in_pages {
        format!("{choice}\ncontext-storage=file")
    } else {
        choice.to_string()
    };

    let straight = open(&first, &choice, &files.0);
    begin(&straight);
    let want = go_on(&straight);
    drop(straight);

    let session = open(&first, &choice, &files.0);
    begin(&session);
    let saved = save_context(&session, "[\"hello \\\"you\\\"\"]", &files.0).unwrap();
    assert!(saved.contains("\"bytes\":"), "{saved}");
    drop(session);
    drop(first);
    let id = files.ids().pop().expect("one saved session");

    for round in 0..2 {
        let again = model(MODEL).unwrap();
        let session = open(&again, "", &files.0);
        let answer = restore_context(&session, &id, &files.0).unwrap();
        assert!(
            answer.contains(r#""chat":"[\"hello \\\"you\\\"\"]""#),
            "{answer}"
        );
        assert_eq!(go_on(&session), want, "{name} round {round}");
        // Back to the save in the same handle, over the pages just written.
        restore_context(&session, &id, &files.0).unwrap();
        assert_eq!(go_on(&session), want, "{name} restored twice");
    }
    if files_in_pages {
        let pages = files.saved().join(format!("s{id}")).join("pages");
        assert!(std::fs::read_dir(pages).unwrap().count() > 0);
    }
}

#[test]
fn a_sliding_window_session_goes_on_as_it_would_have() {
    round_trip("sliding", SHORT, false);
}

#[test]
fn pages_in_memory_and_records_go_on_as_they_would_have() {
    round_trip("paged", PAGED, false);
}

#[test]
fn pages_in_files_are_held_and_go_on_as_they_would_have() {
    round_trip("files", PAGED, true);
}

#[test]
fn a_thinking_model_keeps_its_history_policy_and_checkpoint() {
    let Some(model) = model(QWEN) else { return };
    let files = Files::new("qwen");
    let start = |s: &SessionHandle| {
        set_thinking(s, true).unwrap();
        set_template_history(s, true).unwrap();
        say(s, "Name three colours.");
        say(s, "Which of them is warm?");
    };
    let straight = open(&model, SHORT, &files.0);
    start(&straight);
    let want = go_on(&straight);
    let session = open(&model, SHORT, &files.0);
    start(&session);
    save_context(&session, "[]", &files.0).unwrap();
    let restored = open(&model, "", &files.0);
    let answer = restore_context(&restored, &files.ids()[0], &files.0).unwrap();
    assert!(
        answer.contains("\"thinking\":true,\"template_history\":true"),
        "{answer}"
    );
    assert_eq!(go_on(&restored), want);
}

#[test]
fn refusals_are_named_and_change_nothing() {
    let Some(first) = model(MODEL) else { return };
    let files = Files::new("refused");
    let off = HostOptions {
        consent: false,
        ..files.0.clone()
    };
    let error = |r: Result<String, String>, name: &str| {
        let e = r.unwrap_err();
        assert!(e.starts_with(name), "{e}");
    };

    let full = open(&first, "", &files.0);
    say(&full, "Hello.");
    error(save_context(&full, "[]", &files.0), "FullCache");
    apply_context(&full, CONTEXT, "preset=full", &files.0).unwrap();
    error(save_context(&full, "[]", &files.0), "FullCache");

    let session = open(&first, SHORT, &files.0);
    say(&session, FACT);
    error(save_context(&session, "[]", &off), "ConsentNeeded");
    assert!(!files.saved().exists() || files.ids().is_empty());
    save_context(&session, "[]", &files.0).unwrap();
    let id = files.ids()[0].clone();
    error(restore_context(&session, &id, &off), "ConsentNeeded");
    error(
        restore_context(&session, "0000000000000001", &files.0),
        "NotFound",
    );
    error(restore_context(&session, "../x", &files.0), "NotFound");

    let other = model(OTHER);
    if let Some(other) = other {
        let s = open(&other, SHORT, &files.0);
        error(restore_context(&s, &id, &files.0), "OtherModel");
    }

    // A changed byte in the saved file; the session that tried stays as it was.
    let part = files.saved().join(format!("s{id}")).join("a-00000.part");
    let mut bytes = std::fs::read(&part).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(&part, bytes).unwrap();
    let want = {
        let s = open(&first, SHORT, &files.0);
        say(&s, FACT);
        say(&s, NEXT[0])
    };
    error(restore_context(&session, &id, &files.0), "Damaged");
    assert_eq!(say(&session, NEXT[0]), want);
}

#[test]
fn each_conversation_has_its_own_save_and_deleting_one_leaves_the_rest() {
    let Some(model) = model(MODEL) else { return };
    let files = Files::new("delete");
    let choice = format!("{PAGED}\ncontext-storage=file");
    let session = open(&model, &choice, &files.0);
    begin(&session);
    save_context(&session, "[]", &files.0).unwrap();
    let first = files.ids()[0].clone();
    // A new chat in the same session does not write over the save.
    reset(&session).unwrap();
    say(&session, "Another conversation.");
    say(&session, &story());
    save_context(&session, "[]", &files.0).unwrap();
    assert_eq!(files.ids().len(), 2);
    let second = files.ids().into_iter().find(|i| *i != first).unwrap();

    delete_saved(&files.0.files_dir, &first).unwrap();
    assert_eq!(files.ids(), std::slice::from_ref(&second));
    let restored = open(&model, "", &files.0);
    restore_context(&restored, &second, &files.0).unwrap();
    drop(restored);

    // Forgetting takes the saved session of this conversation along.
    forget_context(&session).unwrap();
    assert!(files.ids().is_empty());
    drop(session);
    let left = std::fs::read_dir(files.saved()).unwrap().count();
    assert_eq!(left, 0, "page files stayed");
}

#[test]
fn checkpoints_come_only_when_chosen_and_after_enough_tokens() {
    let Some(model) = model(MODEL) else { return };
    let files = Files::new("auto");
    let manual = open(&model, SHORT, &files.0);
    say(&manual, &story());
    assert_eq!(checkpoint_context(&manual, "[]", &files.0).unwrap(), "");

    let auto = format!("{SHORT}\npersistence=automatic\ncheckpoint-interval=64");
    let session = open(&model, &auto, &files.0);
    say(&session, "Hi.");
    assert_eq!(checkpoint_context(&session, "[]", &files.0).unwrap(), "");
    assert!(files.ids().is_empty());
    say(&session, &story());
    assert_ne!(checkpoint_context(&session, "[]", &files.0).unwrap(), "");
    assert_eq!(checkpoint_context(&session, "[]", &files.0).unwrap(), "");
    assert_eq!(files.ids().len(), 1);
}

#[test]
fn pages_opened_without_consent_ask_for_a_reopen() {
    let Some(model) = model(MODEL) else { return };
    let files = Files::new("reopen");
    let off = HostOptions {
        consent: false,
        ..files.0.clone()
    };
    let choice = format!("{PAGED}\ncontext-storage=file");
    let session = open(&model, &choice, &off);
    begin(&session);
    let e = save_context(&session, "[]", &files.0).unwrap_err();
    assert!(e.starts_with("ReopenNeeded"), "{e}");
    apply_context(&session, CONTEXT, &choice, &files.0).unwrap();
    save_context(&session, "[]", &files.0).unwrap();
}
