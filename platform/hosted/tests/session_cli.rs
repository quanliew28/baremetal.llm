//! `bmllm generate` and `chat` saved in one process and resumed in another.
//! Release builds only; missing models are skipped by name. Models are looked
//! for in `models/`, or in `BMLLM_MODELS_DIR`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SMOLLM: &str = "smollm2-135m-instruct-q4_0.gguf";
const OTHER: &str = "stories15M-q4_0.gguf";

const CONTEXT: [&str; 10] = [
    "--context-mode",
    "horizon",
    "--window",
    "192",
    "--context",
    "2048",
    "--experimental-context",
    "--no-tuned",
    "--print-token-ids",
    "--stop-at-eos",
];

fn model(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("BMLLM_MODELS_DIR").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"),
        PathBuf::from,
    );
    let path = dir.join(name);
    if cfg!(debug_assertions) || !path.exists() {
        println!("SKIPPED: {name}");
        return None;
    }
    Some(path)
}

/// An empty directory of the test's own.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bmllm-session-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Long enough that pages leave a window of 192 tokens.
fn prompt() -> String {
    "The history of the Roman Empire begins with a long story about the city and \
     its rulers, and the many wars that followed across the sea. "
        .repeat(16)
}

struct Ran {
    ok: bool,
    out: String,
    err: String,
}

fn bmllm(args: &[&str], input: &str) -> Ran {
    let mut child = Command::new(env!("CARGO_BIN_EXE_bmllm"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    Ran {
        ok: out.status.success(),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// `generate` on `model` with the context flags and `more`.
fn generate(model: &Path, n: u32, more: &[&str]) -> Ran {
    let n = n.to_string();
    let mut args = vec!["generate", "--model", model.to_str().unwrap(), "-n", &n];
    args.extend(CONTEXT);
    args.extend(more);
    bmllm(&args, "")
}

/// The token ids of every line that lists them.
fn ids(ran: &Ran) -> Vec<u32> {
    assert!(ran.ok, "{}", ran.err);
    ran.out
        .lines()
        .filter_map(|l| l.strip_prefix('[')?.strip_suffix(']'))
        .flat_map(|l| l.split(", ").filter_map(|t| t.parse().ok()))
        .collect()
}

fn refused(ran: Ran, why: &str) {
    assert!(!ran.ok, "{}", ran.out);
    assert!(ran.err.contains(why), "{}", ran.err);
}

/// Every file below `dir` with what it holds.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files(&path));
        } else {
            out.push((path.clone(), std::fs::read(path).unwrap()));
        }
    }
    out.sort();
    out
}

/// 30 tokens in one run, then 10, 10 and 10 in three processes.
fn continues(model: &Path, name: &str, extra: &[&str]) {
    let dir = scratch(name);
    let session = ["--session-dir", dir.to_str().unwrap(), "--session", "a"];
    let with = |more: &[&str]| -> Vec<String> {
        extra
            .iter()
            .chain(&session)
            .chain(more)
            .map(|s| s.to_string())
            .collect()
    };
    let run = |n, more: &[&str]| {
        let args = with(more);
        generate(
            model,
            n,
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        )
    };
    let prompt = prompt();
    let mut whole = vec!["-p", &prompt];
    whole.extend(extra);
    let want = ids(&generate(model, 30, &whole));
    assert_eq!(want.len(), 30);

    let first = run(10, &["-p", &prompt, "--save-session"]);
    let mut got = ids(&first);
    assert!(first.err.contains("not encrypted"), "{}", first.err);
    assert_eq!(first.err.matches("not encrypted").count(), 1);
    got.extend(ids(&run(10, &["--resume", "--save-session"])));

    // Resuming without saving reads and leaves every file as it was.
    let before = files(&dir);
    let last = run(10, &["--resume"]);
    got.extend(ids(&last));
    assert!(before == files(&dir), "a resume without save wrote");
    assert!(!last.err.contains("not encrypted"));
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_resumed_run_gives_the_same_tokens() {
    let Some(model) = model(SMOLLM) else { return };
    continues(&model, "ram", &[]);
}

#[test]
fn pages_in_files_stay_with_the_session() {
    let Some(model) = model(SMOLLM) else { return };
    let pages = scratch("context-dir");
    continues(&model, "files", &["--context-dir", pages.to_str().unwrap()]);
    let _ = std::fs::remove_dir_all(pages);
}

/// Changes one byte of the second part of a slot.
fn damage(dir: &Path, slot: char) {
    let session = std::fs::read_dir(dir.join("sessions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let part = session.join(format!("{slot}-00001.part"));
    let mut bytes = std::fs::read(&part).unwrap();
    bytes[100] ^= 1;
    std::fs::write(part, bytes).unwrap();
}

#[test]
fn damage_refusals_list_and_delete() {
    let Some(smollm) = model(SMOLLM) else { return };
    let dir = scratch("damage");
    let at = dir.to_str().unwrap();
    let session = |name: &'static str| ["--session-dir", at, "--session", name];
    let prompt = prompt();

    let mut save = vec!["-p", &prompt, "--save-session"];
    save.extend(session("a"));
    ids(&generate(&smollm, 5, &save));
    refused(generate(&smollm, 5, &save), "exists");
    let mut on = session("a").to_vec();
    on.extend(["--resume", "--save-session"]);
    let second = ids(&generate(&smollm, 5, &on));

    let mut resume = session("a").to_vec();
    resume.push("--resume");
    let mut other_window = resume.clone();
    other_window.extend(["--window", "256"]);
    refused(generate(&smollm, 5, &other_window), "another configuration");
    if let Some(other) = model(OTHER) {
        refused(generate(&other, 5, &resume), "another model");
    }

    // The first save is slot a, the second slot b.
    damage(&dir, 'b');
    let again = generate(&smollm, 5, &resume);
    assert_eq!(ids(&again), second);
    assert!(again.err.contains("damaged"), "{}", again.err);
    damage(&dir, 'a');
    refused(generate(&smollm, 5, &resume), "no generation is whole");

    let mut full = session("b").to_vec();
    full.extend(["-p", "hi", "--save-session", "--context-mode", "full"]);
    refused(generate(&smollm, 5, &full), "add --context-mode");

    let listed = bmllm(&["session", "list", "--session-dir", at], "");
    assert!(listed.ok && listed.out.contains("no saved sessions"));
    let gone = bmllm(
        &["session", "delete", "--session-dir", at, "--session", "a"],
        "",
    );
    assert!(gone.ok, "{}", gone.err);
    assert!(files(&dir).is_empty());
    refused(generate(&smollm, 5, &resume), "no saved session");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_resumed_chat_answers_as_one_chat_does() {
    let Some(smollm) = model(SMOLLM) else { return };
    let dir = scratch("chat");
    let at = dir.to_str().unwrap();
    let chat = |input: &str, more: &[&str]| {
        let mut args = vec!["chat", "--model", smollm.to_str().unwrap(), "-n", "12"];
        args.extend(CONTEXT.iter().filter(|a| **a != "--stop-at-eos"));
        args.extend(more);
        bmllm(&args, input)
    };
    let (one, two) = ("Hello, what is Rome?\n", "And Paris?\n");
    let want = ids(&chat(&format!("{one}{two}"), &[]));
    let session = ["--session-dir", at, "--session", "c"];
    let mut save = session.to_vec();
    save.push("--save-session");
    let mut got = ids(&chat(one, &save));
    let listed = bmllm(&["session", "list", "--session-dir", at], "");
    assert!(listed.out.starts_with("c generation=1 "), "{}", listed.out);
    let mut resume = session.to_vec();
    resume.push("--resume");
    got.extend(ids(&chat(two, &resume)));
    assert_eq!(got, want);
    let _ = std::fs::remove_dir_all(dir);
}
