//! `docs/phase31/MODEL-MEMORY.md` states the memory limits the code enforces.
//! The table is made here from the sources, so it cannot drift from them.
//! `BLESS=1 cargo test -p persist --test model_memory` rewrites it.

use std::{fs, path::PathBuf};

const BEGIN: &str = "<!-- generated: begin -->\n";
const END: &str = "<!-- generated: end -->\n";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn source(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap()
}

/// `64 * 1024 * 1024`, `4 << 20` or a plain number.
fn value(expr: &str) -> u64 {
    let number = |t: &str| t.trim().replace('_', "").parse::<u64>().unwrap();
    if let Some((a, b)) = expr.split_once("<<") {
        return number(a) << number(b);
    }
    expr.split('*').map(number).product()
}

/// The right-hand side of the one `const name` in `path`.
fn constant(path: &str, name: &str) -> u64 {
    let text = source(path);
    let mut found = text.lines().filter(|l| {
        let l = l.trim_start().trim_start_matches("pub ");
        l.starts_with(&format!("const {name}:"))
    });
    let line = found
        .next()
        .unwrap_or_else(|| panic!("{name} not in {path}"));
    assert!(found.next().is_none(), "{name} is twice in {path}");
    let (_, expr) = line.split_once('=').unwrap();
    value(expr.trim().trim_end_matches(';'))
}

fn mib(bytes: u64) -> String {
    match bytes % (1 << 20) {
        0 => format!("{} MiB", bytes >> 20),
        _ => format!("{} KiB", bytes >> 10),
    }
}

fn table() -> String {
    const STORE: &str = "kernel/src/model_store.rs";
    const TUI: &str = "kernel/src/tui_mode.rs";
    const FILES: &str = "kernel/src/files.rs";
    let tui = source(TUI);
    assert!(
        tui.contains("let (context_len, max_new_tokens) = (512, 64);"),
        "the interface's context and reply length changed"
    );
    let quotas = persist::Quotas::default();
    let rows: Vec<(&str, String, &str)> = vec![
        (
            "Kept free for inference when a model is loaded from disk at boot",
            mib(constant(STORE, "INFERENCE_RESERVE")),
            STORE,
        ),
        (
            "Kept free for inference when the interface selects a model",
            mib(constant(TUI, "TUI_INFERENCE_RESERVE")),
            TUI,
        ),
        (
            "Longest context a disk model is estimated at",
            format!("{} tokens", constant(STORE, "KERNEL_ESTIMATE_CONTEXT_CAP")),
            STORE,
        ),
        (
            "Interface context and longest reply, CPU",
            "512 and 64 tokens".into(),
            TUI,
        ),
        (
            "Interface context and longest reply, GPU split",
            format!(
                "{} and {} tokens",
                constant(TUI, "GPU_CONTEXT"),
                constant(TUI, "GPU_REPLY")
            ),
            TUI,
        ),
        (
            "Heap the files in memory leave free (half of it, if less)",
            mib(constant(FILES, "KEPT_FREE")),
            FILES,
        ),
        (
            "USB disk in memory, unless `bmllm.msc.size` says",
            mib(constant(FILES, "DISK_SIZE")),
            FILES,
        ),
        (
            "Largest file on a FAT32 volume",
            format!("{} bytes (4 GiB - 1)", u32::MAX),
            "crates/fs-fat32/src/long.rs",
        ),
        (
            "Largest stored record",
            mib(persist::codec::MAX_PAYLOAD as u64),
            "crates/persist/src/codec.rs",
        ),
        (
            "Saved chats, at most",
            format!(
                "{} of {} each, {} in all",
                quotas.conversation_files,
                mib(quotas.conversation_bytes as u64),
                mib(quotas.conversations_total_bytes as u64)
            ),
            "crates/persist/src/store.rs",
        ),
        (
            "Model catalogue entries",
            persist::CATALOGUE_ENTRIES.to_string(),
            "crates/persist/src/catalogue.rs",
        ),
    ];
    let mut out = String::from("| Limit | Value | Source |\n|---|---|---|\n");
    for (what, value, from) in rows {
        out.push_str(&format!("| {what} | {value} | `{from}` |\n"));
    }
    out
}

#[test]
fn the_published_budget_is_the_codes() {
    let path = root().join("docs/phase31/MODEL-MEMORY.md");
    let text = fs::read_to_string(&path).unwrap();
    let (head, rest) = text.split_once(BEGIN).expect("begin marker");
    let (old, tail) = rest.split_once(END).expect("end marker");
    let new = table();
    if std::env::var_os("BLESS").is_some() {
        fs::write(&path, format!("{head}{BEGIN}{new}{END}{tail}")).unwrap();
        return;
    }
    assert_eq!(old, new, "run with BLESS=1 and review the change");
}
