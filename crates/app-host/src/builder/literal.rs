//! Exact commands for existing apps. Ambiguous requests go to the model.
//! Only locally enumerated indices/options and validated literals enter edits.
use super::*;
use alloc::vec;

pub(super) fn plan(app: &App, request: &str, edits: bool) -> Option<Vec<(String, String)>> {
    let text = request.trim().trim_end_matches(['.', '!']);
    let lower = text.to_ascii_lowercase();
    let prefix = if lower.starts_with("please ") { 7 } else { 0 };
    let text = &text[prefix..];
    let lower = &lower[prefix..];
    if edits {
        for command in [
            "rename this app to ",
            "rename the app to ",
            "call this app ",
            "name this app ",
            "rename app to ",
        ] {
            if let Some(rest) = lower.strip_prefix(command) {
                let title = text[command.len()..].trim_matches('"');
                if title.is_empty()
                    || title.len() > WORDS
                    || rest.contains(" and ")
                    || !title
                        .chars()
                        .all(|c| c.is_alphanumeric() || " -_'".contains(c))
                {
                    return None;
                }
                return Some(vec![(
                    format!("rename_app \"{title}\"\n"),
                    format!("rename \"{title}\""),
                )]);
            }
        }
    }
    let lower = lower
        .strip_prefix("make ")
        .or_else(|| lower.strip_prefix("paint "))
        .unwrap_or(lower);
    let lower = lower.strip_prefix("the ").unwrap_or(lower);
    let widgets = numbered(app);
    let (targets, opts): (Vec<_>, _) = if let Some((label, opts)) = lower.split_once(" button ") {
        let targets: Vec<_> = widgets
            .iter()
            .filter(|(_, w)| {
                w.strip_prefix("button(\"")
                    .and_then(|s| s.split_once('"'))
                    .is_some_and(|(name, _)| name.eq_ignore_ascii_case(label))
            })
            .collect();
        if targets.len() != 1 {
            return None;
        }
        (targets, opts)
    } else {
        let (kind, opts) = lower.split_once(' ')?;
        let kind = match kind {
            "buttons" => "button",
            "text" => "text(",
            _ => return None,
        };
        (
            widgets
                .iter()
                .filter(|(_, w)| w.starts_with(kind))
                .collect(),
            opts,
        )
    };
    if targets.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    let opts = opts.strip_prefix("should be ").unwrap_or(opts);
    for opt in opts.split(" and ") {
        let (key, value) = if SIZES.contains(&opt) {
            ("size", opt)
        } else {
            ("color", COLORS.iter().find(|c| c.0 == opt)?.1)
        };
        if out
            .iter()
            .any(|(_, desc): &(String, String)| desc.starts_with(key))
        {
            return None;
        }
        let mut change = String::new();
        for (index, _) in &targets {
            let _ = writeln!(change, "set_option {index} {key}=\"{value}\"");
        }
        out.push((change, format!("{key} {opt}")));
    }
    Some(out)
}
