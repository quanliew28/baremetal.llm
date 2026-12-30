//! The session's context memory as the page shows it. The host makes the JSON
//! (`context_memory::panel_json`, the same model as the app's screen) and says
//! whether the choice can be changed.

use alloc::format;
use alloc::string::String;

use crate::json;

/// Who has the session.
pub trait Context {
    /// The panel now, as one JSON object.
    fn status(&mut self) -> String;

    /// Switch to `choice`, lines of `id=value`, keeping the session as it was
    /// on a failure. The text of an error is shown to the person.
    fn change(&mut self, choice: &str) -> Result<(), String> {
        let _ = choice;
        Err(String::from("Changing the context is not supported here."))
    }
}

/// `health`, an object, with the panel as its `context` member.
pub(crate) fn in_health(health: &str, context: Option<&str>) -> String {
    let Some(context) = context else {
        return health.into();
    };
    match health.trim_end().strip_suffix('}') {
        Some(open) if open.trim_start() != "{" => format!("{open},\"context\":{context}}}"),
        _ => format!("{{\"context\":{context}}}"),
    }
}

pub(crate) fn error(text: &str) -> String {
    format!("{{\"error\":{}}}", json::string(text))
}
