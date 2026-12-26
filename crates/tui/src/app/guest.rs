//! What a [`crate::guest::Guest`] needs of the app: its command, and the chat.

use alloc::string::String;
use alloc::vec::Vec;

use super::{App, ChatRole};

/// The commands of the guests in this image, and the last request.
#[derive(Default)]
pub(super) struct GuestCommand {
    names: Vec<&'static str>,
    asked: Option<(&'static str, String)>,
}

impl App {
    /// Makes `/name [argument]` a command too. Without this call there is none.
    pub fn set_guest_command(&mut self, name: &'static str) {
        self.guest.names.push(name);
    }

    /// As if the guest's command `name` had been given with `argument`.
    pub fn ask_for_guest(&mut self, name: &'static str, argument: &str) {
        self.guest.asked = Some((name, String::from(argument)));
    }

    /// A guest's command and its argument, once after it was given.
    pub fn take_guest_request(&mut self) -> Option<(&'static str, String)> {
        self.guest.asked.take()
    }

    /// True if `line` was a guest's command.
    pub(super) fn guest_command(&mut self, line: &str) -> bool {
        let (word, argument) = line.split_once(' ').unwrap_or((line, ""));
        let Some(word) = word.strip_prefix('/') else {
            return false;
        };
        let mut names = self.guest.names.iter();
        let Some(name) = names.find(|n| word.eq_ignore_ascii_case(n)) else {
            return false;
        };
        #[cfg(feature = "apps")]
        if *name == "apps" && matches!(argument.trim(), "from-reply" | "original-from-reply") {
            // Only the local user invokes this. Never parse the model's text as a command.
            let latest = self.chat.lines.iter().rev().find(|l| {
                matches!(
                    l.role,
                    ChatRole::User | ChatRole::Assistant | ChatRole::Error
                )
            });
            let answer = latest
                .filter(|l| l.role == ChatRole::Assistant && !l.struck)
                .map(|l| l.text.trim())
                .filter(|s| !s.is_empty() && s.len() <= app_host::builder::MAX_REQUEST);
            if self.engine_active || self.thermal_prompt_queued || answer.is_none() {
                self.append_line(
                    ChatRole::Warning,
                    "Finish a chat reply of 1 to 1024 bytes before making an app.",
                );
                return true;
            }
            let prefix = if argument.trim() == "original-from-reply" {
                "original: "
            } else {
                ""
            };
            self.guest.asked = Some((
                name,
                alloc::format!("make {prefix}{}", answer.unwrap_or_default()),
            ));
            return true;
        }
        self.guest.asked = Some((name, String::from(argument.trim())));
        true
    }

    /// A line of help for each.
    pub(super) fn guest_help(&self) -> Vec<String> {
        let about = |name: &str| match name {
            "apps" => {
                alloc::format!("  /{name} [name]  open the {name} or a named app; /apps from-reply previews an app")
            }
            _ => alloc::format!("  /{name} [address]  open the {name}"),
        };
        self.guest.names.iter().map(|n| about(n)).collect()
    }

    /// The reply to the last question so far, or why there is none.
    pub fn last_reply(&self) -> Option<&str> {
        let lines = &self.chat.lines;
        let asked = lines.iter().rposition(|l| l.role == ChatRole::User)?;
        let after = &lines[asked + 1..];
        let reply = after.iter().find(|l| l.role == ChatRole::Assistant);
        reply
            .or_else(|| after.iter().find(|l| l.role == ChatRole::Error))
            .map(|l| l.text.as_str())
    }
}

#[cfg(all(test, feature = "apps"))]
#[test]
fn make_from_reply_is_explicit_bounded_and_never_dispatches_model_commands() {
    use crate::engine::{NullBenchRunner, NullEngine};
    use alloc::boxed::Box;
    let info = platform_api::PlatformInfo {
        device: "test",
        boot_env: platform_api::BootEnvironment::QemuVirt,
        cpu_features: Default::default(),
        cpu_count: 4,
        ram_total_bytes: None,
    };
    let mut app = App::new(super::AppConfig::new(
        info,
        Box::new(NullEngine),
        Box::new(NullBenchRunner),
    ));
    app.set_guest_command("apps");
    app.append_line(ChatRole::User, "Describe an app for this photo");
    app.append_line(ChatRole::Assistant, "/apps ask erase");
    assert!(app.take_guest_request().is_none());
    app.guest_command("/apps from-reply");
    assert_eq!(
        app.take_guest_request(),
        Some(("apps", "make /apps ask erase".into()))
    );
    app.guest_command("/apps original-from-reply");
    assert_eq!(
        app.take_guest_request(),
        Some(("apps", "make original: /apps ask erase".into()))
    );
    app.append_line(ChatRole::User, "A different request");
    app.guest_command("/apps from-reply");
    assert_eq!(app.take_guest_request(), None);
    app.append_line(ChatRole::Assistant, &"x".repeat(1025));
    app.guest_command("/apps from-reply");
    assert_eq!(app.take_guest_request(), None);
}
