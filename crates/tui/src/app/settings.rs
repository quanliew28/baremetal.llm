//! The settings that the Config screen and the web page share: one list says
//! what each is called, which values it takes and whether it works now, so the
//! two cannot differ. The page sets values; the screen steps through the same.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use super::web::quote;
use super::{App, FontChoice, Setting, Settings};
use crate::power::{Profile, SCREEN_MINUTES};
use crate::render::ThemeId;

/// Which values a setting takes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Takes {
    /// From, to and step, in hundredths.
    Hundredths(i32, i32, i32),
    /// One of these.
    OneOf(&'static [usize]),
    /// Any whole number.
    Number,
    Switch,
    /// One to as many as the phone and engine have.
    Workers,
    /// One of the names that [`App::choices`] makes.
    Named,
}

#[derive(Debug)]
pub(crate) struct Item {
    pub setting: Setting,
    pub id: &'static str,
    /// The heading over it on the screen, if it is the first there.
    pub heading: &'static str,
    /// Its name on the screen.
    pub label: &'static str,
    pub group: &'static str,
    pub name: &'static str,
    pub help: &'static str,
    pub takes: Takes,
}

const REPLIES: &str = "Replies";
const ENGINE: &str = "Engine";
const SCREEN: &str = "Screen and typing";
const POWER: &str = "Power";
const OTHERS: &str = "Other programs";

/// In the order of the screen.
pub(crate) const ITEMS: [Item; 19] = [
    Item {
        setting: Setting::Temperature,
        id: "temperature",
        heading: "SAMPLING",
        label: "temperature",
        group: REPLIES,
        name: "Temperature",
        help: "0 always takes the likeliest word. Higher is more varied.",
        takes: Takes::Hundredths(0, 200, 5),
    },
    Item {
        setting: Setting::TopK,
        id: "top_k",
        heading: "",
        label: "top-k",
        group: REPLIES,
        name: "Top-k",
        help: "Choose among this many of the likeliest words. 0: no limit.",
        takes: Takes::OneOf(&[0, 1, 5, 10, 20, 40, 100, 200]),
    },
    Item {
        setting: Setting::TopP,
        id: "top_p",
        heading: "",
        label: "top-p",
        group: REPLIES,
        name: "Top-p",
        help: "Choose among the words that make up this share of the likelihood.",
        takes: Takes::Hundredths(5, 100, 5),
    },
    Item {
        setting: Setting::Seed,
        id: "seed",
        heading: "",
        label: "seed",
        group: REPLIES,
        name: "Seed",
        help: "The same seed and settings give the same reply.",
        takes: Takes::Number,
    },
    Item {
        setting: Setting::ContextLen,
        id: "context_len",
        heading: "ENGINE",
        label: "context length",
        group: ENGINE,
        name: "Context length",
        help: "How many tokens of the chat the model can see.",
        takes: Takes::OneOf(&[128, 256, 512, 1024, 2048, 4096, 8192]),
    },
    Item {
        setting: Setting::MaxNewTokens,
        id: "max_new_tokens",
        heading: "",
        label: "max new tokens",
        group: REPLIES,
        name: "Longest reply",
        help: "In tokens.",
        takes: Takes::OneOf(&[16, 32, 64, 128, 256, 512, 1024, 2048]),
    },
    Item {
        setting: Setting::Workers,
        id: "workers",
        heading: "",
        label: "workers",
        group: ENGINE,
        name: "Workers",
        help: "Processor cores used for a reply.",
        takes: Takes::Workers,
    },
    Item {
        setting: Setting::Backend,
        id: "backend",
        heading: "",
        label: "backend",
        group: ENGINE,
        name: "Backend",
        help: "What does the calculations.",
        takes: Takes::Named,
    },
    Item {
        setting: Setting::Theme,
        id: "theme",
        heading: "DISPLAY",
        label: "theme",
        group: SCREEN,
        name: "Theme",
        help: "",
        takes: Takes::Named,
    },
    Item {
        setting: Setting::Font,
        id: "font",
        heading: "",
        label: "font",
        group: SCREEN,
        name: "Font",
        help: "",
        takes: Takes::Named,
    },
    Item {
        setting: Setting::TelemetryRefresh,
        id: "telemetry_refresh_ms",
        heading: "",
        label: "telemetry refresh",
        group: SCREEN,
        name: "Telemetry refresh",
        help: "How often the phone reads its speed, memory and heat.",
        takes: Takes::OneOf(&[100, 250, 500, 1000, 2000]),
    },
    Item {
        setting: Setting::PacingInterval,
        id: "pacing_interval_s",
        heading: "THERMAL",
        label: "pacing interval",
        group: POWER,
        name: "Cooling pause",
        help: "The wait after a reply when the phone is warm. The heat limits stay on whatever this is.",
        takes: Takes::OneOf(&[0, 5, 10, 30, 60, 120, 300]),
    },
    Item {
        setting: Setting::KeyboardLargeTargets,
        id: "keyboard_large_targets",
        heading: "INPUT",
        label: "large keyboard targets",
        group: SCREEN,
        name: "Large keyboard keys",
        help: "",
        takes: Takes::Switch,
    },
    Item {
        setting: Setting::SplitPane,
        id: "split_pane",
        heading: "",
        label: "split pane (landscape)",
        group: SCREEN,
        name: "Split view",
        help: "Two panes when the phone is on its side.",
        takes: Takes::Switch,
    },
    Item {
        setting: Setting::Thinking,
        id: "thinking",
        heading: "CHAT",
        label: "thinking (reasoning)",
        group: REPLIES,
        name: "Thinking",
        help: "The model reasons before it answers. Off again after a restart.",
        takes: Takes::Switch,
    },
    Item {
        setting: Setting::ThinkingHistory,
        id: "thinking_history",
        heading: "",
        label: "thinking history",
        group: REPLIES,
        name: "Thinking history",
        help: "What the model sees of its earlier replies.",
        takes: Takes::Named,
    },
    Item {
        setting: Setting::PowerProfile,
        id: "power_profile",
        heading: "POWER",
        label: "profile",
        group: POWER,
        name: "Power profile",
        help: "Sets workers, screen blank and telemetry refresh together.",
        takes: Takes::Named,
    },
    Item {
        setting: Setting::ScreenBlank,
        id: "screen_minutes",
        heading: "",
        label: "screen blank",
        group: POWER,
        name: "Screen blank",
        help: "Minutes without a touch until the screen dims. After twice that it is black.",
        takes: Takes::OneOf(&SCREEN_BLANK),
    },
    Item {
        setting: Setting::Api,
        id: "api",
        heading: "OTHER PROGRAMS",
        label: "openai-compatible api",
        group: OTHERS,
        name: "OpenAI-compatible API",
        help: "Programs with a key may use the model. Make the key on the page over the cable. Off again after a restart.",
        takes: Takes::Switch,
    },
];

const SCREEN_BLANK: [usize; SCREEN_MINUTES.len()] = {
    let mut out = [0; SCREEN_MINUTES.len()];
    let mut i = 0;
    while i < out.len() {
        out[i] = SCREEN_MINUTES[i] as usize;
        i += 1;
    }
    out
};

/// The values of a setting that takes one of a list; empty for the others.
pub(super) fn values(setting: Setting) -> &'static [usize] {
    let takes = ITEMS.iter().find(|i| i.setting == setting);
    match takes.map(|i| i.takes) {
        Some(Takes::OneOf(values)) => values,
        _ => &[],
    }
}

const NOT_ONE: &str = "Not one of the values it can have.";
const NO_THINKING: &str = "This model cannot think.";
const NO_API: &str = "It needs the web page over the cable.";
const CUSTOM: &str = "custom";

/// Why nothing was changed; and why for single settings, by their names.
#[derive(Debug, Default)]
struct Refused {
    all: String,
    each: BTreeMap<String, String>,
}

impl Refused {
    fn json(&self) -> String {
        let mut out = String::from("{\"error\":");
        quote(&mut out, &self.all);
        out.push_str(",\"errors\":{");
        for (i, (id, why)) in self.each.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            quote(&mut out, id);
            out.push(':');
            quote(&mut out, why);
        }
        out.push_str("}}");
        out
    }
}

fn whole(text: &str) -> Result<usize, String> {
    // `parse` takes a plus sign.
    match text.bytes().all(|b| b.is_ascii_digit()) {
        true => text.parse().map_err(|_| "Not a number it can have.".into()),
        false => Err("Not a whole number.".into()),
    }
}

fn switch(text: &str) -> Result<bool, String> {
    match text {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err("Either on or off.".into()),
    }
}

fn hundredths(value: f32) -> i32 {
    (value * 100.0 + 0.5) as i32
}

impl App {
    /// Why a setting cannot be changed at all now.
    fn setting_away(&self, setting: Setting) -> Option<&'static str> {
        if setting == Setting::Api && !self.api_offered {
            return Some(NO_API);
        }
        let thinks = matches!(setting, Setting::Thinking | Setting::ThinkingHistory);
        (thinks && !self.model_supports_thinking()).then_some(NO_THINKING)
    }

    /// Value and name of all that a setting with names can be.
    fn choices(&self, setting: Setting) -> Vec<(String, String)> {
        let same = |name: &str| (name.to_owned(), name.to_owned());
        match setting {
            Setting::Backend => {
                let engine = self.cfg.engine();
                engine.map_or_else(Vec::new, |e| {
                    let names = e.backends().iter().enumerate();
                    names.map(|(i, n)| (i.to_string(), n.to_string())).collect()
                })
            }
            Setting::Theme => ThemeId::ALL.iter().map(|t| same(t.name())).collect(),
            Setting::Font => FontChoice::ALL.iter().map(|f| same(f.as_str())).collect(),
            Setting::PowerProfile => Profile::ALL.iter().map(|p| same(p.name())).collect(),
            Setting::ThinkingHistory => alloc::vec![
                ("generated".into(), "As it was written".into()),
                ("template".into(), "As the model's template has it".into()),
            ],
            _ => Vec::new(),
        }
    }

    /// The value as the page has it.
    fn setting_value(&self, setting: Setting) -> String {
        let s = &self.settings;
        let on = |v| String::from(if v { "on" } else { "off" });
        match setting {
            Setting::Temperature => format!("{:.2}", s.temperature),
            Setting::TopK => s.top_k.to_string(),
            Setting::TopP => format!("{:.2}", s.top_p),
            Setting::Seed => s.seed.to_string(),
            Setting::ContextLen => s.context_len.to_string(),
            Setting::MaxNewTokens => s.max_new_tokens.to_string(),
            Setting::Workers => s.workers.to_string(),
            Setting::Backend => s.backend.to_string(),
            Setting::Theme => s.theme.name().into(),
            Setting::Font => s.font.as_str().into(),
            Setting::TelemetryRefresh => s.telemetry_refresh_ms.to_string(),
            Setting::PacingInterval => s.pacing_interval_s.to_string(),
            Setting::KeyboardLargeTargets => on(s.keyboard_large_targets),
            Setting::SplitPane => on(s.split_pane),
            Setting::Thinking => on(s.thinking),
            Setting::ThinkingHistory => match s.template_history {
                true => "template".into(),
                false => "generated".into(),
            },
            Setting::PowerProfile => self.power_profile().map_or(CUSTOM, |p| p.name()).into(),
            Setting::ScreenBlank => s.screen_minutes.to_string(),
            Setting::Api => on(s.api),
            _ => String::new(),
        }
    }

    /// Why nothing can be changed from the page now.
    fn settings_locked(&self) -> Option<&'static str> {
        if self.ending {
            Some("The phone is about to restart.")
        } else if self.is_generating() || self.api_user_busy() || self.speaking {
            Some("The phone is busy. Wait until the reply is finished.")
        } else {
            None
        }
    }

    /// The settings for the page, as JSON. Every value is text.
    pub fn web_settings(&self) -> String {
        let mut out = String::from("{\"locked\":");
        match self.settings_locked() {
            Some(why) => quote(&mut out, why),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"reboot\":{},\"settings\":[",
            self.cfg.allow_reboot && !self.ending
        );
        for (i, item) in ITEMS.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            self.write_item(&mut out, item);
        }
        out.push_str("]}");
        out
    }

    fn write_item(&self, out: &mut String, item: &Item) {
        let value = self.setting_value(item.setting);
        for (key, text) in [
            ("{\"id\":", item.id),
            (",\"group\":", item.group),
            (",\"name\":", item.name),
            (",\"help\":", item.help),
            (",\"value\":", &value),
        ] {
            out.push_str(key);
            quote(out, text);
        }
        out.push_str(",\"why\":");
        match self.setting_away(item.setting) {
            Some(why) => quote(out, why),
            None => out.push_str("null"),
        }
        let pauses = matches!(
            item.setting,
            Setting::ContextLen | Setting::Workers | Setting::Backend | Setting::PowerProfile
        );
        let _ = write!(out, ",\"pauses\":{pauses},\"kind\":");
        let mut options = match item.takes {
            Takes::Hundredths(from, to, step) => {
                let part = |n: i32| format!("{}.{:02}", n / 100, n % 100);
                let (from, to, step) = (part(from), part(to), part(step));
                let _ = write!(
                    out,
                    "\"range\",\"min\":\"{from}\",\"max\":\"{to}\",\"step\":\"{step}\"}}"
                );
                return;
            }
            Takes::Workers => {
                let most = self.worker_limit();
                let _ = write!(
                    out,
                    "\"range\",\"min\":\"1\",\"max\":\"{most}\",\"step\":\"1\"}}"
                );
                return;
            }
            Takes::Number => return out.push_str("\"number\"}"),
            Takes::Switch => return out.push_str("\"switch\"}"),
            Takes::Named => self.choices(item.setting),
            Takes::OneOf(values) => values
                .iter()
                .map(|v| (v.to_string(), amount(item.setting, *v)))
                .collect(),
        };
        // It may have a value that the lists do not have, from the boot.
        if !options.iter().any(|(v, _)| *v == value) {
            options.push((value.clone(), value));
        }
        out.push_str("\"choice\",\"options\":[");
        for (i, (value, name)) in options.iter().enumerate() {
            out.push_str(if i > 0 { ",[" } else { "[" });
            quote(out, value);
            out.push(',');
            quote(out, name);
            out.push(']');
        }
        out.push_str("]}");
    }

    /// Writes `text` into `next` if the setting takes it.
    fn put(&self, next: &mut Settings, item: &Item, text: &str) -> Result<(), String> {
        if let Some(why) = self.setting_away(item.setting) {
            return Err(why.into());
        }
        if text == self.setting_value(item.setting) {
            return Ok(());
        }
        let mut number = 0;
        match item.takes {
            Takes::Hundredths(from, to, step) => {
                let value: f32 = text.parse().map_err(|_| "Not a number.")?;
                let n = hundredths(value);
                let off = value * 100.0 - n as f32;
                // Also refuses what is not a number.
                if !(-0.01..=0.01).contains(&off) || !(from..=to).contains(&n) || n % step != 0 {
                    return Err(format!(
                        "From {}.{:02} to {}.{:02} in steps of 0.{step:02}.",
                        from / 100,
                        from % 100,
                        to / 100,
                        to % 100
                    ));
                }
                let value = n as f32 / 100.0;
                match item.setting {
                    Setting::Temperature => next.temperature = value,
                    _ => next.top_p = value,
                }
                return Ok(());
            }
            Takes::OneOf(values) => {
                number = whole(text)?;
                if !values.contains(&number) {
                    return Err(NOT_ONE.into());
                }
            }
            Takes::Workers => {
                number = whole(text)?;
                let most = self.worker_limit();
                if !(1..=most).contains(&number) {
                    return Err(format!("From 1 to {most}."));
                }
            }
            Takes::Number => {
                whole(text)?;
                next.seed = text.parse().map_err(|_| "That is too large.")?;
                return Ok(());
            }
            Takes::Named => {
                let choices = self.choices(item.setting);
                number = choices.iter().position(|(v, _)| v == text).ok_or(NOT_ONE)?;
            }
            Takes::Switch => {}
        }
        match item.setting {
            Setting::TopK => next.top_k = number,
            Setting::ContextLen => next.context_len = number,
            Setting::MaxNewTokens => next.max_new_tokens = number,
            Setting::Workers => next.workers = number,
            Setting::Backend => next.backend = number,
            Setting::Theme => next.theme = ThemeId::ALL[number],
            Setting::Font => next.font = FontChoice::ALL[number],
            // All of the lists are far below 32 bits.
            Setting::TelemetryRefresh => next.telemetry_refresh_ms = number as u32,
            Setting::PacingInterval => next.pacing_interval_s = number as u32,
            Setting::ScreenBlank => next.screen_minutes = number as u32,
            Setting::KeyboardLargeTargets => next.keyboard_large_targets = switch(text)?,
            Setting::SplitPane => next.split_pane = switch(text)?,
            Setting::Api => next.api = switch(text)?,
            Setting::Thinking => next.thinking = switch(text)?,
            Setting::ThinkingHistory => next.template_history = number == 1,
            Setting::PowerProfile => {
                let values = Profile::ALL[number].values(self.worker_limit());
                next.workers = values.workers;
                next.screen_minutes = values.screen_minutes;
                next.telemetry_refresh_ms = values.telemetry_ms;
            }
            _ => return Err(NOT_ONE.into()),
        }
        Ok(())
    }

    /// Sets what the page sent, lines of `id=value`: all of it or, on an
    /// error, nothing. Answers with [`Self::web_settings`]; an error is JSON
    /// too, with the reasons in `errors` by the settings' names.
    pub fn web_settings_change(&mut self, sent: &str) -> Result<String, String> {
        self.set_settings(sent).map_err(|r| r.json())?;
        Ok(self.web_settings())
    }

    fn set_settings(&mut self, sent: &str) -> Result<(), Refused> {
        if let Some(why) = self.settings_locked() {
            return Err(Refused {
                all: why.into(),
                ..Refused::default()
            });
        }
        // Steps made on the screen a moment ago come first.
        self.flush_config();
        let before = self.settings.clone();
        let mut next = before.clone();
        let mut refused = Refused::default();
        let mut wanted: BTreeMap<&str, &str> = BTreeMap::new();
        for line in sent.lines().filter(|l| !l.trim().is_empty()) {
            let (id, value) = line.split_once('=').unwrap_or((line, ""));
            let (id, value) = (id.trim(), value.trim());
            let why = if !ITEMS.iter().any(|i| i.id == id) {
                "There is no such setting."
            } else if wanted.insert(id, value).is_some() {
                "It was sent twice."
            } else {
                continue;
            };
            refused.each.insert(id.into(), why.into());
        }
        // A profile first: what was chosen beside it is more exact.
        let profile = |i: &&Item| i.setting == Setting::PowerProfile;
        let others = ITEMS.iter().filter(|i| !profile(i));
        for item in ITEMS.iter().filter(profile).chain(others) {
            if let Some(value) = wanted.get(item.id) {
                if let Err(why) = self.put(&mut next, item, value) {
                    refused.each.insert(item.id.into(), why);
                }
            }
        }
        if !refused.each.is_empty() {
            refused.all = "Nothing was changed.".into();
            return Err(refused);
        }
        if next == before {
            return Ok(());
        }
        self.settings = next;
        if self.settings.engine_config() != before.engine_config() {
            let done = self.try_reconfigure(before.clone());
            if !done {
                return Err(self.refused_by_engine(before, &wanted));
            }
            self.sync_reconfig_notice();
        }
        self.settings_were_set(&before);
        let names: Vec<&str> = wanted.keys().copied().collect();
        self.push_log(&format!("settings: from the web page: {}", names.join(" ")));
        Ok(())
    }

    /// The engine did not take what it was given: all is as before.
    fn refused_by_engine(&mut self, before: Settings, wanted: &BTreeMap<&str, &str>) -> Refused {
        let status = self.reconfig_status.take();
        let pending = status.as_ref().is_some_and(|s| s.pending);
        let why = match status {
            // The screen would leave it waiting for a new chat. The page
            // promises that nothing is changed.
            Some(s) if s.pending => {
                "The chat does not fit in that context. Start a new chat first.".into()
            }
            Some(s) => s.message,
            None => "The engine refused it.".into(),
        };
        self.settings = before;
        self.dirty_full = true;
        let mut refused = Refused {
            all: "Nothing was changed.".into(),
            ..Refused::default()
        };
        let engine: Vec<&str> = ITEMS
            .iter()
            .filter(|i| {
                matches!(
                    i.setting,
                    Setting::Temperature
                        | Setting::TopK
                        | Setting::TopP
                        | Setting::Seed
                        | Setting::ContextLen
                        | Setting::MaxNewTokens
                        | Setting::Workers
                        | Setting::Backend
                        | Setting::PowerProfile
                )
            })
            .map(|i| i.id)
            .filter(|id| wanted.contains_key(id))
            .collect();
        match engine[..] {
            // Only one can be the reason.
            [one] => drop(refused.each.insert(one.into(), why)),
            _ if pending && wanted.contains_key("context_len") => {
                refused.each.insert("context_len".into(), why);
            }
            _ => refused.all = format!("Nothing was changed: {why}"),
        }
        refused
    }

    /// Does what goes with values that are not the engine's configuration.
    fn settings_were_set(&mut self, before: &Settings) {
        if self.settings.telemetry_refresh_ms != before.telemetry_refresh_ms {
            self.sampler
                .set_interval_ms(self.settings.telemetry_refresh_ms);
            self.sampler.reset();
        }
        if self.settings.theme != before.theme {
            self.rebuild_chat_grid();
        }
        if self.settings.thinking != before.thinking {
            let on = self.settings.thinking;
            if let Some(engine) = self.cfg.engine_mut() {
                engine.set_thinking(on);
            }
        }
        if self.settings.template_history != before.template_history {
            let policy = self.history_policy();
            if let Some(engine) = self.cfg.engine_mut() {
                engine.set_thinking_history(policy);
            }
        }
        self.persist_settings();
        self.dirty_full = true;
    }

    /// The page asked, after its person confirmed, for a restart.
    pub fn web_reboot(&mut self) -> Result<(), &'static str> {
        if !self.cfg.allow_reboot {
            return Err("This phone cannot restart itself.");
        }
        self.push_log("restart: asked for on the web page");
        self.system_request = Some(crate::input::SystemRequest::Reboot);
        Ok(())
    }
}

/// How the page names a value of a list.
fn amount(setting: Setting, value: usize) -> String {
    match (setting, value) {
        (Setting::TopK, 0) => "No limit".into(),
        (Setting::PacingInterval | Setting::ScreenBlank, 0) => "Off".into(),
        (Setting::ScreenBlank, 1) => "1 minute".into(),
        (Setting::ScreenBlank, m) => format!("{m} minutes"),
        (Setting::PacingInterval, s) => format!("{s} s"),
        (Setting::TelemetryRefresh, ms) => format!("{ms} ms"),
        (_, n) => n.to_string(),
    }
}
