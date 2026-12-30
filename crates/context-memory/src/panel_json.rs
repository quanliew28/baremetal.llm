//! The Context Manager panel as JSON, and a choice read back from text, so the
//! app and the web page show and change the same model. Allocates.
//!
//! A choice is lines of `id=value`: `preset` first if present, then the ids of
//! [`Setting`].

use alloc::format;
use alloc::string::{String, ToString};
use core::fmt::Write;

use compute::kv::KvCodec;

use crate::caps::{check_all, validate, HostFacts, Refusal};
use crate::config::{
    ContextConfig, ContextPreset, FactualMemory, KvPrecision, ModelGeometry, Persistence,
    RetrievalPolicy, StorageBackend, PAGE_SIZES,
};
use crate::estimate::estimate;
use crate::metrics::ContextMetrics;
use crate::panel::{card, with_preset, Setting, SettingValue};
use crate::policy::NamedProfile;

/// Longest choice text read.
pub const MAX_CHOICE: usize = 4096;

/// What the panel is made of. `shown` is the choice being looked at, `active`
/// what the session runs.
#[derive(Debug)]
pub struct Panel<'a> {
    pub model: &'a str,
    pub shown: &'a ContextConfig,
    pub active: &'a ContextConfig,
    pub geometry: &'a ModelGeometry,
    pub host: &'a HostFacts,
    pub native: KvCodec,
    /// Tokens of history of the session, 0 without one.
    pub logical_tokens: u64,
    /// `None` for the full cache.
    pub metrics: Option<ContextMetrics>,
    pub resident_bytes: u64,
    pub decode_tok_s: Option<f32>,
    /// What this platform cannot do, besides what the model and machine refuse.
    pub platform_refusals: &'a [Refusal],
    /// Why saving and restoring a session is not offered.
    pub sessions_unavailable: &'a str,
    /// Why Auto chose what runs, if it did.
    pub auto_reason: Option<&'a str>,
    /// What a switch to `shown` does, in a sentence, and whether it loses
    /// anything. `None` when nothing would change.
    pub switch: Option<(&'a str, bool)>,
}

/// Reads `text` over `base`. `Err` names the line that was not understood.
pub fn read_choice(base: &ContextConfig, text: &str) -> Result<ContextConfig, String> {
    if text.len() > MAX_CHOICE {
        return Err("the choice is too long".to_string());
    }
    let mut c = *base;
    let lines = || text.lines().map(str::trim).filter(|l| !l.is_empty());
    let split = |line: &str| -> Result<(String, String), String> {
        line.split_once('=')
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .ok_or_else(|| format!("not id=value: {line}"))
    };
    // The preset sets the axes; what follows changes single ones.
    for line in lines() {
        let (id, value) = split(line)?;
        if id == "preset" {
            let preset =
                ContextPreset::parse(&value).ok_or_else(|| format!("unknown preset: {value}"))?;
            c = with_preset(&c, preset);
        }
    }
    for line in lines() {
        let (id, value) = split(line)?;
        if id == "preset" {
            continue;
        }
        let setting = Setting::parse(&id).ok_or_else(|| format!("unknown setting: {id}"))?;
        if !setting.set(&mut c, &value) {
            return Err(format!("not a value of {id}: {value}"));
        }
    }
    Ok(c)
}

fn value_of(s: Setting, c: &ContextConfig) -> String {
    match s.get(c) {
        SettingValue::Number(n) => n.to_string(),
        SettingValue::Choice(n) => n.into(),
    }
}

/// The text [`read_choice`] turns back into `c`.
pub fn write_choice(c: &ContextConfig) -> String {
    let mut out = format!("preset={}\n", c.preset.name());
    for &s in Setting::ALL {
        let _ = writeln!(out, "{}={}", s.id(), value_of(s, c));
    }
    out
}

fn string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn list<'s>(out: &mut String, names: impl Iterator<Item = &'s str>) {
    out.push('[');
    for (i, n) in names.enumerate() {
        if i > 0 {
            out.push(',');
        }
        string(out, n);
    }
    out.push(']');
}

/// The names a setting can take; `false` where it is a number.
fn choices(out: &mut String, s: Setting) -> bool {
    match s {
        Setting::Key | Setting::Value => list(out, KvPrecision::ALL.iter().map(|v| v.name())),
        Setting::Storage => list(out, StorageBackend::ALL.iter().map(|v| v.name())),
        Setting::Retrieval => list(out, RetrievalPolicy::ALL[1..].iter().map(|v| v.name())),
        Setting::Factual => list(out, FactualMemory::ALL.iter().map(|v| v.name())),
        Setting::Persistence => list(out, Persistence::ALL.iter().map(|v| v.name())),
        Setting::Page => {
            let sizes: alloc::vec::Vec<String> =
                PAGE_SIZES.iter().map(ToString::to_string).collect();
            list(out, sizes.iter().map(String::as_str));
        }
        _ => return false,
    }
    true
}

fn refusal(out: &mut String, r: &Refusal) {
    out.push_str("{\"axis\":");
    string(out, r.axis);
    out.push_str(",\"reason\":");
    string(out, r.reason);
    out.push_str(",\"remedy\":");
    string(out, r.remedy);
    out.push('}');
}

fn number(out: &mut String, n: Option<u64>) {
    match n {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

impl Panel<'_> {
    pub fn json(&self) -> String {
        let mut o = String::from("{\"version\":1,\"choice\":");
        string(&mut o, &write_choice(self.shown));
        o.push_str(",\"active_choice\":");
        string(&mut o, &write_choice(self.active));
        self.overview(&mut o);
        self.cards(&mut o);
        self.settings(&mut o);
        self.refusals(&mut o);
        self.estimate(&mut o);
        self.metrics(&mut o);
        self.profiles(&mut o);
        o.push_str(",\"auto_reason\":");
        match self.auto_reason {
            Some(r) => string(&mut o, r),
            None => o.push_str("null"),
        }
        o.push_str(",\"switch\":");
        match self.switch {
            Some((note, lossy)) => {
                o.push_str("{\"note\":");
                string(&mut o, note);
                let _ = write!(o, ",\"lossy\":{lossy}}}");
            }
            None => o.push_str("null"),
        }
        let available = self.sessions_unavailable.is_empty();
        let _ = write!(o, ",\"sessions\":{{\"available\":{available},\"reason\":");
        string(&mut o, self.sessions_unavailable);
        o.push_str("}}");
        o
    }

    /// Native limit, requested length, history and attention slots are four
    /// numbers and are never mixed.
    fn overview(&self, o: &mut String) {
        let m = self.metrics;
        o.push_str(",\"overview\":{\"model\":");
        string(o, self.model);
        o.push_str(",\"technology\":");
        string(o, self.active.preset.name());
        // The full cache reads every token it holds.
        let slots = m.map_or(self.logical_tokens, |m| u64::from(m.attention_slots));
        let _ = write!(
            o,
            ",\"native_context\":{},\"requested_tokens\":{},\"logical_tokens\":{},\"attention_slots\":{slots},\"resident_bytes\":{},\"storage_bytes\":{},\"decode_tok_s\":",
            self.geometry.native_context,
            self.active.params.requested_tokens,
            self.logical_tokens,
            self.resident_bytes,
            m.map_or(0, |m| m.storage_bytes),
        );
        match self.decode_tok_s.filter(|v| v.is_finite()) {
            Some(v) => {
                let _ = write!(o, "{v:.2}}}");
            }
            None => o.push_str("null}"),
        }
    }

    fn cards(&self, o: &mut String) {
        o.push_str(",\"cards\":[");
        for (i, &preset) in ContextPreset::ALL.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            let c = card(preset, self.shown, self.geometry, self.host, self.native);
            o.push_str("{\"preset\":");
            string(o, preset.name());
            o.push_str(",\"explanation\":");
            string(o, c.capability.explanation);
            o.push_str(",\"trade_off\":");
            string(o, c.capability.trade_off);
            let _ = write!(
                o,
                ",\"experimental\":{},\"selected\":{},\"active\":{},\"resident_bytes\":",
                c.capability.experimental,
                c.active,
                preset == self.active.preset,
            );
            number(o, c.memory.ok().map(|e| e.resident));
            o.push_str(",\"needed_bytes\":");
            number(o, c.memory.err());
            o.push_str(",\"refusal\":");
            match c.refusal {
                Some(r) => refusal(o, &r),
                None => o.push_str("null"),
            }
            o.push('}');
        }
        o.push(']');
    }

    /// Only the settings that have an effect on the shown choice.
    fn settings(&self, o: &mut String) {
        o.push_str(",\"settings\":[");
        let mut first = true;
        for &s in Setting::ALL.iter().filter(|s| s.relevant(self.shown)) {
            if !core::mem::take(&mut first) {
                o.push(',');
            }
            o.push_str("{\"id\":");
            string(o, s.id());
            o.push_str(",\"label\":");
            string(o, s.label());
            o.push_str(",\"value\":");
            string(o, &value_of(s, self.shown));
            o.push_str(",\"choices\":");
            if !choices(o, s) {
                o.push_str("null");
            }
            o.push('}');
        }
        o.push(']');
    }

    fn refusals(&self, o: &mut String) {
        o.push_str(",\"refusals\":[");
        let own = check_all(self.shown, self.geometry, self.host);
        for (i, r) in own.iter().chain(self.platform_refusals).enumerate() {
            if i > 0 {
                o.push(',');
            }
            refusal(o, r);
        }
        o.push(']');
    }

    fn estimate(&self, o: &mut String) {
        o.push_str(",\"estimate\":");
        match estimate(self.shown, self.geometry, self.native) {
            Ok(e) => {
                let _ = write!(
                    o,
                    "{{\"weights\":{},\"kv\":{},\"index\":{},\"scratch\":{},\"prefetch\":{},\"orbital\":{},\"overhead\":{},\"storage\":{},\"resident\":{},\"free_after\":",
                    e.weights,
                    e.window.saturating_add(e.pages).saturating_add(e.extent_buffer),
                    e.index,
                    e.scratch,
                    e.prefetch,
                    e.orbital,
                    e.runtime_overhead,
                    e.storage,
                    e.resident,
                );
                number(o, e.remaining(self.host.free_ram).ok());
                o.push('}');
            }
            Err(_) => o.push_str("null"),
        }
    }

    /// The built-in profiles, each with why it cannot run here, if so.
    fn profiles(&self, o: &mut String) {
        o.push_str(",\"profiles\":[");
        for (i, p) in NamedProfile::ALL.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            let c = p.config();
            o.push_str("{\"name\":");
            string(o, p.name());
            o.push_str(",\"choice\":");
            string(o, &write_choice(&c));
            o.push_str(",\"refusal\":");
            match validate(&c, self.geometry, self.host) {
                Err(r) => refusal(o, &r),
                Ok(()) => o.push_str("null"),
            }
            o.push('}');
        }
        o.push(']');
    }

    fn metrics(&self, o: &mut String) {
        o.push_str(",\"metrics\":");
        let Some(m) = self.metrics else {
            o.push_str("null");
            return;
        };
        let _ = write!(
            o,
            "{{\"exact_tokens\":{},\"retrieved_tokens\":{},\"dropped_tokens\":{},\"window_bytes\":{},\"page_bytes\":{},\"index_bytes\":{},\"prefetch_bytes\":{},\"scratch_bytes\":{},\"orbital_bytes\":{},\"storage_bytes\":{},\"storage_read\":{},\"storage_written\":{},\"pages_held\":{},\"page_hits\":{},\"page_misses\":{},\"page_errors\":{},\"prefetch_hits\":{},\"selections\":{}}}",
            m.exact_tokens,
            m.retrieved_tokens,
            m.dropped_tokens,
            m.window_bytes,
            m.page_bytes,
            m.index_bytes,
            m.prefetch_bytes,
            m.scratch_bytes,
            m.orbital_bytes,
            m.storage_bytes,
            m.storage_read,
            m.storage_written,
            m.pages_held,
            m.page_hits,
            m.page_misses,
            m.page_errors,
            m.prefetch_hits,
            m.selections,
        );
    }
}
