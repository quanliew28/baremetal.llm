//! The Context sub-screen of System: what the context memory holds, which
//! mode runs, and the way to change it. A change is shown first and done only
//! on a second tap, because it may cost part of what the model remembers.

use super::{draw_button_clipped, draw_text, format_bytes, wrap_text, Layout};
use crate::app::{App, HitAction};
use crate::engine::{ContextPanel, SwitchMethod};
use crate::render::Canvas;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use context_memory::config::{
    ContextConfig, ContextPreset, ModelGeometry, Persistence, RetrievalPolicy, StorageBackend,
};
use context_memory::estimate::{estimate, BudgetProfile};
use context_memory::panel::{card, with_preset, Setting, SettingValue};
use context_memory::panel_json::{read_choice, Panel};
use context_memory::policy::{NamedProfile, Profile, PROFILE_BYTES};
use platform_api::Rect;

/// Where the one saved profile lives in the settings store.
const PROFILE_PATH: &str = "context-profile.bin";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Section {
    #[default]
    Overview,
    Technology,
    Advanced,
    Memory,
    Live,
    Sessions,
    Compare,
}

impl Section {
    pub const ALL: [Self; 7] = [
        Self::Overview,
        Self::Technology,
        Self::Advanced,
        Self::Memory,
        Self::Live,
        Self::Sessions,
        Self::Compare,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Technology => "Technology",
            Self::Advanced => "Advanced",
            Self::Memory => "Memory",
            Self::Live => "Live",
            Self::Sessions => "Sessions",
            Self::Compare => "Compare",
        }
    }
}

/// What a tap on the screen asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextAction {
    Section(Section),
    Experimental,
    Preset(ContextPreset),
    Profile(NamedProfile),
    SaveProfile,
    LoadProfile,
    Step(Setting, bool),
    /// Shows what the change would do.
    Apply,
    Confirm,
    Discard,
}

/// What the user is looking at and has not applied yet.
#[derive(Debug, Default)]
pub struct ContextUi {
    pub section: Section,
    /// Experimental modes are refused until the user turns this on.
    pub experimental: bool,
    pub draft: Option<ContextConfig>,
    /// What [`ContextAction::Confirm`] would do, in words.
    pub pending: Option<String>,
    /// The last outcome; `true` for a failure.
    pub message: Option<(String, bool)>,
}

/// The panel of the loaded model, if its context can be changed.
pub(crate) fn panel(app: &App) -> Option<ContextPanel> {
    app.cfg.engine().and_then(|engine| engine.context_panel())
}

fn draft_of(app: &App, panel: &ContextPanel) -> ContextConfig {
    app.context_ui.draft.unwrap_or(panel.config)
}

/// Tells profiles of one model from those of another; not a hash of weights.
fn model_tag(g: &ModelGeometry) -> [u8; 32] {
    let mut out = [0u8; 32];
    let numbers = [
        g.arch as u32,
        g.attn_layers,
        g.heads,
        g.kv_heads,
        g.head_dim,
        g.native_context,
    ];
    for (to, n) in out.chunks_exact_mut(4).zip(numbers) {
        to.copy_from_slice(&n.to_le_bytes());
    }
    out
}

fn save_profile(app: &mut App, panel: &ContextPanel) -> (String, bool) {
    let draft = draft_of(app, panel);
    let Ok(profile) = Profile::new("saved", model_tag(&panel.geometry), draft) else {
        return ("the profile could not be made".to_string(), true);
    };
    let Some(host) = app.cfg.store_host.as_mut() else {
        return ("settings are not saved on this device".to_string(), true);
    };
    let bytes = profile.encode();
    let mut written = false;
    host.with_store_persist(&mut |store| {
        written = store.write_atomic(PROFILE_PATH, &bytes).is_ok();
    });
    match (written, host.is_volatile()) {
        (false, _) => ("the profile was not saved".to_string(), true),
        (true, true) => ("profile kept until restart".to_string(), false),
        (true, false) => ("profile saved".to_string(), false),
    }
}

fn load_profile(app: &mut App, panel: &ContextPanel) -> (String, bool) {
    let mut bytes = [0u8; PROFILE_BYTES];
    let mut read = 0;
    if let Some(host) = app.cfg.store_host.as_mut() {
        host.with_store_persist(&mut |store| {
            read = store.read_at(PROFILE_PATH, 0, &mut bytes).unwrap_or(0);
        });
    }
    if read == 0 {
        return ("no saved profile".to_string(), true);
    }
    let mut host = panel.host;
    host.experimental = app.context_ui.experimental;
    let profile = match Profile::decode(&bytes[..read]) {
        Ok(p) => p,
        Err(e) => return (format!("{e}"), true),
    };
    match profile.apply(&model_tag(&panel.geometry), &panel.geometry, &host) {
        Ok(applied) => {
            app.context_ui.draft = Some(applied.config);
            let from = if applied.other_model {
                "profile of another model loaded; not applied yet"
            } else {
                "profile loaded; not applied yet"
            };
            (from.to_string(), false)
        }
        Err(r) => (format!("{}; {}", r.reason, r.remedy), true),
    }
}

pub(crate) fn act(app: &mut App, action: ContextAction) {
    let Some(panel) = panel(app) else { return };
    let draft = draft_of(app, &panel);
    let ui = &mut app.context_ui;
    // Anything else than confirming makes the shown consequences stale.
    if action != ContextAction::Confirm {
        ui.pending = None;
        ui.message = None;
    }
    match action {
        ContextAction::Section(section) => {
            ui.section = section;
            app.system_scroll = 0;
        }
        ContextAction::Experimental => ui.experimental = !ui.experimental,
        ContextAction::Preset(preset) => ui.draft = Some(with_preset(&draft, preset)),
        ContextAction::Profile(profile) => ui.draft = Some(with_profile(&draft, profile)),
        ContextAction::SaveProfile => {
            let said = save_profile(app, &panel);
            app.context_ui.message = Some(said);
        }
        ContextAction::LoadProfile => {
            let said = load_profile(app, &panel);
            app.context_ui.message = Some(said);
        }
        ContextAction::Step(setting, up) => {
            let mut c = draft;
            setting.step(&mut c, up);
            ui.draft = Some(c);
        }
        ContextAction::Discard => ui.draft = None,
        ContextAction::Apply => preview(app, &draft),
        ContextAction::Confirm => {
            if app.context_ui.pending.is_some() {
                apply(app, &draft);
            }
        }
    }
    app.dirty_full = true;
}

/// The draft after a tap on a profile.
fn with_profile(draft: &ContextConfig, profile: NamedProfile) -> ContextConfig {
    if profile == NamedProfile::Custom {
        return *draft;
    }
    let mut c = profile.config();
    // A profile does not ask to save anything here.
    c.persistence = Persistence::Disabled;
    // Only pages can be stored; a mode without them refuses a store.
    let storage = match c.retrieval {
        RetrievalPolicy::Disabled => StorageBackend::Ram,
        _ => draft.storage,
    };
    c.set_storage(storage);
    c
}

fn preview(app: &mut App, draft: &ContextConfig) {
    if app.is_generating() {
        app.context_ui.message = Some(("wait until the reply is finished".to_string(), true));
        return;
    }
    let experimental = app.context_ui.experimental;
    let Some(engine) = app.cfg.engine() else {
        return;
    };
    match engine.preview_context(draft, experimental) {
        Ok(p) => {
            let mut text = match p.method {
                SwitchMethod::Live => "Nothing stored changes.".to_string(),
                SwitchMethod::Restart => "A new session starts; there is no history.".to_string(),
                SwitchMethod::Replay => format!("The history runs again: {}.", p.transition.note),
            };
            if p.transition.lossy {
                text.push_str(" The model will remember less than it does now.");
            }
            if p.transition.peak_bytes > 0 {
                text.push_str(&format!(
                    " Up to {} of context state during the switch.",
                    format_bytes(p.transition.peak_bytes)
                ));
            }
            if let Some(why) = p.auto_reason {
                text.push_str(&format!(" Auto chose {}: {why}.", p.config.preset.name()));
            }
            app.context_ui.pending = Some(text);
        }
        Err(e) => app.context_ui.message = Some((format!("{e}"), true)),
    }
}

fn apply(app: &mut App, draft: &ContextConfig) {
    app.context_ui.pending = None;
    if app.is_generating() {
        app.context_ui.message = Some(("wait until the reply is finished".to_string(), true));
        return;
    }
    let experimental = app.context_ui.experimental;
    let Some(engine) = app.cfg.engine_mut() else {
        return;
    };
    let said = match engine.set_context(draft, experimental) {
        Ok(done) => {
            app.context_ui.draft = None;
            let mut text = match done.method {
                SwitchMethod::Replay => {
                    format!("Applied; {} tokens were run again.", done.replayed)
                }
                _ => "Applied.".to_string(),
            };
            if done.released_first {
                text.push_str(" The old session was freed first.");
            }
            (text, false)
        }
        Err(e) => (format!("{e}"), true),
    };
    app.push_log(&format!("context: {}", said.0));
    app.context_ui.message = Some(said);
}

/// The web page cannot save a session either.
const WEB_SESSIONS: &str =
    "This device cannot save or restore a session: it has no verified storage and no session store.";

/// What the web page shows and changes: the same panel as this screen. The
/// switch for experimental modes is the one here, on the device.
impl App {
    /// The panel as JSON; `None` if the context cannot be changed. Allocates.
    pub fn web_context(&self) -> Option<String> {
        let panel = panel(self)?;
        let mut host = panel.host;
        host.experimental = self.context_ui.experimental;
        let m = panel.metrics;
        let json = Panel {
            model: self.model_name(),
            shown: &panel.config,
            active: &panel.config,
            geometry: &panel.geometry,
            host: &host,
            native: panel.native,
            logical_tokens: panel.history_tokens as u64,
            metrics: (!panel.config.is_native()).then_some(m),
            resident_bytes: m.resident_bytes(),
            decode_tok_s: self.stats().decode_tok_s,
            platform_refusals: &[],
            sessions_unavailable: WEB_SESSIONS,
            auto_reason: None,
            switch: None,
        }
        .json();
        Some(json)
    }

    /// Switches to the page's choice, lines of `id=value`, between turns. On
    /// an error the text says why and the session is as before, unless it
    /// says the model state was lost.
    pub fn web_context_change(&mut self, choice: &str) -> Result<(), String> {
        let panel = panel(self).ok_or("The context cannot be changed now.")?;
        if self.is_generating() {
            return Err("Wait until the reply is finished.".to_string());
        }
        let wanted = read_choice(&panel.config, choice)?;
        apply(self, &wanted);
        // A choice made here replaces one only looked at on the screen.
        self.context_ui.draft = None;
        self.dirty_full = true;
        match self.context_ui.message.clone() {
            Some((why, true)) => Err(why),
            _ => Ok(()),
        }
    }
}

struct Button {
    label: String,
    action: ContextAction,
    active: bool,
    enabled: bool,
}

fn button(label: &str, action: ContextAction) -> Button {
    Button {
        label: label.to_string(),
        action,
        active: false,
        enabled: true,
    }
}

enum Row {
    Text(String, u32),
    Buttons(Vec<Button>),
}

struct Page<'a> {
    rows: Vec<Row>,
    cols: usize,
    layout: &'a Layout,
}

impl Page<'_> {
    fn colored(&mut self, text: &str, color: u32) {
        let mut lines = Vec::new();
        wrap_text(text, self.cols, &mut lines);
        self.rows
            .extend(lines.into_iter().map(|l| Row::Text(l, color)));
    }
    fn text(&mut self, text: &str) {
        self.colored(text, self.layout.theme.text);
    }
    fn dim(&mut self, text: &str) {
        self.colored(text, self.layout.theme.text_dim);
    }
    fn head(&mut self, text: &str) {
        self.colored(text, self.layout.theme.accent);
    }
    fn buttons(&mut self, buttons: Vec<Button>) {
        self.rows.push(Row::Buttons(buttons));
    }
}

/// The change not yet applied, and what happened to the last one.
fn pending_rows(page: &mut Page<'_>, ui: &ContextUi, panel: &ContextPanel) {
    if panel.lost {
        page.colored(
            "The model state was lost. The chat's text is kept: apply a mode again.",
            page.layout.theme.error,
        );
    }
    if let Some((text, failed)) = &ui.message {
        let color = if *failed {
            page.layout.theme.error
        } else {
            page.layout.theme.accent
        };
        page.colored(text, color);
    }
    if let Some(text) = &ui.pending {
        page.colored(text, page.layout.theme.warning);
        page.buttons(alloc::vec![
            button("Confirm", ContextAction::Confirm),
            button("Cancel", ContextAction::Discard),
        ]);
    } else if ui.draft.is_some_and(|d| d != panel.config) || panel.lost {
        let draft = ui.draft.unwrap_or(panel.config);
        page.colored(
            &format!("Chosen, not applied: {}", draft.preset.name()),
            page.layout.theme.warning,
        );
        page.buttons(alloc::vec![
            button("Apply", ContextAction::Apply),
            button("Discard", ContextAction::Discard),
        ]);
    }
}

/// Why nothing of a session can be saved here.
const NOT_SAVED: &str = "Saving the session is off and not available: this device has no \
verified storage and no session store. Turned on, it would keep the chat's tokens and the \
context state on a volume.";

fn overview(page: &mut Page<'_>, panel: &ContextPanel) {
    let c = &panel.config;
    let m = &panel.metrics;
    page.head("Four different numbers, in tokens");
    page.text(&format!(
        "Model's native context limit: {}",
        panel.geometry.native_context
    ));
    page.text(&format!(
        "Requested history length: {}",
        c.params.requested_tokens
    ));
    page.text(&format!("Logical history now: {}", panel.history_tokens));
    page.text(&format!(
        "Attention slots in the last step: {}",
        m.attention_slots
    ));
    page.head("Active mode");
    page.text(&format!(
        "{}: attention {}, retrieval {}, keys {}, values {}",
        c.preset.name(),
        c.attention.name(),
        c.retrieval.name(),
        c.key.name(),
        c.value.name()
    ));
    if let Some(fit) = panel.fit {
        page.text(&format!(
            "History this mode can hold: {} tokens",
            fit.history_tokens
        ));
    }
    page.dim(NOT_SAVED);
}

fn technology(page: &mut Page<'_>, ui: &ContextUi, panel: &ContextPanel) {
    let draft = ui.draft.unwrap_or(panel.config);
    let mut host = panel.host;
    host.experimental = ui.experimental;
    page.buttons(alloc::vec![Button {
        label: format!(
            "Experimental modes: {}",
            if ui.experimental { "on" } else { "off" }
        ),
        action: ContextAction::Experimental,
        active: ui.experimental,
        enabled: true,
    }]);
    for &preset in ContextPreset::ALL {
        let card = card(preset, &draft, &panel.geometry, &host, panel.native);
        let mut title = preset.name().to_string();
        if card.capability.experimental {
            title.push_str("  [experimental]");
        }
        if panel.config.preset == preset {
            title.push_str("  [running]");
        }
        page.head(&title);
        page.text(card.capability.explanation);
        page.dim(card.capability.trade_off);
        // Auto is not a mode of its own: what it takes is shown before it is
        // applied.
        if preset == ContextPreset::Auto {
            page.buttons(alloc::vec![Button {
                label: format!("Choose {}", preset.name()),
                action: ContextAction::Preset(preset),
                active: draft.preset == preset,
                enabled: true,
            }]);
            continue;
        }
        match card.memory {
            Ok(e) => page.dim(&format!("Estimate: {} in memory", format_bytes(e.resident))),
            Err(u64::MAX) => page.dim("Estimate: too large to compute"),
            Err(needed) => page.dim(&format!(
                "Needs at least {}, over the budget",
                format_bytes(needed)
            )),
        }
        if let Some(r) = card.refusal {
            page.colored(
                &format!("Not available: {}; {}", r.reason, r.remedy),
                page.layout.theme.warning,
            );
        }
        page.buttons(alloc::vec![Button {
            label: format!("Choose {}", preset.name()),
            action: ContextAction::Preset(preset),
            active: draft.preset == preset,
            enabled: card.refusal.is_none(),
        }]);
    }
    page.head("Profiles");
    for pair in NamedProfile::ALL[..NamedProfile::ALL.len() - 1].chunks(2) {
        page.buttons(
            pair.iter()
                .map(|&p| button(p.name(), ContextAction::Profile(p)))
                .collect(),
        );
    }
    page.buttons(alloc::vec![
        button("Save choice", ContextAction::SaveProfile),
        button("Load saved", ContextAction::LoadProfile),
    ]);
}

fn advanced(page: &mut Page<'_>, ui: &ContextUi, panel: &ContextPanel) {
    let draft = ui.draft.unwrap_or(panel.config);
    for &setting in Setting::ALL {
        if !setting.relevant(&draft) {
            continue;
        }
        if setting == Setting::Persistence {
            page.text(&format!("{}: off", setting.label()));
            page.dim(NOT_SAVED);
            continue;
        }
        let value = match setting.get(&draft) {
            SettingValue::Number(n) => n.to_string(),
            SettingValue::Choice(name) => name.to_string(),
        };
        page.text(&format!("{}: {value}", setting.label()));
        page.buttons(alloc::vec![
            button("-", ContextAction::Step(setting, false)),
            button("+", ContextAction::Step(setting, true)),
        ]);
    }
}

fn memory(page: &mut Page<'_>, panel: &ContextPanel) {
    page.head("Allocated now");
    let m = &panel.metrics;
    for (name, bytes) in [
        ("Window or cache", m.window_bytes),
        ("Pages", m.page_bytes),
        ("Index", m.index_bytes),
        ("Read-ahead", m.prefetch_bytes),
        ("Scratch", m.scratch_bytes),
        ("Factual memory", m.orbital_bytes),
        ("Storage", m.storage_bytes),
    ] {
        page.text(&format!("{name}: {}", format_bytes(bytes)));
    }
    page.head("Estimate for this mode");
    match estimate(&panel.config, &panel.geometry, panel.native) {
        Ok(e) => {
            page.text(&format!("Resident: {}", format_bytes(e.resident)));
            page.text(&format!("Weights: {}", format_bytes(e.weights)));
        }
        Err(e) => page.text(&format!("No estimate: {e}")),
    }
    if panel.free_ram_measured {
        page.text(&format!(
            "Free for the context, what it holds included: {}",
            format_bytes(panel.host.free_ram)
        ));
    } else {
        page.dim(&format!(
            "Free memory is not reported; the session budget is {}",
            format_bytes(panel.host.free_ram)
        ));
    }
    page.dim(&format!(
        "Budget of this mode: {} (balanced profile: {})",
        format_bytes(panel.config.params.resident_budget),
        format_bytes(BudgetProfile::Balanced.bytes())
    ));
}

fn live(page: &mut Page<'_>, panel: &ContextPanel) {
    let m = &panel.metrics;
    for (name, n) in [
        ("Tokens in the model state", m.logical_tokens),
        ("Attention slots", m.attention_slots.into()),
        ("Exact tokens", m.exact_tokens.into()),
        ("Retrieved tokens", m.retrieved_tokens.into()),
        ("Dropped tokens", m.dropped_tokens),
        ("Pages held", m.pages_held),
        ("Page hits", m.page_hits),
        ("Page misses", m.page_misses),
        ("Page errors", m.page_errors),
        ("Read-ahead hits", m.prefetch_hits),
        ("Page choices", m.selections),
    ] {
        page.text(&format!("{name}: {n}"));
    }
    page.text(&format!("Storage read: {}", format_bytes(m.storage_read)));
    page.text(&format!(
        "Storage written: {}",
        format_bytes(m.storage_written)
    ));
}

pub(crate) fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout, body: Rect) {
    let Some(panel) = panel(app) else { return };
    let theme = layout.theme;
    let fh = layout.font_h.max(1);
    let pad = layout.font_w / 2;
    let row_h = layout.row_height();

    // Two rows of section buttons, four and three.
    let mut y = body.y;
    for chunk in Section::ALL.chunks(4) {
        let buttons: Vec<Button> = chunk
            .iter()
            .map(|&s| Button {
                label: s.label().to_string(),
                action: ContextAction::Section(s),
                active: app.context_ui.section == s,
                enabled: true,
            })
            .collect();
        draw_buttons(app, canvas, layout, body, y, &buttons, 4);
        y += row_h;
    }
    let content = Rect {
        x: body.x,
        y,
        w: body.w,
        h: (body.y + body.h).saturating_sub(y),
    };

    let mut page = Page {
        rows: Vec::new(),
        cols: (content.w.saturating_sub(pad * 2) / layout.font_w.max(1)).max(1) as usize,
        layout,
    };
    let ui = &app.context_ui;
    pending_rows(&mut page, ui, &panel);
    match ui.section {
        Section::Overview => overview(&mut page, &panel),
        Section::Technology => technology(&mut page, ui, &panel),
        Section::Advanced => advanced(&mut page, ui, &panel),
        Section::Memory => memory(&mut page, &panel),
        Section::Live => live(&mut page, &panel),
        Section::Sessions => {
            page.text("Saved sessions are not available on this device.");
            page.dim(NOT_SAVED);
            page.dim("No host command for sessions is in this build.");
        }
        Section::Compare => {
            page.text("Comparing modes is not available on this device.");
            page.dim("No numbers are shown because none were measured here.");
            page.dim("No host command for comparing is in this build.");
        }
    }

    let height = |row: &Row| match row {
        Row::Text(..) => fh,
        Row::Buttons(_) => row_h,
    };
    // The last scroll position still fills the page.
    let mut tail = 0;
    let mut max_scroll = page.rows.len();
    while max_scroll > 0 && tail + height(&page.rows[max_scroll - 1]) <= content.h {
        max_scroll -= 1;
        tail += height(&page.rows[max_scroll]);
    }
    let scroll = app.system_scroll.min(max_scroll);
    app.system_scroll = scroll;

    let mut y = content.y;
    for row in page.rows.iter().skip(scroll) {
        let h = height(row);
        if y + h > content.y + content.h {
            break;
        }
        match row {
            Row::Text(text, color) => draw_text(
                canvas,
                layout,
                (content.x + pad, y),
                page.cols as u32,
                text,
                *color,
                theme.background,
            ),
            Row::Buttons(buttons) => {
                let n = buttons.len() as u32;
                draw_buttons(app, canvas, layout, content, y, buttons, n);
            }
        }
        y += h;
    }
}

/// `buttons` side by side at `y`, each a `columns`th of the width.
fn draw_buttons(
    app: &mut App,
    canvas: &mut Canvas,
    layout: &Layout,
    area: Rect,
    y: u32,
    buttons: &[Button],
    columns: u32,
) {
    let w = (area.w / columns.max(1)).max(1);
    for (i, b) in buttons.iter().enumerate() {
        let rect = Rect {
            x: area.x + w * i as u32,
            y,
            w,
            h: layout.row_height(),
        };
        if rect.y + rect.h > area.y + area.h {
            return;
        }
        draw_button_clipped(canvas, layout, rect, &b.label, b.active, b.enabled);
        if b.enabled {
            app.hit(rect, HitAction::Context(b.action));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_without_pages_leaves_the_store_behind() {
        let mut draft = ContextConfig::preset(ContextPreset::HorizonKv);
        draft.set_storage(StorageBackend::File);
        for profile in NamedProfile::ALL {
            let c = with_profile(&draft, profile);
            let pages = c.retrieval != RetrievalPolicy::Disabled;
            assert_eq!(c.storage == StorageBackend::File, pages, "{profile:?}");
        }
        assert_eq!(with_profile(&draft, NamedProfile::Custom), draft);
    }
}
