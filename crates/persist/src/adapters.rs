//! Additive glue between persisted records and the in-memory types used by
//! `inference_core` and the TUI.
//!
//! The TUI's `app::Settings` lives in `crates/tui` and will depend on this
//! crate, so this module must not depend on `tui`. [`TuiSettings`] is a plain
//! flat DTO whose fields map one-to-one onto `tui::app::Settings` (see
//! `docs/phase17/persistence.md`). Theme and font are stable numeric ids.

use alloc::string::String;
use alloc::vec::Vec;
use inference_core::chat::ChatTemplate;
use inference_core::SamplerConfig;

use crate::{ConversationRecord, InferenceSettings, Message, Role, UiPrefs};

/// Stable conversation template ids stored in `ConversationRecord::template`.
pub const TEMPLATE_RAW: u8 = 0;
/// SmolLM2-style chat template (`ChatTemplate::ChatMl`).
pub const TEMPLATE_CHATML: u8 = 1;
/// TinyLlama-style chat template (`ChatTemplate::Zephyr`).
pub const TEMPLATE_ZEPHYR: u8 = 2;
/// LFM3 chat template (`ChatTemplate::Lfm3`).
pub const TEMPLATE_LFM3: u8 = 3;

/// Theme ids matching `tui::render::ThemeId` order.
pub mod theme_ids {
    pub const PHOSPHOR_GREEN: u8 = 0;
    pub const AMBER_TERMINAL: u8 = 1;
    pub const MONOCHROME: u8 = 2;
    pub const CYBERPUNK: u8 = 3;
}

/// Font ids matching `tui::app::FontChoice` order.
pub mod font_ids {
    pub const AUTO: u8 = 0;
    pub const SMALL: u8 = 1;
    pub const LARGE: u8 = 2;
}

/// Converts a `ChatTemplate` to its stable persisted id.
pub const fn template_to_id(template: ChatTemplate) -> u8 {
    match template {
        ChatTemplate::Raw => TEMPLATE_RAW,
        ChatTemplate::ChatMl => TEMPLATE_CHATML,
        ChatTemplate::Zephyr => TEMPLATE_ZEPHYR,
        ChatTemplate::Lfm3 => TEMPLATE_LFM3,
    }
}

/// Converts a persisted template id back to a `ChatTemplate`. Unknown future
/// ids fall back to [`ChatTemplate::Raw`] (the stored token ids remain usable
/// as a raw stream); [`template_id_is_known`] distinguishes that case.
pub const fn template_from_id(id: u8) -> ChatTemplate {
    match id {
        TEMPLATE_CHATML => ChatTemplate::ChatMl,
        TEMPLATE_ZEPHYR => ChatTemplate::Zephyr,
        TEMPLATE_LFM3 => ChatTemplate::Lfm3,
        _ => ChatTemplate::Raw,
    }
}

/// True for template ids this build understands.
pub const fn template_id_is_known(id: u8) -> bool {
    matches!(
        id,
        TEMPLATE_RAW | TEMPLATE_CHATML | TEMPLATE_ZEPHYR | TEMPLATE_LFM3
    )
}

/// One display-ready transcript line (text only; token ids stay in the
/// persisted record for history replay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptTurn {
    pub role: Role,
    pub text: String,
}

impl ConversationRecord {
    /// Builds an empty conversation with the current schema version's fields
    /// filled in. Timestamps are supplied by the caller (the crate has no
    /// clock).
    pub fn new_chat(
        id: u32,
        title: impl Into<String>,
        model_id: impl Into<String>,
        template: ChatTemplate,
        created: u64,
        updated: u64,
    ) -> Self {
        Self {
            id,
            title: title.into(),
            model_id: model_id.into(),
            template: template_to_id(template),
            created,
            updated,
            messages: Vec::new(),
            tokens_saved: true,
            template_tokens: Vec::new(),
        }
    }

    /// Records what the model holds after a turn. The whole sequence goes to
    /// the last message: a replay can rewrite earlier turns, so it does not
    /// split into messages.
    pub fn set_token_history(&mut self, tokens: Vec<u32>, template_tokens: Vec<u32>) {
        for message in &mut self.messages {
            message.token_ids = Vec::new();
        }
        if let Some(last) = self.messages.last_mut() {
            last.token_ids = tokens;
            self.template_tokens = template_tokens;
            self.tokens_saved = true;
        }
    }

    /// The persisted template id as a `ChatTemplate` (unknown ids -> Raw).
    pub const fn template(&self) -> ChatTemplate {
        template_from_id(self.template)
    }

    pub fn set_template(&mut self, template: ChatTemplate) {
        self.template = template_to_id(template);
    }

    /// Appends one turn. `token_ids` are the KV-order ids for this turn's text
    /// (formatted user-turn tokens or sampled assistant tokens); no KV cache
    /// state is ever stored.
    pub fn push_message(&mut self, role: Role, text: impl Into<String>, token_ids: Vec<u32>) {
        self.messages.push(Message {
            role,
            text: text.into(),
            token_ids,
        });
    }

    /// Flat token history in KV order: the concatenation of every message's
    /// token ids. This is the shape `Engine::history_tokens` exposes and what
    /// a restored session needs to re-prefill; template markers and EOS ids
    /// are part of the per-message token lists. Returns an empty vector when
    /// only text was saved.
    pub fn token_history(&self) -> Vec<u32> {
        let total = self
            .messages
            .iter()
            .map(|m| m.token_ids.len())
            .sum::<usize>();
        let mut out = Vec::with_capacity(total);
        for message in &self.messages {
            out.extend_from_slice(&message.token_ids);
        }
        out
    }

    /// Display-ready lines for the TUI transcript (system/user/assistant
    /// text in order). UI-only meta, warning and error lines are not part of
    /// the persisted conversation.
    pub fn transcript(&self) -> Vec<TranscriptTurn> {
        self.messages
            .iter()
            .map(|m| TranscriptTurn {
                role: m.role,
                text: m.text.clone(),
            })
            .collect()
    }
}

impl InferenceSettings {
    /// Sampler parameters in `inference_core`'s shape.
    pub fn to_sampler_config(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature,
            top_k: usize::try_from(self.top_k).unwrap_or(usize::MAX),
            top_p: self.top_p,
            seed: self.seed,
        }
    }

    /// Copies sampler parameters into these settings, keeping the non-sampler
    /// fields unchanged.
    pub fn apply_sampler_config(&mut self, config: &SamplerConfig) {
        self.temperature = config.temperature;
        self.top_k = u32::try_from(config.top_k).unwrap_or(u32::MAX);
        self.top_p = config.top_p;
        self.seed = config.seed;
    }

    /// Defaults for the engine/UI fields plus the supplied sampler config.
    pub fn from_sampler_config(config: &SamplerConfig) -> Self {
        let mut settings = Self::default();
        settings.apply_sampler_config(config);
        settings
    }
}

/// Flat DTO matching `tui::app::Settings`, split into the two persisted
/// records only when saving. `theme` and `font` use the stable ids in
/// [`theme_ids`] and [`font_ids`].
#[derive(Clone, Debug, PartialEq)]
pub struct TuiSettings {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
    pub context_len: u32,
    pub max_new_tokens: u32,
    pub workers: u32,
    pub backend: u32,
    pub theme: u8,
    pub font: u8,
    pub telemetry_refresh_ms: u32,
    pub pacing_interval_s: u32,
    pub keyboard_large_targets: bool,
    pub split_pane: bool,
    pub bench_model: u32,
    pub warmup_runs: u32,
    pub measured_runs: u32,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub stop_at_eos: bool,
    pub ui_enabled: bool,
    pub screen_minutes: u32,
}

impl Default for TuiSettings {
    fn default() -> Self {
        let inference = InferenceSettings::default();
        let prefs = UiPrefs::default();
        Self::from_persisted(Some(inference), Some(prefs))
    }
}

impl TuiSettings {
    /// Merges persisted records (or defaults for missing ones) into the flat
    /// DTO. Unknown theme/font ids are preserved so the TUI can map them to its
    /// default on display.
    pub fn from_persisted(settings: Option<InferenceSettings>, prefs: Option<UiPrefs>) -> Self {
        let settings = settings.unwrap_or_default();
        let prefs = prefs.unwrap_or_default();
        Self {
            temperature: settings.temperature,
            top_k: settings.top_k,
            top_p: settings.top_p,
            seed: settings.seed,
            context_len: settings.context_len,
            max_new_tokens: settings.max_new_tokens,
            workers: settings.workers,
            backend: settings.backend,
            theme: prefs.theme,
            font: prefs.font,
            telemetry_refresh_ms: prefs.telemetry_refresh_ms,
            pacing_interval_s: prefs.pacing_interval_s,
            keyboard_large_targets: prefs.keyboard_large_targets,
            split_pane: prefs.split_pane,
            bench_model: prefs.bench_model,
            warmup_runs: prefs.warmup_runs,
            measured_runs: prefs.measured_runs,
            prompt_tokens: prefs.prompt_tokens,
            output_tokens: prefs.output_tokens,
            stop_at_eos: settings.stop_at_eos,
            ui_enabled: prefs.ui_enabled,
            screen_minutes: prefs.screen_minutes,
        }
    }

    /// Splits the DTO back into the two records to save.
    pub fn to_persisted(&self) -> (InferenceSettings, UiPrefs) {
        let settings = InferenceSettings {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            seed: self.seed,
            context_len: self.context_len,
            max_new_tokens: self.max_new_tokens,
            workers: self.workers,
            backend: self.backend,
            stop_at_eos: self.stop_at_eos,
        };
        let prefs = UiPrefs {
            theme: self.theme,
            font: self.font,
            telemetry_refresh_ms: self.telemetry_refresh_ms,
            pacing_interval_s: self.pacing_interval_s,
            keyboard_large_targets: self.keyboard_large_targets,
            split_pane: self.split_pane,
            ui_enabled: self.ui_enabled,
            bench_model: self.bench_model,
            warmup_runs: self.warmup_runs,
            measured_runs: self.measured_runs,
            prompt_tokens: self.prompt_tokens,
            output_tokens: self.output_tokens,
            screen_minutes: self.screen_minutes,
        };
        (settings, prefs)
    }

    /// Sampler parameters in `inference_core`'s shape.
    pub fn sampler_config(&self) -> SamplerConfig {
        self.to_persisted().0.to_sampler_config()
    }
}
