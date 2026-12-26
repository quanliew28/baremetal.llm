//! Typed records and their hand-written codecs. Each kind has a
//! `CURRENT_VERSION`; decoders accept every version `1..=CURRENT_VERSION`.

use crate::codec::{frame, parse_exact, parse_one, Kind, Reader, Writer};
use crate::PersistError;
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_MESSAGES: u32 = 4096;
pub const MAX_TOKENS_PER_MESSAGE: u32 = 1 << 20;
pub const LOG_TEXT_MAX: usize = 240;

fn check_version(kind: Kind, found: u16, current: u16) -> Result<(), PersistError> {
    if found == 0 {
        Err(PersistError::Corrupt("schema version 0"))
    } else if found > current {
        Err(PersistError::NewerVersion {
            kind,
            found,
            supported: current,
        })
    } else {
        Ok(())
    }
}

// ---- inference settings (schema v2) ------------------------------------

/// Inference settings. v1 had no `stop_at_eos`; v1 files decode with `true`.
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceSettings {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
    pub context_len: u32,
    pub max_new_tokens: u32,
    pub workers: u32,
    pub backend: u32,
    /// Added in schema v2.
    pub stop_at_eos: bool,
}

impl Default for InferenceSettings {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            context_len: 512,
            max_new_tokens: 64,
            workers: 1,
            backend: 0,
            stop_at_eos: true,
        }
    }
}

impl InferenceSettings {
    pub const CURRENT_VERSION: u16 = 2;

    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        if !valid_sampler_fields(self.temperature, self.top_p) {
            return Err(PersistError::Invalid("sampler setting out of range"));
        }
        let mut w = Writer::default();
        self.write_v1_fields(&mut w);
        w.bool(self.stop_at_eos);
        frame(Kind::Settings, Self::CURRENT_VERSION, &w.buf)
    }

    fn write_v1_fields(&self, w: &mut Writer) {
        w.f32(self.temperature);
        w.u32(self.top_k);
        w.f32(self.top_p);
        w.u64(self.seed);
        w.u32(self.context_len);
        w.u32(self.max_new_tokens);
        w.u32(self.workers);
        w.u32(self.backend);
    }

    pub fn decode(buf: &[u8]) -> Result<Self, PersistError> {
        let (version, payload) = parse_exact(buf, Kind::Settings)?;
        check_version(Kind::Settings, version, Self::CURRENT_VERSION)?;
        let mut r = Reader::new(payload);
        let temperature = r.f32()?;
        let top_k = r.u32()?;
        let top_p = r.f32()?;
        let seed = r.u64()?;
        let context_len = r.u32()?;
        let max_new_tokens = r.u32()?;
        let workers = r.u32()?;
        let backend = r.u32()?;
        // v1 -> v2 migration: `stop_at_eos` did not exist; default true.
        let stop_at_eos = if version >= 2 { r.bool()? } else { true };
        r.finish()?;
        if !valid_sampler_fields(temperature, top_p) {
            return Err(PersistError::Corrupt("sampler setting out of range"));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            seed,
            context_len,
            max_new_tokens,
            workers,
            backend,
            stop_at_eos,
        })
    }
}

fn valid_sampler_fields(temperature: f32, top_p: f32) -> bool {
    temperature.is_finite() && temperature >= 0.0 && top_p > 0.0 && top_p <= 1.0
}

// ---- UI preferences (v1) -----------------------------------------------

/// Theme/font/layout and benchmark-screen preferences. `theme` and `font` are
/// stable numeric ids (see docs/phase17/persistence.md); unknown ids are kept
/// and mapped to defaults by the consumer.
#[derive(Clone, Debug, PartialEq)]
pub struct UiPrefs {
    pub theme: u8,
    pub font: u8,
    pub telemetry_refresh_ms: u32,
    pub pacing_interval_s: u32,
    pub keyboard_large_targets: bool,
    pub split_pane: bool,
    pub ui_enabled: bool,
    pub bench_model: u32,
    pub warmup_runs: u32,
    pub measured_runs: u32,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    /// Minutes without input before the picture dims; 0 never. Since v2.
    pub screen_minutes: u32,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            theme: 0,
            font: 0,
            telemetry_refresh_ms: 500,
            pacing_interval_s: 60,
            keyboard_large_targets: false,
            split_pane: true,
            ui_enabled: true,
            bench_model: 0,
            warmup_runs: 1,
            measured_runs: 3,
            prompt_tokens: 32,
            output_tokens: 64,
            screen_minutes: 0,
        }
    }
}

impl UiPrefs {
    pub const CURRENT_VERSION: u16 = 2;

    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        let mut w = Writer::default();
        w.u8(self.theme);
        w.u8(self.font);
        w.u32(self.telemetry_refresh_ms);
        w.u32(self.pacing_interval_s);
        w.bool(self.keyboard_large_targets);
        w.bool(self.split_pane);
        w.bool(self.ui_enabled);
        w.u32(self.bench_model);
        w.u32(self.warmup_runs);
        w.u32(self.measured_runs);
        w.u32(self.prompt_tokens);
        w.u32(self.output_tokens);
        w.u32(self.screen_minutes);
        frame(Kind::Prefs, Self::CURRENT_VERSION, &w.buf)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, PersistError> {
        let (version, payload) = parse_exact(buf, Kind::Prefs)?;
        // A record of version 1 has no screen time.
        if version != 1 {
            check_version(Kind::Prefs, version, Self::CURRENT_VERSION)?;
        }
        let mut r = Reader::new(payload);
        let mut v = Self {
            theme: r.u8()?,
            font: r.u8()?,
            telemetry_refresh_ms: r.u32()?,
            pacing_interval_s: r.u32()?,
            keyboard_large_targets: r.bool()?,
            split_pane: r.bool()?,
            ui_enabled: r.bool()?,
            bench_model: r.u32()?,
            warmup_runs: r.u32()?,
            measured_runs: r.u32()?,
            prompt_tokens: r.u32()?,
            output_tokens: r.u32()?,
            screen_minutes: 0,
        };
        if version != 1 {
            v.screen_minutes = r.u32()?;
        }
        r.finish()?;
        Ok(v)
    }
}

// ---- model selection (v1) ----------------------------------------------

/// Where the selected model comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSource {
    Embedded = 0,
    Filesystem = 1,
}

impl ModelSource {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embedded => "embedded",
            Self::Filesystem => "filesystem",
        }
    }
}

/// The user's model choice. Stored by name/hash only; the model bytes are
/// never copied into app data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSelection {
    /// Display name or store path (e.g. `models/smollm2.gguf`).
    pub model_id: String,
    pub quant: String,
    pub source: ModelSource,
    /// Lowercase hex SHA-256 of the model file, empty if unknown.
    pub sha256_hex: String,
}

impl ModelSelection {
    pub const CURRENT_VERSION: u16 = 1;

    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        let mut w = Writer::default();
        w.str(&self.model_id)?;
        w.str(&self.quant)?;
        w.u8(self.source as u8);
        w.str(&self.sha256_hex)?;
        frame(Kind::ModelSel, Self::CURRENT_VERSION, &w.buf)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, PersistError> {
        let (version, payload) = parse_exact(buf, Kind::ModelSel)?;
        check_version(Kind::ModelSel, version, Self::CURRENT_VERSION)?;
        let mut r = Reader::new(payload);
        let model_id = r.str()?;
        let quant = r.str()?;
        let source = match r.u8()? {
            0 => ModelSource::Embedded,
            1 => ModelSource::Filesystem,
            _ => return Err(PersistError::Corrupt("unknown model source")),
        };
        let sha256_hex = r.str()?;
        r.finish()?;
        Ok(Self {
            model_id,
            quant,
            source,
            sha256_hex,
        })
    }
}

// ---- conversations (v2) ------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System = 0,
    User = 1,
    Assistant = 2,
}

/// One turn: text for display plus the token ids that were fed/produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub text: String,
    pub token_ids: Vec<u32>,
}

/// A saved conversation. Never contains KV cache data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationRecord {
    pub id: u32,
    pub title: String,
    pub model_id: String,
    /// 0 raw, 1 chatml, 2 zephyr (see `adapters`).
    pub template: u8,
    pub created: u64,
    pub updated: u64,
    pub messages: Vec<Message>,
    /// Whether the token ids are what the model held at the last save (none
    /// if it held nothing). False for a v1 record: its text can be shown, but
    /// the chat cannot be continued.
    pub tokens_saved: bool,
    /// The chat as the model's template renders its history, for a model that
    /// drops the reasoning of earlier turns; else empty.
    pub template_tokens: Vec<u32>,
}

impl ConversationRecord {
    pub const CURRENT_VERSION: u16 = 2;

    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        if self.messages.len() > MAX_MESSAGES as usize {
            return Err(PersistError::TooLarge("conversation messages"));
        }
        let mut w = Writer::default();
        w.u32(self.id);
        w.str(&self.title)?;
        w.str(&self.model_id)?;
        w.u8(self.template);
        w.u64(self.created);
        w.u64(self.updated);
        w.u32(self.messages.len() as u32);
        for m in &self.messages {
            if m.token_ids.len() > MAX_TOKENS_PER_MESSAGE as usize {
                return Err(PersistError::TooLarge("message tokens"));
            }
            w.u8(m.role as u8);
            w.text(&m.text)?;
            w.varint(m.token_ids.len() as u32);
            for &t in &m.token_ids {
                w.varint(t);
                if w.buf.len() > crate::codec::MAX_PAYLOAD {
                    return Err(PersistError::TooLarge("conversation payload"));
                }
            }
        }
        if self.template_tokens.len() > MAX_TOKENS_PER_MESSAGE as usize {
            return Err(PersistError::TooLarge("template tokens"));
        }
        w.u8(u8::from(self.tokens_saved));
        w.varint(self.template_tokens.len() as u32);
        for &t in &self.template_tokens {
            w.varint(t);
        }
        frame(Kind::Conversation, Self::CURRENT_VERSION, &w.buf)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, PersistError> {
        let (version, payload) = parse_exact(buf, Kind::Conversation)?;
        check_version(Kind::Conversation, version, Self::CURRENT_VERSION)?;
        let mut r = Reader::new(payload);
        let id = r.u32()?;
        let title = r.str()?;
        let model_id = r.str()?;
        let template = r.u8()?;
        let created = r.u64()?;
        let updated = r.u64()?;
        let n = r.u32()?;
        if n > MAX_MESSAGES {
            return Err(PersistError::Corrupt("too many messages"));
        }
        let mut messages = Vec::new();
        for _ in 0..n {
            let role = match r.u8()? {
                0 => Role::System,
                1 => Role::User,
                2 => Role::Assistant,
                _ => return Err(PersistError::Corrupt("unknown role")),
            };
            let text = r.text()?;
            let token_ids = read_tokens(&mut r)?;
            messages.push(Message {
                role,
                text,
                token_ids,
            });
        }
        let (tokens_saved, template_tokens) = if version >= 2 {
            let saved = match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(PersistError::Corrupt("unknown token state")),
            };
            (saved, read_tokens(&mut r)?)
        } else {
            (false, Vec::new())
        };
        r.finish()?;
        Ok(Self {
            id,
            title,
            model_id,
            template,
            created,
            updated,
            messages,
            tokens_saved,
            template_tokens,
        })
    }
}

fn read_tokens(r: &mut Reader<'_>) -> Result<Vec<u32>, PersistError> {
    let count = r.varint()?;
    // Each token needs >= 1 byte: reject counts the payload cannot hold
    // before allocating.
    if count > MAX_TOKENS_PER_MESSAGE || count as usize > r.remaining() {
        return Err(PersistError::Corrupt("token count out of range"));
    }
    let mut tokens = Vec::with_capacity(count as usize);
    for _ in 0..count {
        tokens.push(r.varint()?);
    }
    Ok(tokens)
}

// ---- benchmark history (v1) --------------------------------------------

/// Distilled benchmark result (the full result file is not duplicated).
#[derive(Clone, Debug, PartialEq)]
pub struct BenchSummary {
    pub timestamp: u64,
    pub model_name: String,
    pub model_sha256: String,
    pub quant: String,
    pub backend: String,
    pub workers: u32,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub prefill_tok_s: f32,
    pub decode_tok_s: f32,
    pub ttft_ms: f32,
    /// Evidence tag, e.g. "HOST TESTED".
    pub evidence: String,
    pub build_id: String,
}

impl BenchSummary {
    pub const CURRENT_VERSION: u16 = 1;

    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        let mut w = Writer::default();
        w.u64(self.timestamp);
        w.str(&self.model_name)?;
        w.str(&self.model_sha256)?;
        w.str(&self.quant)?;
        w.str(&self.backend)?;
        w.u32(self.workers);
        w.u32(self.prompt_tokens);
        w.u32(self.output_tokens);
        w.f32(self.prefill_tok_s);
        w.f32(self.decode_tok_s);
        w.f32(self.ttft_ms);
        w.str(&self.evidence)?;
        w.str(&self.build_id)?;
        frame(Kind::BenchEntry, Self::CURRENT_VERSION, &w.buf)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, PersistError> {
        let (version, payload) = parse_exact(buf, Kind::BenchEntry)?;
        check_version(Kind::BenchEntry, version, Self::CURRENT_VERSION)?;
        let mut r = Reader::new(payload);
        let v = Self {
            timestamp: r.u64()?,
            model_name: r.str()?,
            model_sha256: r.str()?,
            quant: r.str()?,
            backend: r.str()?,
            workers: r.u32()?,
            prompt_tokens: r.u32()?,
            output_tokens: r.u32()?,
            prefill_tok_s: r.f32()?,
            decode_tok_s: r.f32()?,
            ttft_ms: r.f32()?,
            evidence: r.str()?,
            build_id: r.str()?,
        };
        r.finish()?;
        Ok(v)
    }
}

// ---- diagnostic log (v1) -----------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Info = 0,
    Warn = 1,
    Error = 2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogRecord {
    pub ts: u64,
    pub level: LogLevel,
    pub text: String,
}

impl LogRecord {
    pub const CURRENT_VERSION: u16 = 1;

    /// Encodes one framed record; `text` is clipped to [`LOG_TEXT_MAX`] bytes
    /// on a character boundary.
    pub fn encode(&self) -> Result<Vec<u8>, PersistError> {
        let mut end = self.text.len().min(LOG_TEXT_MAX);
        while !self.text.is_char_boundary(end) {
            end -= 1;
        }
        let mut w = Writer::default();
        w.u64(self.ts);
        w.u8(self.level as u8);
        w.str(&self.text[..end])?;
        frame(Kind::LogRecord, Self::CURRENT_VERSION, &w.buf)
    }

    fn decode_payload(version: u16, payload: &[u8]) -> Result<Self, PersistError> {
        check_version(Kind::LogRecord, version, Self::CURRENT_VERSION)?;
        let mut r = Reader::new(payload);
        let ts = r.u64()?;
        let level = match r.u8()? {
            0 => LogLevel::Info,
            1 => LogLevel::Warn,
            2 => LogLevel::Error,
            _ => return Err(PersistError::Corrupt("unknown log level")),
        };
        let text = r.str()?;
        r.finish()?;
        Ok(Self { ts, level, text })
    }

    /// Decodes a segment of concatenated records. Returns every valid record
    /// before the first damage, the byte length of that valid prefix, and the
    /// error that stopped decoding, if any.
    pub fn decode_segment(buf: &[u8]) -> SegmentDecode {
        let mut records = Vec::new();
        let mut pos = 0;
        while pos < buf.len() {
            let parsed = parse_one(&buf[pos..]).and_then(|(f, used)| {
                if f.kind != Kind::LogRecord as u16 {
                    return Err(PersistError::Corrupt("wrong record kind"));
                }
                Self::decode_payload(f.version, f.payload).map(|r| (r, used))
            });
            match parsed {
                Ok((rec, used)) => {
                    records.push(rec);
                    pos += used;
                }
                Err(e) => {
                    return SegmentDecode {
                        records,
                        valid_len: pos,
                        error: Some(e),
                    }
                }
            }
        }
        SegmentDecode {
            records,
            valid_len: pos,
            error: None,
        }
    }
}

/// Result of [`LogRecord::decode_segment`].
#[derive(Debug)]
pub struct SegmentDecode {
    pub records: Vec<LogRecord>,
    /// Bytes of `buf` that decoded cleanly (a prefix).
    pub valid_len: usize,
    pub error: Option<PersistError>,
}

#[cfg(test)]
mod prefs_tests {
    use super::*;

    #[test]
    fn a_record_without_a_screen_time_still_reads() {
        let prefs = UiPrefs {
            theme: 2,
            screen_minutes: 5,
            ..UiPrefs::default()
        };
        let new = prefs.encode().unwrap();
        assert_eq!(UiPrefs::decode(&new).unwrap(), prefs);
        // Version 1: the same fields without the last one.
        let (_, payload) = parse_exact(&new, Kind::Prefs).unwrap();
        let old = frame(Kind::Prefs, 1, &payload[..payload.len() - 4]).unwrap();
        let read = UiPrefs::decode(&old).unwrap();
        assert_eq!((read.theme, read.screen_minutes), (2, 0));
    }
}
