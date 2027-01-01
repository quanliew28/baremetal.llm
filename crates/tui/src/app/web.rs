//! The chat for a web page: what it shows as JSON, and what the page may do.
//! Everything goes through the functions a finger uses.

use super::{App, ChatRole, Screen};
use crate::engine::{BenchStatus, EngineError, EngineStep, Media, WAV_HEAD};
use crate::model_host::ModelListing;
use alloc::format;
use alloc::string::String;
use core::fmt::Write;
use inference_core::speech::RATE;
use persist::{PersistError, Quotas, Store};
use storage_api::StorageError;

/// Why a request was not done, for the page to show.
pub type Refusal = &'static str;

const BUSY: Refusal = "The model is answering. Stop it first.";

pub(super) fn quote(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// FNV-1a.
struct Hash(u64);

impl Hash {
    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        // Two texts are not the same as one that is both.
        self.0 = (self.0 ^ 0x1ff).wrapping_mul(0x100_0000_01b3);
    }
}

impl App {
    fn web_lines(&self, n: usize) -> Hash {
        let mut h = Hash(0xcbf2_9ce4_8422_2325);
        for l in &self.chat.lines[..n] {
            h.add(&[l.role as u8, u8::from(l.struck)]);
            h.add(l.text.as_bytes());
        }
        h
    }

    fn web_note(&self) -> Option<String> {
        self.wait_line_now()
            .map(|(text, _)| text)
            .or_else(|| self.thermal_warning.clone())
            .or_else(|| self.model_failed_reason().map(String::from))
    }

    /// The page's address and code, shown on the System page; `None`: no page.
    pub fn set_web_line(&mut self, line: Option<String>) {
        self.web_line = line;
        self.dirty_full = true;
    }

    /// Changes when anything [`Self::web_chat`] tells changes.
    pub fn web_version(&self) -> u64 {
        let mut h = self.web_lines(self.chat.lines.len());
        h.add(&[
            u8::from(self.engine_active),
            u8::from(self.is_model_ready()),
            u8::from(self.speaking),
            u8::from(self.thermal_prompt_queued),
            u8::from(self.speech_wanted),
        ]);
        h.add(&self.said_count.to_le_bytes());
        if let Some(talk) = self.cfg.engine().and_then(|e| e.spoken()) {
            h.add(&talk.id.to_le_bytes());
            h.add(&talk.wav.len().to_le_bytes());
            h.add(&[u8::from(talk.more), u8::from(talk.cut)]);
        }
        h.add(self.model_name().as_bytes());
        h.add(self.web_note().unwrap_or_default().as_bytes());
        h.0
    }

    /// The chat, without the first `have` lines if their hash is `hash`: what
    /// `keep` was in an earlier answer. The last line may still grow, so it is
    /// not counted in `keep`.
    pub fn web_chat(&self, version: u64, have: usize, hash: u64) -> String {
        let lines = &self.chat.lines;
        let from = match have <= lines.len() && self.web_lines(have).0 == hash {
            true => have,
            false => 0,
        };
        let settled = lines.len().saturating_sub(1);
        let mut out = format!(
            "{{\"v\":\"{version}\",\"from\":{from},\"have\":{settled},\"keep\":\"{}\",\"busy\":{},\"ready\":{},\"model\":",
            self.web_lines(settled).0,
            // Also while a question or its speech waits for the phone to cool.
            self.engine_active || self.thermal_prompt_queued || self.speech_wanted,
            self.is_model_ready(),
        );
        quote(&mut out, self.model_name());
        out.push_str(",\"note\":");
        quote(&mut out, &self.web_note().unwrap_or_default());
        let stats = self.stats();
        let _ = write!(
            out,
            ",\"used\":{},\"room\":{},\"sees\":{}",
            stats.context_used,
            stats.context_limit,
            self.cfg.engine().is_some_and(|e| e.sees().is_some())
        );
        let talk = self.cfg.engine().and_then(|e| e.spoken());
        let (id, wav, more, cut) = match &talk {
            Some(t) => (t.id, t.wav, t.more, t.cut),
            None => (
                self.said_count,
                self.said.as_deref().unwrap_or_default(),
                false,
                false,
            ),
        };
        // `said` tells of a whole sound, the others of one that grows.
        let samples = wav.len().saturating_sub(WAV_HEAD) / 2;
        let said = if more || samples == 0 { 0 } else { id };
        let talk = if more || samples > 0 { id } else { 0 };
        let _ = write!(
            out,
            ",\"speaking\":{},\"said\":{said},\"talk\":{talk},\"samples\":{samples},\"more\":{more},\"cut\":{cut}",
            self.speaking
        );
        if let Some(rate) = stats.decode_tok_s.filter(|r| r.is_finite()) {
            let _ = write!(out, ",\"rate\":{rate:.1}");
        }
        if let Some(ns) = self.cfg.engine().and_then(|e| e.picture_ns()) {
            let _ = write!(out, ",\"looked_ms\":{}", ns / 1_000_000);
        }
        out.push_str(",\"lines\":[");
        for (i, l) in lines[from..].iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let (role, text) = match l.role {
                ChatRole::User => ("user", l.text.strip_prefix("> ").unwrap_or(&l.text)),
                ChatRole::Assistant => ("reply", l.text.as_str()),
                ChatRole::Meta => ("note", l.text.as_str()),
                ChatRole::Warning | ChatRole::Error => ("error", l.text.as_str()),
            };
            let _ = write!(
                out,
                "{{\"role\":\"{role}\",\"struck\":{},\"text\":",
                l.struck
            );
            quote(&mut out, text);
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    fn web_idle(&self) -> Result<(), Refusal> {
        match self.engine_active || matches!(self.bench_status, BenchStatus::Running { .. }) {
            true => Err(BUSY),
            false => Ok(()),
        }
    }

    /// Send a message. What was being typed on the phone stays there.
    pub fn web_send(&mut self, text: &str, media: Option<Media>) -> Result<(), Refusal> {
        self.web_idle()?;
        let text = text.trim();
        if text.starts_with('/') {
            return Err("Commands work on the phone only.");
        }
        if !self.is_model_ready() {
            return Err("No model is loaded.");
        }
        if self.read_only_reason().is_some() {
            return Err("This chat is read only. Start a new one.");
        }
        if self.thermal_prompt_queued {
            return Err("A message is already waiting.");
        }
        if media.is_some() {
            self.api_yield();
            self.load_media_file()?;
        }
        // A picture taken on the phone waits for the phone's own question.
        let kept = core::mem::replace(&mut self.media, media);
        self.said = None;
        self.speech_wanted = false;
        // Also while the question waits: the old reply is not its answer.
        if let Some(engine) = self.cfg.engine_mut() {
            engine.forget_speech();
        }
        let typed = core::mem::take(&mut self.chat.prompt);
        let cursor = core::mem::replace(&mut self.chat.cursor, 0);
        self.chat.prompt = text.chars().collect();
        self.navigate(Screen::Chat);
        self.submit_prompt();
        // One that waits for the phone to cool is sent from the prompt.
        let waits = self.thermal_prompt_queued;
        self.set_aside = Some((typed, cursor, kept));
        if !waits {
            self.put_back();
        }
        self.mark_prompt();
        if !waits && !self.engine_active {
            return Err("The question could not be asked. The chat says why.");
        }
        Ok(())
    }

    /// The composer and the picture as they were before a question from the
    /// page or by voice.
    pub(super) fn put_back(&mut self) {
        if let Some((typed, cursor, media)) = self.set_aside.take() {
            self.chat.prompt = typed;
            self.chat.cursor = cursor;
            self.media = media;
            self.dirty_full = true;
        }
    }

    /// Nothing is being written or said, and some of the reply is unsaid.
    pub fn web_unsaid(&self) -> bool {
        !self.web_busy()
            && self
                .cfg
                .engine()
                .and_then(|e| e.spoken())
                .is_some_and(|talk| talk.more)
    }

    /// Waiting for the phone to cool.
    pub fn web_cooling(&self) -> bool {
        self.thermal_prompt_queued || self.speech_wanted
    }

    /// Say a reply, a sentence at a time: the one being written as it comes,
    /// else what is left of that, else the last one. [`Self::web_said`] has
    /// the sound made so far.
    pub fn web_speak(&mut self) -> Result<(), Refusal> {
        let writing = self.engine_active && !self.speaking;
        if !writing {
            self.web_idle()?;
        }
        if !self.is_model_ready() {
            return Err("No model is loaded.");
        }
        if self.thermal_prompt_queued || self.thermal_cooldown_remaining_ns(self.now_ns) > 0 {
            // The pause after a reply, mostly: the question may wait as well.
            self.speech_wanted = true;
            return Ok(());
        }
        let lines = &self.chat.lines;
        let asked = lines.iter().rposition(|l| l.role == ChatRole::User);
        // While one is written, the one before it is not it.
        let from = if writing {
            asked.map_or(0, |at| at + 1)
        } else {
            0
        };
        let reply = lines[from..]
            .iter()
            .rev()
            .find(|l| l.role == ChatRole::Assistant && !l.struck);
        let text = reply.map(|l| l.text.clone()).unwrap_or_default();
        if !writing {
            self.api_yield();
        }
        self.load_media_file()?;
        let engine = self.cfg.engine_mut().ok_or("No model is loaded.")?;
        let begun = if writing {
            engine.speak_along(&text)
        } else if engine.speak_resume() {
            Ok(())
        } else {
            engine.speak(&text)
        };
        if let Err(error) = begun {
            self.push_log(&format!("speech: {}", error.message()));
            return Err(match error {
                EngineError::EmptyInput => "There is no reply to say.",
                _ => "This reply cannot be said. The phone's log says why.",
            });
        }
        self.said = None;
        // While a reply is written its steps stay the reply's.
        if !writing {
            self.speaking = true;
            self.engine_active = true;
            self.sent_ns = self.now_ns;
            self.mark_prompt();
        }
        self.push_log("speech: started");
        Ok(())
    }

    /// A message waits, a reply is written or it is being said.
    pub fn web_busy(&self) -> bool {
        self.engine_active || self.thermal_prompt_queued || self.speech_wanted
    }

    /// Drops the sound of the last reply.
    pub fn web_forget_said(&mut self) {
        self.said = None;
    }

    /// A line above the composer; `None` takes it away.
    pub fn set_voice_line(&mut self, line: Option<&'static str>) {
        self.voice_line = line;
    }

    /// The speech as a WAV file, as far as it is made.
    pub fn web_said(&self) -> Option<&[u8]> {
        match self.cfg.engine().and_then(|e| e.spoken()) {
            Some(talk) => Some(talk.wav).filter(|w| w.len() > WAV_HEAD),
            None => self.said.as_deref(),
        }
    }

    pub(super) fn handle_speech_step(&mut self, step: EngineStep) {
        let line = match step {
            EngineStep::Progress | EngineStep::Token(_) => return,
            EngineStep::Done => {
                let whole = self.cfg.engine_mut().and_then(|e| {
                    let id = e.spoken()?.id;
                    Some((id, e.take_spoken()?))
                });
                let samples = whole.as_ref().map_or(0, |(_, w)| (w.len() - WAV_HEAD) / 2);
                if let Some((id, wav)) = whole {
                    self.said_count = id;
                    self.said = Some(wav);
                }
                let ms = samples * 1000 / RATE;
                format!("speech: {}.{} s of sound", ms / 1000, ms % 1000 / 100)
            }
            EngineStep::Error(error) => format!("speech: {}", error.message()),
            EngineStep::Idle => String::from("speech: ended"),
        };
        self.engine_active = false;
        self.speaking = false;
        self.push_log(&line);
        self.mark_prompt();
    }

    /// Gives the model its encoders, once.
    pub(super) fn load_media_file(&mut self) -> Result<(), Refusal> {
        match self.cfg.engine().and_then(|e| e.sees()) {
            Some(true) => return Ok(()),
            Some(false) => {}
            None => return Err("This model takes text only. LFM3 takes pictures and sounds."),
        }
        let file = match self.cfg.model_host.as_mut() {
            Some(host) => host.media_file(),
            None => return Err("The encoders are not on this phone."),
        };
        let given = match (file, self.cfg.engine_mut()) {
            (Ok(file), Some(engine)) => {
                let given = engine.give_media_file(file);
                given.map_err(|e| String::from(e.message()))
            }
            (Err(error), _) => Err(error.ui_message()),
            (_, None) => Err(String::from("no model")),
        };
        given.map_err(|why| {
            self.push_log(&format!("pictures: {why}"));
            "The encoders could not be loaded. The phone's log says why."
        })
    }

    pub fn web_new(&mut self) -> Result<(), Refusal> {
        self.web_idle()?;
        self.said = None;
        self.new_conversation();
        Ok(())
    }

    /// The saved chats, newest first.
    pub fn web_chats(&mut self) -> String {
        self.refresh_history();
        let mut out = String::from("[");
        for (i, c) in self.chats().iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let open = self.current_conversation_id() == Some(c.id);
            let _ = write!(
                out,
                "{{\"id\":{},\"messages\":{},\"open\":{open},\"title\":",
                c.id, c.messages
            );
            quote(&mut out, &c.title);
            out.push('}');
        }
        out.push(']');
        out
    }

    pub fn web_open(&mut self, id: u32) -> Result<(), Refusal> {
        self.web_idle()?;
        self.open_chat(id);
        match self.current_conversation_id() == Some(id) {
            true => Ok(()),
            false => Err("That chat could not be read."),
        }
    }

    /// Names a saved chat; an empty name gives it back its own title.
    pub fn web_rename(&mut self, id: u32, name: &str) -> Result<(), Refusal> {
        self.web_idle()?;
        let mut done = Err(PersistError::Storage(StorageError::Unsupported));
        if let Some(host) = self.cfg.store_host.as_mut() {
            host.with_store_persist(&mut |store| {
                done = Store::open(store, Quotas::default()).rename_conversation(id, name);
            });
        }
        done.map_err(|error| match error {
            PersistError::Invalid(_) => "A name is one line of at most 120 bytes.",
            PersistError::NotFound => "There is no such chat.",
            PersistError::TooLarge(_) => "Too many chats have names of their own.",
            _ => "The chat could not be renamed.",
        })?;
        self.refresh_history();
        self.push_log("history: chat renamed");
        Ok(())
    }

    /// A saved chat as its title and its text.
    pub fn web_export(&mut self, id: u32) -> Result<(String, String), Refusal> {
        let mut read = Ok(None);
        if let Some(host) = self.cfg.store_host.as_mut() {
            host.with_store_persist(&mut |store| {
                read = Store::open(store, Quotas::default()).load_conversation(id);
            });
        }
        match read {
            Ok(Some(record)) => {
                let text = persist::export_text(&record);
                Ok((record.title, text))
            }
            Ok(None) => Err("There is no such chat."),
            Err(_) => Err("That chat could not be read."),
        }
    }

    pub fn web_models(&mut self) -> String {
        let changed =
            |host: &mut alloc::boxed::Box<dyn crate::model_host::ModelHost>| host.changed();
        // A list made during a load would move the ids under it.
        if self.models_listing.is_none()
            || !self.is_loading() && self.cfg.model_host.as_mut().is_some_and(changed)
        {
            self.refresh_models();
        }
        let mut out = String::from("[");
        let entries = self.models_listing.iter().flat_map(|l| &l.entries);
        for (i, e) in entries.enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"size\":{},\"supported\":{},\"current\":{},\"id\":",
                e.size,
                e.supported,
                e.model_id == self.selected_model_id()
            );
            quote(&mut out, &e.model_id);
            out.push_str(",\"name\":");
            quote(&mut out, &e.name);
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Whether the model could be asked for: [`Self::web_model`] takes long,
    /// and the page is answered before it.
    pub fn web_may_load(&mut self, id: &str) -> Result<(), Refusal> {
        self.web_idle()?;
        // It may have come after the list was made, which nobody looked at since.
        let known = |l: &ModelListing| l.entries.iter().any(|e| e.model_id == id);
        if !self.models_listing.as_ref().is_some_and(known) {
            self.refresh_models();
        }
        let mut entries = self.models_listing.iter().flat_map(|l| &l.entries);
        match entries.find(|e| e.model_id == id) {
            Some(e) if e.supported => Ok(()),
            Some(_) => Err("This phone cannot run that model."),
            None => Err("There is no such model."),
        }
    }

    /// Load another model. Returns when it is there, or was refused.
    pub fn web_model(&mut self, id: &str) {
        if self.web_may_load(id).is_err() {
            return;
        }
        let entries = self.models_listing.as_ref().map(|l| &l.entries);
        if let Some(at) = entries.and_then(|e| e.iter().position(|e| e.model_id == id)) {
            self.model_selected = at;
            self.confirm_model_select();
        }
    }
}
