//! Saved chats: the History page's list, and opening, continuing and
//! deleting one.

use super::{App, ChatRole, Screen};
use crate::engine::{BenchStatus, CancelOutcome, ChatTokens, EngineError};
use crate::input::ConfirmOutcome;
use crate::storage;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use persist::{ConversationInfo, ConversationRecord, Role};
use platform_api::Rect;
use storage_api::FileStore;

/// How the open chat goes on, while the model does not hold it.
#[derive(Clone, Debug)]
pub(crate) enum Resume {
    /// The model reads these with the next message.
    Tokens(ChatTokens),
    /// It can only be read, for this reason.
    ReadOnly(String),
}

impl App {
    /// Runs one operation on the saved chats. `None` without storage.
    fn with_chats<T>(&mut self, mut op: impl FnMut(&mut dyn FileStore) -> T) -> Option<T> {
        let host = self.cfg.store_host.as_mut()?;
        let mut out = None;
        host.with_store_persist(&mut |store| out = Some(op(store)));
        out
    }

    /// A time for `updated` that is after every saved chat's: the clock starts
    /// again at each boot.
    pub(super) fn next_stamp(&mut self) -> u64 {
        self.last_stamp = self.now_ns.max(self.last_stamp.saturating_add(1));
        self.last_stamp
    }

    /// Reads the list again, the chat changed last first.
    pub(super) fn refresh_history(&mut self) {
        let listed = self.with_chats(storage::list_conversations);
        self.history_notice = match listed {
            None => Some(String::from("Chats are not kept: there is no storage")),
            Some(Ok(mut chats)) => {
                chats.sort_unstable_by_key(|chat| core::cmp::Reverse((chat.updated, chat.id)));
                self.chats = chats;
                None
            }
            Some(Err(error)) => Some(format!("Chats could not be read: {error}")),
        };
        self.dirty_full = true;
    }

    pub(crate) fn chats(&self) -> &[ConversationInfo] {
        &self.chats
    }

    /// Opens a saved chat for reading. The model gets it with the next
    /// message.
    pub(super) fn open_chat(&mut self, id: u32) {
        if self.current_conversation_id() == Some(id) {
            self.navigate(Screen::Chat);
            return;
        }
        self.camera_drop();
        let loaded = self.with_chats(|store| storage::load_conversation(store, id));
        match loaded {
            Some(Ok(record)) => {
                self.new_conversation();
                self.restore_conversation_record(record);
                self.navigate(Screen::Chat);
            }
            Some(Err(error)) => {
                self.refresh_history();
                self.history_notice = Some(format!("This chat could not be read: {error}"));
            }
            None => self.refresh_history(),
        }
    }

    /// The Delete button of a row: the second tap within the confirm time
    /// deletes.
    pub(super) fn tap_delete_chat(&mut self, id: u32, button: Rect) {
        match self.confirm.on_tap(button, self.now_ns) {
            ConfirmOutcome::Confirmed => {
                self.api_yield();
                let removed = self.with_chats(|store| storage::remove_conversation(store, id));
                if self.current_conversation_id() == Some(id) && removed == Some(Ok(())) {
                    // Not saved again by what ends the reply.
                    self.set_current_chat(None);
                    self.new_conversation();
                }
                if let Some(engine) = self.cfg.engine_mut() {
                    engine.forget_chats();
                }
                self.refresh_history();
                match removed {
                    Some(Err(error)) => {
                        self.history_notice = Some(format!("This chat was not deleted: {error}"));
                    }
                    _ => self.push_log("history: chat deleted"),
                }
            }
            _ => self.dirty_full = true,
        }
    }

    pub(super) fn set_current_chat(&mut self, record: Option<ConversationRecord>) {
        self.resume = record.as_ref().map(|record| {
            if record.model_id != self.selected_model_id {
                Resume::ReadOnly(format!("this chat is from {}", record.model_id))
            } else if !record.tokens_saved {
                Resume::ReadOnly(String::from("saved by an older version"))
            } else {
                Resume::Tokens(ChatTokens {
                    generated: record.token_history(),
                    template: record.template_tokens.clone(),
                })
            }
        });
        self.current_conversation = record;
    }

    /// Why the open chat cannot be continued, if so.
    pub(crate) fn read_only_reason(&self) -> Option<String> {
        match self.resume.as_ref()? {
            Resume::ReadOnly(why) => Some(why.clone()),
            Resume::Tokens(tokens) => match self.cfg.engine()?.check_chat(tokens) {
                Ok(()) => None,
                Err(EngineError::ContextExhausted) => {
                    Some(String::from("too long for the context length"))
                }
                Err(error) => Some(String::from(error.message())),
            },
        }
    }

    /// Hands an opened chat to the engine just before its next message.
    pub(super) fn restore_to_engine(&mut self) -> Result<(), EngineError> {
        let Some(Resume::Tokens(tokens)) = self.resume.as_ref() else {
            return Ok(());
        };
        match self.cfg.engine_mut() {
            // Nothing the model has to know: a chat with no finished turn.
            Some(engine) if *tokens == ChatTokens::default() => {
                engine.reset();
                Ok(())
            }
            Some(engine) => engine.restore_chat(tokens),
            None => Ok(()),
        }
    }

    /// Puts what the model now holds into the open chat's record.
    pub(super) fn sync_chat_tokens(&mut self) {
        // What a job has in the engine is not the chat.
        if self.is_generating() || self.resume.is_some() {
            return;
        }
        let tokens = self.cfg.engine().and_then(|engine| engine.chat_tokens());
        if let Some(record) = self.current_conversation.as_mut() {
            match tokens {
                Some(tokens) => record.set_token_history(tokens.generated, tokens.template),
                None => record.tokens_saved = false,
            }
        }
    }

    /// A message the model dropped is not part of the chat. A chat without
    /// any other is not kept.
    pub(super) fn drop_unsent_message(&mut self) {
        let outcome = self.cfg.engine().and_then(|e| e.last_cancel_outcome());
        let rolled_back = matches!(outcome, Some(CancelOutcome::RolledBack) | None);
        let Some(record) = self.current_conversation.as_mut().filter(|_| rolled_back) else {
            return;
        };
        while let Some(message) = record.messages.pop() {
            if message.role == Role::User {
                break;
            }
        }
        if record.messages.is_empty() {
            let id = record.id;
            let _ = self.with_chats(|store| storage::remove_conversation(store, id));
            self.current_conversation = None;
        }
    }

    /// Whether a reply or a benchmark runs.
    pub fn is_busy(&self) -> bool {
        self.engine_active || matches!(self.bench_status, BenchStatus::Running { .. })
    }

    /// Adds a chat from another device or an earlier start, as the one changed
    /// last. It replaces none; one that is there already stays as it is.
    pub fn import_chat(&mut self, mut record: ConversationRecord) -> Result<u32, String> {
        if let Some(same) = self.export_chats()?.iter().find(|chat| {
            chat.messages == record.messages
                && chat.model_id == record.model_id
                && chat.title == record.title
        }) {
            return Ok(same.id);
        }
        record.updated = self.next_stamp();
        let open = self.current_conversation_id();
        let saved = self.with_chats(|store| {
            record.id = storage::next_conversation_id(store)?;
            storage::save_conversation(store, &record, open)?;
            Ok(record.id)
        });
        let saved = saved.unwrap_or_else(|| Err(String::from("no storage")));
        self.refresh_history();
        saved
    }

    /// The saved chats, oldest first, to copy them elsewhere.
    pub fn export_chats(&mut self) -> Result<Vec<ConversationRecord>, String> {
        let chats = self.with_chats(|store| {
            let mut list = storage::list_conversations(store)?;
            list.sort_unstable_by_key(|chat| (chat.updated, chat.id));
            list.iter()
                .map(|chat| storage::load_conversation(store, chat.id))
                .collect()
        });
        chats.unwrap_or_else(|| Err(String::from("no storage")))
    }

    pub(super) fn say_read_only(&mut self, why: &str) {
        let line = format!("(not sent: read only, {why}; New starts a chat)");
        self.append_line(ChatRole::Warning, &line);
    }
}
