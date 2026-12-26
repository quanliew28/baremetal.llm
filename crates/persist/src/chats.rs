//! Names a person gives their chats, and a chat as plain text.
//!
//! A name is kept beside the chats, not in them. A loaded chat carries it as its
//! title; saving a chat that is already there keeps the title it was first saved
//! with, so that taking the name away gives that title back.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::codec::{frame, parse_exact, Kind, Reader, Writer};
use crate::{ConversationRecord, PersistError, Role, Store};

pub const CHAT_NAMES_PATH: &str = "bmllm/names.bin";
/// The longest name, in bytes of UTF-8.
pub const MAX_CHAT_NAME: usize = 120;
/// No more names than there may be chats, with room to spare.
const MAX_NAMES: usize = 64;
const MAX_BYTES: usize = 16 * 1024;
const VERSION: u16 = 1;

type Names = Vec<(u32, String)>;

fn encode(names: &Names) -> Result<Vec<u8>, PersistError> {
    let mut w = Writer::default();
    w.u8(names.len() as u8);
    for (id, name) in names {
        w.u32(*id);
        w.str(name)?;
    }
    frame(Kind::ChatNames, VERSION, &w.buf)
}

fn decode(bytes: &[u8]) -> Result<Names, PersistError> {
    let (version, payload) = parse_exact(bytes, Kind::ChatNames)?;
    if version > VERSION {
        return Err(PersistError::NewerVersion {
            kind: Kind::ChatNames,
            found: version,
            supported: VERSION,
        });
    }
    let mut r = Reader::new(payload);
    let count = usize::from(r.u8()?);
    if count > MAX_NAMES {
        return Err(PersistError::Corrupt("too many chat names"));
    }
    let mut names = Vec::with_capacity(count);
    for _ in 0..count {
        names.push((r.u32()?, r.str()?));
    }
    r.finish()?;
    Ok(names)
}

/// The chat as a person reads it: its title, then each turn. Token ids and
/// anything about the device stay out. Not encrypted.
pub fn export_text(record: &ConversationRecord) -> String {
    let mut out = String::from(record.title.as_str());
    out.push_str("\nmodel: ");
    out.push_str(&record.model_id);
    out.push('\n');
    for message in &record.messages {
        out.push_str(match message.role {
            Role::System => "\n[system]\n",
            Role::User => "\n[you]\n",
            Role::Assistant => "\n[assistant]\n",
        });
        out.push_str(&message.text);
        out.push('\n');
    }
    out
}

impl Store<'_> {
    fn chat_names(&mut self) -> Result<Names, PersistError> {
        Ok(self.load(CHAT_NAMES_PATH, decode)?.unwrap_or_default())
    }

    pub(crate) fn chat_name(&mut self, id: u32) -> Result<Option<String>, PersistError> {
        // Names that cannot be read must not hide the chats.
        let names = self.chat_names().unwrap_or_default();
        Ok(names.into_iter().find(|(n, _)| *n == id).map(|(_, s)| s))
    }

    fn save_chat_names(&mut self, names: &Names) -> Result<(), PersistError> {
        self.save_single(
            CHAT_NAMES_PATH,
            &encode(names)?,
            MAX_BYTES,
            Kind::ChatNames,
            VERSION,
        )
    }

    /// Names a saved chat. An empty name gives it back its own title.
    pub fn rename_conversation(&mut self, id: u32, name: &str) -> Result<(), PersistError> {
        let name = name.trim();
        if name.len() > MAX_CHAT_NAME || name.chars().any(char::is_control) {
            return Err(PersistError::Invalid("chat name"));
        }
        if self.load_conversation(id)?.is_none() {
            return Err(PersistError::NotFound);
        }
        let mut names = self.chat_names()?;
        names.retain(|(n, _)| *n != id);
        if !name.is_empty() {
            if names.len() >= MAX_NAMES {
                // Chats that are gone give up their names first.
                let ids: Vec<u32> = self.list_conversations()?.iter().map(|c| c.id).collect();
                names.retain(|(n, _)| ids.contains(n));
            }
            if names.len() >= MAX_NAMES {
                return Err(PersistError::TooLarge("chat names"));
            }
            names.push((id, name.to_string()));
        }
        self.save_chat_names(&names)
    }

    pub(crate) fn forget_chat_name(&mut self, id: u32) -> Result<(), PersistError> {
        let mut names = self.chat_names()?;
        let before = names.len();
        names.retain(|(n, _)| *n != id);
        if names.len() != before {
            self.save_chat_names(&names)?;
        }
        Ok(())
    }
}
