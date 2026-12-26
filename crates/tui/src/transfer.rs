//! Copies the saved chats to a computer and back, over the console.
//!
//! Lines in (from the serial backend) and lines out:
//!
//! ```text
//! chats save            CHATS BEGIN <n>
//!                       CHAT <i> <length>
//!                       DATA <i> <offset> <hex>   (repeated)
//!                       CHATS END
//! chat begin <length>   CHAT READY
//! chat data <offset> <hex>
//! chat end              CHAT LOADED <id>
//! ```
//!
//! What is sent is the record as [`persist`] frames it, with its own checksum,
//! so either side finds a damaged or missing line. Anything out of order ends
//! that chat with `CHAT ERROR <why>`; the others are not affected.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use persist::{ConversationRecord, Quotas};

use crate::app::App;

/// Bytes on one line out.
const OUT_BYTES: usize = 128;
/// Bytes on one line in, which [`crate::input::MAX_SERIAL_LINE`] limits.
pub const IN_BYTES: usize = 64;
/// Lines written between two looks at the input.
const LINES_PER_TURN: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransferCommand {
    Save,
    Begin { length: usize },
    Data { offset: usize, bytes: Vec<u8> },
    End,
}

impl TransferCommand {
    /// Parses what follows `chats` (`word` is "chats") or `chat`.
    pub(crate) fn parse(word: &str, rest: &str) -> Option<Self> {
        let mut args = rest.split_whitespace();
        let command = match (word, args.next()?) {
            ("chats", "save") => Self::Save,
            ("chat", "begin") => Self::Begin {
                length: args.next()?.parse().ok()?,
            },
            ("chat", "data") => Self::Data {
                offset: args.next()?.parse().ok()?,
                bytes: from_hex(args.next()?)?,
            },
            ("chat", "end") => Self::End,
            _ => return None,
        };
        args.next().is_none().then_some(command)
    }
}

fn from_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || text.len() > 2 * IN_BYTES {
        return None;
    }
    let digit = |b: u8| char::from(b).to_digit(16);
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| Some((digit(pair[0])? * 16 + digit(pair[1])?) as u8))
        .collect()
}

fn to_hex(bytes: &[u8]) -> String {
    let digits = b"0123456789abcdef";
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        out.push(char::from(digits[usize::from(b >> 4)]));
        out.push(char::from(digits[usize::from(b & 15)]));
    }
    out
}

#[derive(Debug)]
struct Sending {
    chats: Vec<ConversationRecord>,
    index: usize,
    /// The record being sent, and how much of it went out.
    bytes: Vec<u8>,
    offset: usize,
}

/// Both directions; at most one chat is held as bytes in each.
#[derive(Debug, Default)]
pub struct Transfer {
    sending: Option<Sending>,
    /// The chat coming in, and its announced length.
    incoming: Option<(Vec<u8>, usize)>,
}

impl Transfer {
    /// Whether lines of a chat are still on their way out.
    pub fn is_sending(&self) -> bool {
        self.sending.is_some()
    }

    pub fn handle(&mut self, command: TransferCommand, app: &mut App, out: &mut dyn FnMut(&str)) {
        // A reply is being added to a chat, and its time is not ours.
        if app.is_busy() {
            self.incoming = None;
            out("CHAT ERROR busy: stop the reply or benchmark first");
            return;
        }
        let result = match command {
            TransferCommand::Save => self.begin_save(app, out),
            TransferCommand::Begin { length } => self.begin_load(length, out),
            TransferCommand::Data { offset, bytes } => self.add(offset, &bytes),
            TransferCommand::End => self.finish_load(app, out),
        };
        if let Err(why) = result {
            self.incoming = None;
            out(&format!("CHAT ERROR {why}"));
        }
    }

    fn begin_save(&mut self, app: &mut App, out: &mut dyn FnMut(&str)) -> Result<(), String> {
        let chats = app.export_chats()?;
        out(&format!("CHATS BEGIN {}", chats.len()));
        self.sending = Some(Sending {
            chats,
            index: 0,
            bytes: Vec::new(),
            offset: 0,
        });
        Ok(())
    }

    fn begin_load(&mut self, length: usize, out: &mut dyn FnMut(&str)) -> Result<(), String> {
        if length == 0 || length > Quotas::default().conversation_bytes {
            return Err(String::from("the length is out of range"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| String::from("no memory"))?;
        self.incoming = Some((bytes, length));
        out("CHAT READY");
        Ok(())
    }

    fn add(&mut self, offset: usize, data: &[u8]) -> Result<(), String> {
        let (bytes, length) = self.incoming.as_mut().ok_or("no chat was begun")?;
        if offset != bytes.len() || offset + data.len() > *length {
            return Err(format!("expected offset {}", bytes.len()));
        }
        bytes.extend_from_slice(data);
        Ok(())
    }

    fn finish_load(&mut self, app: &mut App, out: &mut dyn FnMut(&str)) -> Result<(), String> {
        let (bytes, length) = self.incoming.take().ok_or("no chat was begun")?;
        if bytes.len() != length {
            return Err(format!("{} of {length} bytes arrived", bytes.len()));
        }
        let record = ConversationRecord::decode(&bytes).map_err(|error| error.ui_message())?;
        let id = app.import_chat(record)?;
        out(&format!("CHAT LOADED {id}"));
        Ok(())
    }

    /// Writes the next few lines of a save. Call between input polls.
    pub fn pump(&mut self, out: &mut dyn FnMut(&str)) {
        for _ in 0..LINES_PER_TURN {
            let Some(s) = self.sending.as_mut() else {
                return;
            };
            if s.offset < s.bytes.len() {
                let end = (s.offset + OUT_BYTES).min(s.bytes.len());
                let hex = to_hex(&s.bytes[s.offset..end]);
                out(&format!("DATA {} {} {hex}", s.index - 1, s.offset));
                s.offset = end;
            } else if let Some(chat) = s.chats.get(s.index) {
                // What does not encode was not saved either.
                s.bytes = chat.encode().unwrap_or_default();
                s.offset = 0;
                out(&format!("CHAT {} {}", s.index, s.bytes.len()));
                s.index += 1;
            } else {
                self.sending = None;
                out("CHATS END");
            }
        }
    }
}
