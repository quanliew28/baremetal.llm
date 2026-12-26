//! A reply as it arrives, piece by piece.
//!
//! Plain answer text is given out at once. What may be the start of a call is
//! held back. The reply at the end is the one [`call::parse_bytes`] gives for
//! the whole bytes, however they were split.

use alloc::string::String;
use alloc::vec::Vec;

use crate::call::{self, Reply, Stop, CLOSE, FUNCTION, MAX_CALLS, MAX_REPLY, OPEN, THINK_END};

/// One reply in the making. Its memory is bounded by [`MAX_REPLY`].
#[derive(Clone, Debug, Default)]
pub struct Stream {
    text: String,
    /// An unfinished character.
    pending: Vec<u8>,
    bytes: usize,
    /// Bytes of `text` given out.
    shown: usize,
    /// Where the first `<tool_call>` is.
    open: Option<usize>,
    /// Where the body begins after reasoning.
    after_think: Option<usize>,
    /// The body cannot be a JSON call.
    plain: bool,
    json: Braces,
    /// Where the next XML call is read from, after its `<tool_call>`.
    next: usize,
    /// Calls read whole.
    calls: usize,
    /// Another call has begun.
    begun: bool,
    complete: bool,
    done: bool,
}

/// How far the braces of a JSON object have come.
#[derive(Clone, Copy, Debug, Default)]
struct Braces {
    at: usize,
    depth: usize,
    string: bool,
    escape: bool,
    /// Where the object ended, and whether it was then a call.
    closed: Option<usize>,
    call: bool,
}

impl Stream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes the next bytes and returns the answer text that may be shown now.
    pub fn push(&mut self, piece: &[u8]) -> String {
        self.bytes = self.bytes.saturating_add(piece.len());
        if self.bytes > MAX_REPLY {
            self.done = true;
            return String::new();
        }
        let old = self.text.len();
        call::decode(&mut self.text, &mut self.pending, piece);
        self.look_for_tags(old);
        let end = self.showable();
        self.follow_calls(old);
        let out = self.text.get(self.shown..end).unwrap_or_default();
        let out = String::from(out);
        self.shown += out.len();
        out
    }

    /// Whether a call is whole and no further one has begun: generation may
    /// be stopped.
    pub fn call_complete(&self) -> bool {
        self.complete
    }

    /// Whether nothing that follows can matter.
    pub fn done(&self) -> bool {
        self.done
    }

    /// Bytes of the answer already returned by [`push`](Self::push). For an
    /// [`Reply::Answer`] the rest of its text is still to be shown.
    pub fn shown(&self) -> usize {
        self.shown
    }

    /// The reply, taken as complete here.
    pub fn finish(&self) -> Reply {
        if self.bytes > MAX_REPLY {
            return call::too_long();
        }
        call::read(&self.text)
    }

    /// The first occurrence of `tag` that ends after `old`.
    fn find_new(&self, tag: &str, old: usize) -> Option<usize> {
        let mut from = old.saturating_sub(tag.len());
        while !self.text.is_char_boundary(from) {
            from -= 1;
        }
        self.text.get(from..)?.find(tag).map(|at| from + at)
    }

    fn look_for_tags(&mut self, old: usize) {
        if self.after_think.is_none() {
            if let Some(at) = self.find_new(THINK_END, old) {
                self.after_think = Some(at + THINK_END.len());
                self.plain = false;
                self.json = Braces::default();
            }
        }
        let floor = match (call::thinks(&self.text), self.after_think) {
            (false, _) => 0,
            (true, Some(end)) => end,
            (true, None) => return,
        };
        if self.open.is_none() {
            if let Some(at) = self.find_new(OPEN, old.max(floor + OPEN.len()) - 1) {
                self.open = Some(at);
                self.next = at + OPEN.len();
            }
        }
    }

    /// Up to where the text is surely answer.
    fn showable(&mut self) -> usize {
        let from = self.after_think.unwrap_or(0);
        if !self.plain {
            let body = self.text.get(from..).unwrap_or_default();
            if may_be_call(body.trim_ascii_start()) {
                // Reasoning before the body is answer text.
                return from.min(self.open.unwrap_or(from));
            }
            self.plain = true;
        }
        if let Some(open) = self.open {
            return open;
        }
        let bytes = self.text.as_bytes();
        let held = (1..OPEN.len())
            .rev()
            .find(|&n| bytes.ends_with(&OPEN.as_bytes()[..n]))
            .unwrap_or(0);
        bytes.len() - held
    }

    fn follow_calls(&mut self, old: usize) {
        if !self.plain && self.follow_json() {
            return;
        }
        if self.open.is_none() || self.done {
            return;
        }
        loop {
            if self.begun || self.calls == 0 {
                // A call is read only when its end may have arrived.
                if self.find_new(CLOSE, old.max(self.next)).is_none() {
                    return;
                }
                let mut rest = self.text.get(self.next..).unwrap_or_default();
                match call::read_call(&mut rest) {
                    Ok(_) => {
                        self.next = self.text.len() - rest.len();
                        self.calls += 1;
                        self.begun = false;
                        self.complete = true;
                    }
                    Err(Stop::Cut) => return,
                    Err(Stop::Bad(_)) => {
                        self.done = true;
                        return;
                    }
                }
            }
            let rest = self.text.get(self.next..).unwrap_or_default();
            let rest = rest.trim_ascii_start();
            if let Some(after) = rest.strip_prefix(OPEN) {
                if self.calls >= MAX_CALLS {
                    self.complete = false;
                    self.done = true;
                    return;
                }
                self.next = self.text.len() - after.len();
                self.begun = true;
                self.complete = false;
            } else {
                if !rest.is_empty() {
                    if OPEN.starts_with(rest) {
                        self.complete = false;
                    } else {
                        self.complete = true;
                        self.done = true;
                    }
                }
                return;
            }
        }
    }

    /// Whether the reply is, or may still be, a JSON call; then the tags in
    /// it mean nothing.
    fn follow_json(&mut self) -> bool {
        let start = self.after_think.unwrap_or(0);
        let body = self.text.get(start..).unwrap_or_default();
        let body = body.trim_ascii_start();
        if !body.starts_with(['{', '`']) || self.open.is_some_and(|open| open < start) {
            return false;
        }
        let from = start.max(self.json.at);
        let new = self.text.as_bytes().get(from..).unwrap_or_default();
        for (i, &b) in new.iter().enumerate() {
            let j = &mut self.json;
            if j.closed.is_some() {
                break;
            }
            if j.escape {
                j.escape = false;
            } else if j.string {
                j.escape = b == b'\\';
                j.string = b != b'"';
            } else if b == b'"' {
                j.string = j.depth > 0;
            } else if b == b'{' {
                j.depth += 1;
            } else if b == b'}' && j.depth > 0 {
                j.depth -= 1;
                if j.depth == 0 {
                    j.closed = Some(from + i + 1);
                    let so_far = self.text.get(..from + i + 1).unwrap_or_default();
                    j.call = matches!(call::read(so_far), Reply::Calls(_));
                }
            }
        }
        self.json.at = self.text.len();
        let Some(end) = self.json.closed else {
            self.complete = false;
            return true;
        };
        // Only the end of a fence may follow.
        let tail = self.text.get(end..).unwrap_or_default().trim_ascii();
        self.complete =
            self.json.call && (tail.is_empty() || (body.starts_with('`') && tail == "```"));
        self.complete || (self.json.call && body.starts_with('`') && "```".starts_with(tail))
    }
}

/// Whether a body that begins like this can still turn out a call.
fn may_be_call(body: &str) -> bool {
    if body.starts_with('{') || body.starts_with(FUNCTION) || FUNCTION.starts_with(body) {
        return true;
    }
    if "```".starts_with(body) {
        return true;
    }
    let Some(inner) = body.strip_prefix("```") else {
        return false;
    };
    if "json".starts_with(inner) {
        return true;
    }
    let inner = inner
        .strip_prefix("json")
        .unwrap_or(inner)
        .trim_ascii_start();
    inner.is_empty() || inner.starts_with('{')
}
