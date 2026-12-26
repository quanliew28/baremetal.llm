//! Cuts a reply into pieces to speak while it still grows.

use alloc::string::String;

/// Characters of the longest piece: the default, and the limits.
pub const PIECE: usize = 200;
pub const MIN_PIECE: usize = 16;
pub const MAX_PIECE: usize = 1_000;

/// Words whose full stop does not end a sentence, lower case.
const ABBREVIATIONS: [&str; 19] = [
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "e.g", "i.e", "jr", "sr", "approx", "encik", "en",
    "pn", "tn", "cik", "jln", "bhd",
];

pub struct Splitter {
    text: String,
    chars: usize,
    longest: usize,
}

impl core::fmt::Debug for Splitter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Splitter")
            .field("chars", &self.chars)
            .field("longest", &self.longest)
            .finish_non_exhaustive()
    }
}

impl Default for Splitter {
    fn default() -> Self {
        Self::new(PIECE)
    }
}

fn wide_stop(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '；' | '…')
}

fn closer(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | ')' | ']' | '”' | '’' | '」' | '』' | '）' | '】'
    )
}

/// Whether `next` shows that `text` is a whole sentence.
fn ends(text: &str, next: char) -> bool {
    let bare = text.trim_end_matches(closer);
    let Some(last) = bare.chars().next_back() else {
        return false;
    };
    // More marks or a closing quote may still belong to it.
    if closer(next) || wide_stop(next) || matches!(next, '.' | '!' | '?') {
        return false;
    }
    if wide_stop(last) {
        return true;
    }
    if !next.is_whitespace() {
        return false;
    }
    match last {
        '!' | '?' | ';' => true,
        '.' => !abbreviated(&bare[..bare.len() - 1]),
        _ => false,
    }
}

/// Whether the word before a full stop keeps the sentence going.
fn abbreviated(before: &str) -> bool {
    let word = before
        .rsplit(|c: char| c.is_whitespace() || c == '(')
        .next()
        .unwrap_or("");
    let mut chars = word.chars();
    // An initial, as in "J. Smith".
    let initial = matches!((chars.next(), chars.next()), (Some(c), None) if c.is_ascii_uppercase() && c != 'I');
    // The number of a list: digits and nothing before them.
    let item =
        !word.is_empty() && word == before.trim() && word.chars().all(|c| c.is_ascii_digit());
    initial || item || ABBREVIATIONS.iter().any(|a| word.eq_ignore_ascii_case(a))
}

fn speak(piece: &str, out: &mut impl FnMut(&str)) {
    let piece = piece.trim();
    if piece.chars().any(char::is_alphanumeric) {
        out(piece);
    }
}

impl Splitter {
    /// `longest` in characters, held to [`MIN_PIECE`]..=[`MAX_PIECE`].
    pub fn new(longest: usize) -> Self {
        Self {
            text: String::new(),
            chars: 0,
            longest: longest.clamp(MIN_PIECE, MAX_PIECE),
        }
    }

    /// Takes more of the reply; gives `out` each piece that is complete.
    pub fn push(&mut self, more: &str, mut out: impl FnMut(&str)) {
        for c in more.chars() {
            if c == '\n' || ends(&self.text, c) {
                self.cut(self.text.len(), &mut out);
            }
            if self.chars == 0 && c.is_whitespace() {
                continue;
            }
            self.text.push(c);
            self.chars += 1;
            if self.chars > self.longest {
                self.cut(self.break_point(), &mut out);
            }
        }
    }

    /// The reply is over: gives what is left.
    pub fn finish(&mut self, mut out: impl FnMut(&str)) {
        self.cut(self.text.len(), &mut out);
    }

    pub fn reset(&mut self) {
        self.text.clear();
        self.chars = 0;
    }

    fn cut(&mut self, at: usize, out: &mut impl FnMut(&str)) {
        speak(&self.text[..at], out);
        self.text.drain(..at);
        let lead = self.text.len() - self.text.trim_start().len();
        self.text.drain(..lead);
        self.chars = self.text.chars().count();
    }

    /// Where to cut a piece that is too long: after a comma, else at a space,
    /// else before the last character.
    fn break_point(&self) -> usize {
        let last = self.text.char_indices().next_back().map_or(0, |(at, _)| at);
        let head = &self.text[..last];
        let after = |found: Option<(usize, char)>| found.map(|(at, c)| at + c.len_utf8());
        // A comma between digits belongs to a number.
        let comma = head.char_indices().rfind(|&(at, c)| {
            matches!(c, '，' | '、' | '：')
                || (matches!(c, ',' | ':') && self.text[at + 1..].starts_with(' '))
        });
        after(comma)
            .or_else(|| after(head.char_indices().rfind(|&(_, c)| c.is_whitespace())))
            .unwrap_or(last)
    }
}
