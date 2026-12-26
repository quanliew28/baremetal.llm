//! Tokenizer built from GGUF metadata (`tokenizer.ggml.*`).
//!
//! Supports SentencePiece-style (`tokenizer.ggml.model = "llama"`, matching
//! llama.cpp's `llm_tokenizer_spm`) and GPT-2 byte-level BPE
//! (`tokenizer.ggml.model = "gpt2"` with merges and the `smollm`/`default`
//! pre-tokenizer rules, matching llama.cpp's `llm_tokenizer_bpe`).
//! `no_std + alloc`, no `unsafe`.
//!
//! OWNER: Agent D.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod unicode_tables;

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;
use model_format::{Gguf, MetaValue};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    MissingVocab,
    UnsupportedModel,
    BadVocab,
    TooManyTokens,
    /// A special-token id that names no token: negative, too wide or past the
    /// end of the vocabulary.
    BadTokenId {
        key: &'static str,
        id: i128,
        vocab: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelKind {
    Spm,
    Gpt2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreType {
    SmolLm,
    Gpt2Default,
    Qwen35,
    /// Llama 3 rules; a word that is in the vocabulary is taken whole.
    Llama3,
}

#[derive(Clone, Copy, Debug)]
struct MergeEntry {
    offset: u32,
    len: u32,
    rank: u32,
}

/// Compact, fallibly-built GPT-2 merge table: keys (`left \0 right`) live in a
/// single byte arena and sorted index entries. Binary search compares the
/// requested `left`/`right` without allocating a key string.
#[derive(Debug, Default)]
struct MergeTable {
    data: Vec<u8>,
    entries: Vec<MergeEntry>,
}

fn merge_key_cmp(key: &[u8], left: &[u8], right: &[u8]) -> Ordering {
    let total = left.len() + 1 + right.len();
    let common = key.len().min(total);
    let mut i = 0usize;
    while i < common {
        let expected = if i < left.len() {
            left[i]
        } else if i == left.len() {
            0
        } else {
            right[i - left.len() - 1]
        };
        if key[i] != expected {
            return key[i].cmp(&expected);
        }
        i += 1;
    }
    key.len().cmp(&total)
}

impl MergeTable {
    fn rank(&self, left: &str, right: &str) -> Option<u32> {
        let lb = left.as_bytes();
        let rb = right.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.entries.len();
        let mut found = None;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let e = self.entries[mid];
            let start = e.offset as usize;
            let key = &self.data[start..start + e.len as usize];
            match merge_key_cmp(key, lb, rb) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    found = Some(mid);
                    break;
                }
            }
        }
        let mid = found?;
        // Duplicate merge keys keep the highest rank (last insert wins, as
        // with the previous BTreeMap-based loader).
        let mut best = self.entries[mid].rank;
        let mut i = mid + 1;
        while i < self.entries.len() {
            let e = self.entries[i];
            let start = e.offset as usize;
            if merge_key_cmp(&self.data[start..start + e.len as usize], lb, rb) != Ordering::Equal {
                break;
            }
            if e.rank > best {
                best = e.rank;
            }
            i += 1;
        }
        let mut i = mid;
        while i > 0 {
            let e = self.entries[i - 1];
            let start = e.offset as usize;
            if merge_key_cmp(&self.data[start..start + e.len as usize], lb, rb) != Ordering::Equal {
                break;
            }
            if e.rank > best {
                best = e.rank;
            }
            i -= 1;
        }
        Some(best)
    }
}

fn lookup_token_in(tokens: &[String], rank: &[u32], text: &str) -> Option<u32> {
    let mut lo = 0usize;
    let mut hi = rank.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let id = rank[mid];
        match tokens[id as usize].as_str().cmp(text) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => {
                // Duplicate token strings keep the last (highest) id.
                let mut best = id;
                let mut i = mid + 1;
                while i < rank.len() && tokens[rank[i] as usize].as_str() == text {
                    best = rank[i];
                    i += 1;
                }
                let mut i = mid;
                while i > 0 && tokens[rank[i - 1] as usize].as_str() == text {
                    i -= 1;
                    if rank[i] > best {
                        best = rank[i];
                    }
                }
                return Some(best);
            }
        }
    }
    None
}

#[derive(Debug)]
pub struct Tokenizer {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    pub add_bos: bool,
    tokens: Vec<String>,
    /// Token ids sorted by token text, for allocation-free token lookups.
    token_rank: Vec<u32>,
    scores: Vec<f32>,
    kinds: Vec<TokenKind>,
    specials: Vec<u32>,
    byte_tokens: [Option<u32>; 256],
    add_space_prefix: bool,
    model: ModelKind,
    pre: PreType,
    merges: MergeTable,
    /// GPT-2 byte-to-unicode map (`unicode_byte_to_utf8_map` in llama.cpp).
    byte_to_unicode: [char; 256],
    unicode_to_byte: BTreeMap<char, u8>,
    /// Longest vocabulary token in bytes; bounds bytes consumed per token.
    max_token_len: usize,
}

const ESCAPED_SPACE: &str = "\u{2581}"; // ▁

fn build_byte_unicode() -> ([char; 256], BTreeMap<char, u8>) {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for (b, slot) in map.iter_mut().enumerate() {
        let cp = if (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b)
        {
            b as u32
        } else {
            let cp = 256 + extra;
            extra += 1;
            cp
        };
        *slot = char::from_u32(cp).expect("valid GPT-2 byte codepoint");
    }
    let mut rev = BTreeMap::new();
    for (b, &c) in map.iter().enumerate() {
        rev.insert(c, b as u8);
    }
    (map, rev)
}

/// Splits `text` with llama.cpp's Qwen3.5 pre-tokenizer:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
/// The pieces are borrowed slices of `text` in order and cover all of it.
///
/// Allocation failure is reported as `None` by this infallible wrapper; use
/// [`try_split_qwen35`] when a typed error is required.
pub fn split_qwen35(text: &str) -> Vec<&str> {
    try_split_qwen35(text).unwrap_or_default()
}

/// Fallible version of [`split_qwen35`]: every input-proportional allocation
/// uses `try_reserve` and fails with `TooManyTokens` instead of aborting.
pub fn try_split_qwen35(text: &str) -> Result<Vec<&str>, TokenizerError> {
    let char_count = text.chars().count();
    let mut chars: Vec<char> = Vec::new();
    chars
        .try_reserve_exact(char_count)
        .map_err(|_| TokenizerError::TooManyTokens)?;
    chars.extend(text.chars());
    let offset_cap = char_count
        .checked_add(1)
        .ok_or(TokenizerError::TooManyTokens)?;
    let mut byte_offsets: Vec<usize> = Vec::new();
    byte_offsets
        .try_reserve_exact(offset_cap)
        .map_err(|_| TokenizerError::TooManyTokens)?;
    byte_offsets.extend(text.char_indices().map(|(i, _)| i));
    byte_offsets.push(text.len());
    let mut pieces: Vec<&str> = Vec::new();
    split_chars_each(&chars, QWEN35_RULES, &mut |start, end| {
        pieces
            .try_reserve(1)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        pieces.push(&text[byte_offsets[start]..byte_offsets[end]]);
        Ok(())
    })?;
    Ok(pieces)
}

/// What differs between the two families of GPT-4 style word splitters.
#[derive(Clone, Copy, Debug)]
struct SplitRules {
    /// Classes that continue a word.
    word: u8,
    /// Longest run of number characters in one piece.
    digits: usize,
}

/// `[\p{L}\p{M}]+` and `\p{N}`.
const QWEN35_RULES: SplitRules = SplitRules {
    word: unicode_tables::LETTER | unicode_tables::MARK,
    digits: 1,
};

/// `\p{L}+` and `\p{N}{1,3}` (Llama 3, also LFM2 and LFM3).
const LLAMA3_RULES: SplitRules = SplitRules {
    word: unicode_tables::LETTER,
    digits: 3,
};

/// Character-index splitter matching llama.cpp's
/// `unicode_regex_split_custom_qwen35` and `_llama3` branch order and greedy
/// semantics. Emits each non-empty piece range `(start, end)` without
/// allocating.
fn split_chars_each(
    chars: &[char],
    rules: SplitRules,
    emit: &mut dyn FnMut(usize, usize) -> Result<(), TokenizerError>,
) -> Result<(), TokenizerError> {
    use unicode_tables::{NUMBER, WHITESPACE};
    let word = rules.word;
    let not_symbol = word | NUMBER | WHITESPACE;
    let n = chars.len();
    if n == 0 {
        return Ok(());
    }
    let flags_at = |pos: usize| -> u8 {
        if pos < n {
            unicode_tables::flags(chars[pos])
        } else {
            0
        }
    };
    let mut pos = 0usize;
    let mut prev_end = 0usize;
    let emit_piece = |prev_end: &mut usize,
                      end: usize,
                      emit: &mut dyn FnMut(usize, usize) -> Result<(), TokenizerError>|
     -> Result<(), TokenizerError> {
        if end > *prev_end {
            emit(*prev_end, end)?;
        }
        *prev_end = end;
        Ok(())
    };
    while pos < n {
        let cpt = chars[pos];
        let flags = flags_at(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' && pos + 1 < n {
            let next1 = chars[pos + 1].to_ascii_lowercase();
            if matches!(next1, 's' | 't' | 'm' | 'd') {
                pos += 2;
                emit_piece(&mut prev_end, pos, emit)?;
                continue;
            }
            if pos + 2 < n {
                let next2 = chars[pos + 2].to_ascii_lowercase();
                if matches!((next1, next2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pos += 3;
                    emit_piece(&mut prev_end, pos, emit)?;
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' || cpt == '\n' || flags & NUMBER != 0) {
            let next_flags = flags_at(pos + 1);
            if (flags | next_flags) & word != 0 {
                pos += 1;
                while flags_at(pos) & word != 0 {
                    pos += 1;
                }
                emit_piece(&mut prev_end, pos, emit)?;
                continue;
            }
        }

        // \p{N}{1,digits}
        if flags & NUMBER != 0 {
            let first = pos;
            while pos - first < rules.digits && flags_at(pos) & NUMBER != 0 {
                pos += 1;
            }
            emit_piece(&mut prev_end, pos, emit)?;
            continue;
        }

        // ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        let flags2 = if cpt == ' ' { flags_at(pos + 1) } else { flags };
        if flags2 & not_symbol == 0 {
            if cpt == ' ' {
                pos += 1;
            }
            while pos < n && flags_at(pos) & not_symbol == 0 {
                pos += 1;
            }
            while pos < n && (chars[pos] == '\r' || chars[pos] == '\n') {
                pos += 1;
            }
            emit_piece(&mut prev_end, pos, emit)?;
            continue;
        }

        let mut num_whitespaces = 0usize;
        let mut last_end_r_or_n = 0usize;
        while flags_at(pos + num_whitespaces) & WHITESPACE != 0 {
            let ch = chars[pos + num_whitespaces];
            if ch == '\r' || ch == '\n' {
                last_end_r_or_n = pos + num_whitespaces + 1;
            }
            num_whitespaces += 1;
        }

        // \s*[\r\n]+
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            emit_piece(&mut prev_end, pos, emit)?;
            continue;
        }

        // \s+(?!\S)
        if num_whitespaces > 1 && pos + num_whitespaces < n {
            pos += num_whitespaces - 1;
            emit_piece(&mut prev_end, pos, emit)?;
            continue;
        }

        // \s+
        if num_whitespaces > 0 {
            pos += num_whitespaces;
            emit_piece(&mut prev_end, pos, emit)?;
            continue;
        }

        // no matches
        pos += 1;
        emit_piece(&mut prev_end, pos, emit)?;
    }
    Ok(())
}

/// Conservative NFC quick check for Qwen3.5's `tokenizer.ggml.normalizer.nfc`.
///
/// Returns `false` when `text` may need NFC composition: currently whenever a
/// Unicode mark (General_Category M) follows a non-mark character, e.g.
/// `"cafe\u{301}"`. Returns `true` for ASCII and for already-composed input
/// such as `"café"`. It never panics and never rewrites the input.
///
/// Full NFC composition is intentionally not applied by [`Tokenizer::encode`]
/// (pinned llama.cpp's BPE path does not normalize either, so applying it would
/// break token parity); callers that require canonical equivalence should
/// normalize before encoding.
pub fn is_nfc_quick_check(text: &str) -> bool {
    let mut prev_non_mark = false;
    for c in text.chars() {
        if unicode_tables::flags(c) & unicode_tables::MARK != 0 {
            if prev_non_mark {
                return false;
            }
        } else {
            prev_non_mark = true;
        }
    }
    true
}

/// Fallibly pushes one element on input-proportional work buffers.
fn try_push<T>(v: &mut Vec<T>, x: T) -> Result<(), TokenizerError> {
    v.try_reserve(1)
        .map_err(|_| TokenizerError::TooManyTokens)?;
    v.push(x);
    Ok(())
}

/// Fallibly appends one token id, enforcing the local token limit.
fn push_token(out: &mut Vec<u32>, id: u32, limit: usize) -> Result<(), TokenizerError> {
    if out.len() >= limit {
        return Err(TokenizerError::TooManyTokens);
    }
    try_push(out, id)
}

enum Frag<'a> {
    Text(&'a str),
    Token(u32),
}

#[derive(Clone, Copy)]
struct BpeSym {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
}

#[derive(Clone, Copy)]
struct BpeBigram {
    left: i32,
    right: i32,
    rank: u32,
    size: usize,
}

impl PartialEq for BpeBigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for BpeBigram {}
impl PartialOrd for BpeBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BpeBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the greatest: reverse rank and left so the lowest
        // merge rank / leftmost bigram wins (llama.cpp comparator).
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| other.size.cmp(&self.size))
    }
}

fn bpe_try_add(
    left: i32,
    right: i32,
    symbols: &[BpeSym],
    word: &str,
    merges: &MergeTable,
    heap: &mut alloc::collections::BinaryHeap<BpeBigram>,
) -> Result<(), TokenizerError> {
    if left < 0 || right < 0 {
        return Ok(());
    }
    let l = symbols[left as usize];
    let r = symbols[right as usize];
    if l.len == 0 || r.len == 0 {
        return Ok(());
    }
    let (Some(ltext), Some(rtext)) = (
        word.get(l.start..l.start + l.len),
        word.get(r.start..r.start + r.len),
    ) else {
        return Ok(());
    };
    if let Some(rank) = merges.rank(ltext, rtext) {
        heap.try_reserve(1)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        heap.push(BpeBigram {
            left,
            right,
            rank,
            size: l.len + r.len,
        });
    }
    Ok(())
}

fn is_punct_or_symbol(c: char) -> bool {
    if c.is_ascii_punctuation() {
        return true;
    }
    matches!(
        c as u32,
        0x00A1..=0x00BF
            | 0x00D7
            | 0x00F7
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x2190..=0x2BFF
            | 0x2E00..=0x2E7F
            | 0x3001..=0x303F
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF65
    )
}

/// The special-token id under `key`, or `None` when the file has none. An id
/// outside a vocabulary of `vocab` tokens is refused.
fn meta_id(g: &Gguf<'_>, key: &'static str, vocab: usize) -> Result<Option<u32>, TokenizerError> {
    let id: i128 = match g.get(key) {
        None => return Ok(None),
        Some(MetaValue::U8(v)) => v.into(),
        Some(MetaValue::U16(v)) => v.into(),
        Some(MetaValue::U32(v)) => v.into(),
        Some(MetaValue::U64(v)) => v.into(),
        Some(MetaValue::I8(v)) => v.into(),
        Some(MetaValue::I16(v)) => v.into(),
        Some(MetaValue::I32(v)) => v.into(),
        Some(MetaValue::I64(v)) => v.into(),
        Some(_) => return Err(TokenizerError::BadVocab),
    };
    match u32::try_from(id) {
        Ok(v) if (v as usize) < vocab => Ok(Some(v)),
        _ => Err(TokenizerError::BadTokenId { key, id, vocab }),
    }
}

fn kind_from_gguf(v: i64) -> TokenKind {
    match v {
        2 => TokenKind::Unknown,
        3 => TokenKind::Control,
        4 => TokenKind::UserDefined,
        5 => TokenKind::Unused,
        6 => TokenKind::Byte,
        _ => TokenKind::Normal,
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, TokenizerError> {
        let model = match g.get("tokenizer.ggml.model") {
            Some(MetaValue::Str("llama")) => ModelKind::Spm,
            Some(MetaValue::Str("gpt2")) => ModelKind::Gpt2,
            Some(MetaValue::Str(_)) | None => return Err(TokenizerError::UnsupportedModel),
            Some(_) => return Err(TokenizerError::BadVocab),
        };

        let Some(MetaValue::Array(tokens_arr)) = g.get("tokenizer.ggml.tokens") else {
            return Err(TokenizerError::MissingVocab);
        };
        if tokens_arr.elem_type != 8 {
            return Err(TokenizerError::MissingVocab);
        }
        let n = tokens_arr.len;
        if n > u32::MAX as usize {
            return Err(TokenizerError::TooManyTokens);
        }
        let Some(iter) = tokens_arr.strings() else {
            return Err(TokenizerError::MissingVocab);
        };
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(n)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        for s in iter {
            let s = s.map_err(|_| TokenizerError::BadVocab)?;
            let mut tok = String::new();
            tok.try_reserve_exact(s.len())
                .map_err(|_| TokenizerError::TooManyTokens)?;
            tok.push_str(s);
            tokens.push(tok);
        }
        if tokens.len() != n {
            return Err(TokenizerError::BadVocab);
        }

        let mut scores = vec_f32_zero(n)?;
        if let Some(v) = g.get("tokenizer.ggml.scores") {
            let MetaValue::Array(arr) = v else {
                return Err(TokenizerError::BadVocab);
            };
            if arr.len < n {
                return Err(TokenizerError::BadVocab);
            }
            match arr.elem_type {
                6 => {
                    for (i, slot) in scores.iter_mut().enumerate() {
                        *slot = arr.f32_at(i).ok_or(TokenizerError::BadVocab)?;
                    }
                }
                0..=5 | 10 | 11 => {
                    for (i, slot) in scores.iter_mut().enumerate() {
                        *slot = arr.int_at(i).ok_or(TokenizerError::BadVocab)? as f32;
                    }
                }
                _ => return Err(TokenizerError::BadVocab),
            }
        }

        let mut kinds = Vec::new();
        kinds
            .try_reserve_exact(n)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        if let Some(v) = g.get("tokenizer.ggml.token_type") {
            let MetaValue::Array(arr) = v else {
                return Err(TokenizerError::BadVocab);
            };
            if arr.len < n {
                return Err(TokenizerError::BadVocab);
            }
            for i in 0..n {
                let t = arr.int_at(i).ok_or(TokenizerError::BadVocab)?;
                kinds.push(kind_from_gguf(t));
            }
        } else {
            kinds.resize(n, TokenKind::Normal);
        }

        let mut token_rank = Vec::new();
        token_rank
            .try_reserve_exact(n)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        for i in 0..n {
            token_rank.push(i as u32);
        }
        token_rank.sort_unstable_by(|&a, &b| {
            tokens[a as usize]
                .cmp(&tokens[b as usize])
                .then_with(|| a.cmp(&b))
        });

        let mut byte_tokens = [None; 256];
        for (b, slot) in byte_tokens.iter_mut().enumerate() {
            let mut hex = String::from("<0x");
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let b = b as u8;
            hex.push(HEX[(b >> 4) as usize] as char);
            hex.push(HEX[(b & 15) as usize] as char);
            hex.push('>');
            if let Some(id) = lookup_token_in(&tokens, &token_rank, &hex) {
                *slot = Some(id);
            } else if b < 0x80 {
                let s = String::from_utf8(alloc::vec![b]).ok();
                if let Some(s) = s {
                    *slot = lookup_token_in(&tokens, &token_rank, &s);
                }
            }
        }

        let (bos_default, eos_default, unk_default) = match model {
            ModelKind::Spm => (
                if 1 < n { Some(1) } else { None },
                if 2 < n { Some(2) } else { None },
                if n > 0 { Some(0) } else { None },
            ),
            ModelKind::Gpt2 => (None, None, None),
        };
        let bos = meta_id(g, "tokenizer.ggml.bos_token_id", n)?.or(bos_default);
        let eos = meta_id(g, "tokenizer.ggml.eos_token_id", n)?.or(eos_default);
        let unk = meta_id(g, "tokenizer.ggml.unknown_token_id", n)?.or(unk_default);
        let add_bos = match g.get("tokenizer.ggml.add_bos_token") {
            Some(MetaValue::Bool(b)) => b,
            Some(_) => return Err(TokenizerError::BadVocab),
            None => model == ModelKind::Spm,
        };
        let add_space_prefix = match g.get("tokenizer.ggml.add_space_prefix") {
            Some(MetaValue::Bool(b)) => b,
            Some(_) => return Err(TokenizerError::BadVocab),
            None => model == ModelKind::Spm,
        };

        let mut merges = MergeTable::default();
        let mut pre = PreType::Gpt2Default;
        if model == ModelKind::Gpt2 {
            pre = match g.get("tokenizer.ggml.pre") {
                // Pinned llama.cpp (5f5aa6d, src/llama-vocab.cpp:375-385)
                // gives REFACT and SMOLLM the same two pre-tokenizer
                // regexes; Granite GGUFs declare "refact".
                Some(MetaValue::Str("smollm" | "refact")) => PreType::SmolLm,
                Some(MetaValue::Str("qwen35")) => PreType::Qwen35,
                Some(MetaValue::Str("lfm2")) => PreType::Llama3,
                Some(MetaValue::Str("default")) | None => PreType::Gpt2Default,
                Some(MetaValue::Str(_)) => return Err(TokenizerError::UnsupportedModel),
                Some(_) => return Err(TokenizerError::BadVocab),
            };
            let Some(MetaValue::Array(arr)) = g.get("tokenizer.ggml.merges") else {
                return Err(TokenizerError::BadVocab);
            };
            if arr.elem_type != 8 {
                return Err(TokenizerError::BadVocab);
            }
            if arr.strings().is_none() {
                return Err(TokenizerError::BadVocab);
            }
            // First pass: exact key arena size and entry count, so the table
            // can be allocated fallibly once.
            let mut key_bytes = 0usize;
            let mut merge_count = 0usize;
            for s in arr.strings().expect("checked string array") {
                let s = s.map_err(|_| TokenizerError::BadVocab)?;
                let sep = s
                    .char_indices()
                    .skip(1)
                    .find(|&(_, c)| c == ' ')
                    .map(|(i, _)| i);
                let key_len = match sep {
                    Some(_) => s.len(),
                    None => s
                        .len()
                        .checked_add(1)
                        .ok_or(TokenizerError::TooManyTokens)?,
                };
                key_bytes = key_bytes
                    .checked_add(key_len)
                    .ok_or(TokenizerError::TooManyTokens)?;
                merge_count += 1;
            }
            let mut data = Vec::new();
            data.try_reserve_exact(key_bytes)
                .map_err(|_| TokenizerError::TooManyTokens)?;
            let mut entries = Vec::new();
            entries
                .try_reserve_exact(merge_count)
                .map_err(|_| TokenizerError::TooManyTokens)?;
            for (rank, s) in arr.strings().expect("checked string array").enumerate() {
                let s = s.map_err(|_| TokenizerError::BadVocab)?;
                let sep = s
                    .char_indices()
                    .skip(1)
                    .find(|&(_, c)| c == ' ')
                    .map(|(i, _)| i);
                let (left, right) = match sep {
                    Some(i) => (&s[..i], &s[i + 1..]),
                    None => (s, ""),
                };
                let start = data.len();
                data.extend_from_slice(left.as_bytes());
                data.push(0);
                data.extend_from_slice(right.as_bytes());
                let len = data.len() - start;
                entries.push(MergeEntry {
                    offset: u32::try_from(start).map_err(|_| TokenizerError::TooManyTokens)?,
                    len: u32::try_from(len).map_err(|_| TokenizerError::TooManyTokens)?,
                    rank: u32::try_from(rank).map_err(|_| TokenizerError::TooManyTokens)?,
                });
            }
            entries.sort_unstable_by(|a, b| {
                let ka = &data[a.offset as usize..a.offset as usize + a.len as usize];
                let kb = &data[b.offset as usize..b.offset as usize + b.len as usize];
                ka.cmp(kb).then_with(|| a.rank.cmp(&b.rank))
            });
            merges = MergeTable { data, entries };
        }
        let (byte_to_unicode, unicode_to_byte) = build_byte_unicode();

        let is_special = |id: u32| {
            let k = kinds[id as usize];
            matches!(
                k,
                TokenKind::Control | TokenKind::UserDefined | TokenKind::Unknown
            ) && !tokens[id as usize].is_empty()
        };
        let special_count = (0..n as u32).filter(|&id| is_special(id)).count();
        let mut specials = Vec::new();
        specials
            .try_reserve_exact(special_count)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        for id in 0..n as u32 {
            if is_special(id) {
                specials.push(id);
            }
        }
        let max_token_len = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        specials.sort_unstable_by(|&a, &b| {
            tokens[b as usize]
                .len()
                .cmp(&tokens[a as usize].len())
                .then(a.cmp(&b))
        });

        Ok(Self {
            bos,
            eos,
            unk,
            add_bos,
            tokens,
            token_rank,
            scores,
            kinds,
            specials,
            byte_tokens,
            add_space_prefix,
            model,
            pre,
            merges,
            byte_to_unicode,
            unicode_to_byte,
            max_token_len,
        })
    }

    /// Estimated heap bytes owned by the tokenizer (vocabulary strings,
    /// index/score/kind/special vectors, merge-table arena/entries and the
    /// byte-to-unicode map).
    ///
    /// This is an estimate, not an exact allocator measurement: `Vec` and
    /// `String` capacities are exact, while the `BTreeMap` allocation is
    /// approximated from its length and the node layout. Allocator padding and
    /// the `Tokenizer` struct itself are not included.
    pub fn heap_bytes(&self) -> usize {
        let mut total = self
            .tokens
            .capacity()
            .saturating_mul(core::mem::size_of::<String>());
        for token in &self.tokens {
            total = total.saturating_add(token.capacity());
        }
        total = total.saturating_add(
            self.token_rank
                .capacity()
                .saturating_mul(core::mem::size_of::<u32>()),
        );
        total = total.saturating_add(
            self.scores
                .capacity()
                .saturating_mul(core::mem::size_of::<f32>()),
        );
        total = total.saturating_add(
            self.kinds
                .capacity()
                .saturating_mul(core::mem::size_of::<TokenKind>()),
        );
        total = total.saturating_add(
            self.specials
                .capacity()
                .saturating_mul(core::mem::size_of::<u32>()),
        );
        total = total.saturating_add(self.merges.data.capacity());
        total = total.saturating_add(
            self.merges
                .entries
                .capacity()
                .saturating_mul(core::mem::size_of::<MergeEntry>()),
        );
        let map_entry = core::mem::size_of::<char>()
            .saturating_add(core::mem::size_of::<u8>())
            .saturating_add(3usize.saturating_mul(core::mem::size_of::<usize>()));
        total = total.saturating_add(self.unicode_to_byte.len().saturating_mul(map_entry));
        total
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn kind(&self, id: u32) -> TokenKind {
        self.kinds
            .get(id as usize)
            .copied()
            .unwrap_or(TokenKind::Normal)
    }

    /// Exact token id for a vocabulary entry (special/control tokens
    /// included), or `None` if the string is not a single vocabulary token.
    /// Used to emit special tokens by id instead of tokenizing their text.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        lookup_token_in(&self.tokens, &self.token_rank, text)
    }

    fn partition_specials<'a>(&self, text: &'a str) -> Result<Vec<Frag<'a>>, TokenizerError> {
        let mut frags: Vec<Frag<'a>> = Vec::new();
        try_push(&mut frags, Frag::Text(text))?;
        for &sid in &self.specials {
            let pat = self.tokens[sid as usize].as_str();
            if pat.is_empty() {
                continue;
            }
            let mut next: Vec<Frag<'a>> = Vec::new();
            for frag in frags {
                match frag {
                    Frag::Token(id) => try_push(&mut next, Frag::Token(id))?,
                    Frag::Text(s) => {
                        if s.contains(pat) {
                            let mut rest = s;
                            while let Some(pos) = rest.find(pat) {
                                if pos > 0 {
                                    try_push(&mut next, Frag::Text(&rest[..pos]))?;
                                }
                                try_push(&mut next, Frag::Token(sid))?;
                                rest = &rest[pos + pat.len()..];
                            }
                            if !rest.is_empty() {
                                try_push(&mut next, Frag::Text(rest))?;
                            }
                        } else {
                            try_push(&mut next, Frag::Text(s))?;
                        }
                    }
                }
            }
            frags = next;
        }
        Ok(frags)
    }

    /// Appends token ids for `text` to `out` (BOS first if `add_bos`).
    /// Fails with `TooManyTokens` rather than growing past `max_tokens`, and
    /// stops encoding as soon as that limit would be exceeded.
    pub fn encode(
        &self,
        text: &str,
        add_bos: bool,
        max_tokens: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        if out.len() > max_tokens {
            return Err(TokenizerError::TooManyTokens);
        }
        let limit = max_tokens - out.len();
        let bos_tokens = usize::from(add_bos && self.bos.is_some());
        if bos_tokens > limit {
            return Err(TokenizerError::TooManyTokens);
        }
        if !text.is_empty() && self.max_token_len > 0 {
            let remaining = limit - bos_tokens;
            if let Some(max_bytes) = remaining.checked_mul(self.max_token_len) {
                if text.len() > max_bytes {
                    return Err(TokenizerError::TooManyTokens);
                }
            }
        }
        let mut ids: Vec<u32> = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos {
                push_token(&mut ids, bos, limit)?;
            }
        }
        if !text.is_empty() {
            let frags = self.partition_specials(text)?;
            match self.model {
                ModelKind::Spm => {
                    let mut prepend_space = self.add_space_prefix;
                    for frag in frags {
                        match frag {
                            Frag::Token(id) => {
                                push_token(&mut ids, id, limit)?;
                                prepend_space = self.add_space_prefix;
                            }
                            Frag::Text(raw) => {
                                let mut piece_len = if prepend_space && self.add_space_prefix {
                                    ESCAPED_SPACE.len()
                                } else {
                                    0
                                };
                                for c in raw.chars() {
                                    let add = if c == ' ' {
                                        ESCAPED_SPACE.len()
                                    } else {
                                        c.len_utf8()
                                    };
                                    piece_len = piece_len
                                        .checked_add(add)
                                        .ok_or(TokenizerError::TooManyTokens)?;
                                }
                                let mut piece = String::new();
                                piece
                                    .try_reserve(piece_len)
                                    .map_err(|_| TokenizerError::TooManyTokens)?;
                                if prepend_space && self.add_space_prefix {
                                    piece.push_str(ESCAPED_SPACE);
                                }
                                for c in raw.chars() {
                                    if c == ' ' {
                                        piece.push_str(ESCAPED_SPACE);
                                    } else {
                                        piece.push(c);
                                    }
                                }
                                prepend_space = false;
                                self.tokenize_spm(&piece, &mut ids, limit)?;
                            }
                        }
                    }
                }
                ModelKind::Gpt2 => {
                    for frag in frags {
                        match frag {
                            Frag::Token(id) => push_token(&mut ids, id, limit)?,
                            Frag::Text(raw) => self.tokenize_bpe(raw, &mut ids, limit)?,
                        }
                    }
                }
            }
        }
        if ids.len() > limit {
            return Err(TokenizerError::TooManyTokens);
        }
        out.try_reserve(ids.len())
            .map_err(|_| TokenizerError::TooManyTokens)?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    /// [`Self::encode`] for text that is data: no special token comes of it,
    /// whatever it spells, and no BOS is added.
    pub fn encode_plain(
        &self,
        text: &str,
        max_tokens: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        let limit = max_tokens
            .checked_sub(out.len())
            .ok_or(TokenizerError::TooManyTokens)?;
        if let Some(max_bytes) = limit.checked_mul(self.max_token_len) {
            if self.max_token_len > 0 && text.len() > max_bytes {
                return Err(TokenizerError::TooManyTokens);
            }
        }
        // Cut after the first character of every special token's name, so that
        // no piece holds a whole one. The last piece is on top of the stack.
        let mut pieces: Vec<&str> = Vec::new();
        try_push(&mut pieces, text)?;
        let mut ids: Vec<u32> = Vec::new();
        let mut first = true;
        while let Some(piece) = pieces.pop() {
            if piece.is_empty() {
                continue;
            }
            let mut cut = None;
            for (at, c) in piece.char_indices() {
                let rest = &piece[at..];
                let named = |&id: &u32| {
                    let name = self.tokens[id as usize].as_str();
                    name.len() > c.len_utf8() && rest.starts_with(name)
                };
                if self.specials.iter().any(named) {
                    cut = Some(at + c.len_utf8());
                    break;
                }
            }
            let piece = match cut {
                Some(at) => {
                    let (head, tail) = piece.split_at(at);
                    try_push(&mut pieces, tail)?;
                    head
                }
                None => piece,
            };
            match self.model {
                ModelKind::Spm => {
                    let mut escaped = String::new();
                    let len = piece
                        .len()
                        .checked_mul(ESCAPED_SPACE.len())
                        .and_then(|len| len.checked_add(ESCAPED_SPACE.len()))
                        .ok_or(TokenizerError::TooManyTokens)?;
                    escaped
                        .try_reserve(len)
                        .map_err(|_| TokenizerError::TooManyTokens)?;
                    if first && self.add_space_prefix {
                        escaped.push_str(ESCAPED_SPACE);
                    }
                    for c in piece.chars() {
                        if c == ' ' {
                            escaped.push_str(ESCAPED_SPACE);
                        } else {
                            escaped.push(c);
                        }
                    }
                    self.tokenize_spm(&escaped, &mut ids, limit)?;
                }
                ModelKind::Gpt2 => self.tokenize_bpe(piece, &mut ids, limit)?,
            }
            first = false;
        }
        // A name of one character, or one spelled by the byte mapping.
        ids.retain(|&id| {
            !matches!(
                self.kind(id),
                TokenKind::Control | TokenKind::UserDefined | TokenKind::Unknown
            )
        });
        out.try_reserve(ids.len())
            .map_err(|_| TokenizerError::TooManyTokens)?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    /// Decodes `ids` to raw bytes by appending each token's [`piece_bytes`]
    /// output to `out` (control/unknown tokens contribute nothing, matching
    /// llama.cpp `token_to_piece(..., special=false)`).
    pub fn decode(&self, ids: &[u32], out: &mut Vec<u8>) {
        for &id in ids {
            self.piece_bytes(id, out);
        }
    }

    /// Raw bytes of a token piece (`▁` → space, `<0xNN>` → byte, control → empty).
    /// The bytes are appended to `out`.
    pub fn piece_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(text) = self.tokens.get(id as usize) else {
            return;
        };
        match self.kind(id) {
            TokenKind::Control | TokenKind::Unknown | TokenKind::Unused => {}
            TokenKind::UserDefined => out.extend_from_slice(text.as_bytes()),
            TokenKind::Byte => {
                let b = text.as_bytes();
                if b.len() >= 6 && b.starts_with(b"<0x") && b[b.len() - 1] == b'>' {
                    if let Some(v) = parse_hex2(b[3], b[4]) {
                        out.push(v);
                    }
                }
            }
            TokenKind::Normal => match self.model {
                ModelKind::Spm => {
                    let b = text.as_bytes();
                    let mut i = 0;
                    while i < b.len() {
                        if i + 3 <= b.len() && &b[i..i + 3] == ESCAPED_SPACE.as_bytes() {
                            out.push(b' ');
                            i += 3;
                        } else {
                            out.push(b[i]);
                            i += 1;
                        }
                    }
                }
                ModelKind::Gpt2 => {
                    for c in text.chars() {
                        if let Some(&b) = self.unicode_to_byte.get(&c) {
                            out.push(b);
                        } else {
                            out.extend_from_slice(c.to_string().as_bytes());
                        }
                    }
                }
            },
        }
    }

    fn tokenize_bpe(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<(), TokenizerError> {
        let char_count = text.chars().count();
        let mut chars: Vec<char> = Vec::new();
        chars
            .try_reserve_exact(char_count)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        chars.extend(text.chars());
        self.pretokenize_each(&chars, &mut |start, end| {
            let piece = &chars[start..end];
            let mut encoded_len = 0usize;
            let mut buf = [0u8; 4];
            for &c in piece {
                let s = c.encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    encoded_len = encoded_len
                        .checked_add(self.byte_to_unicode[b as usize].len_utf8())
                        .ok_or(TokenizerError::TooManyTokens)?;
                }
            }
            let mut encoded = String::new();
            encoded
                .try_reserve_exact(encoded_len)
                .map_err(|_| TokenizerError::TooManyTokens)?;
            for &c in piece {
                let s = c.encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    encoded.push(self.byte_to_unicode[b as usize]);
                }
            }
            self.bpe_merge_word(&encoded, out, limit)
        })
    }

    fn bpe_merge_word(
        &self,
        word: &str,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<(), TokenizerError> {
        // llama.cpp `ignore_merges`.
        if self.pre == PreType::Llama3 {
            if let Some(id) = self.token_id(word) {
                return push_token(out, id, limit);
            }
        }
        let mut symbols: Vec<BpeSym> = Vec::new();
        let char_count = word.chars().count();
        symbols
            .try_reserve_exact(char_count)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        for (i, ch) in word.char_indices() {
            let idx = symbols.len() as i32;
            symbols.push(BpeSym {
                start: i,
                len: ch.len_utf8(),
                prev: idx - 1,
                next: -1,
            });
        }
        if symbols.is_empty() {
            return Ok(());
        }
        for i in 1..symbols.len() {
            symbols[i - 1].next = i as i32;
            symbols[i].prev = i as i32 - 1;
        }
        let mut heap: alloc::collections::BinaryHeap<BpeBigram> =
            alloc::collections::BinaryHeap::new();
        for i in 1..symbols.len() {
            bpe_try_add(
                i as i32 - 1,
                i as i32,
                &symbols,
                word,
                &self.merges,
                &mut heap,
            )?;
        }
        while let Some(bigram) = heap.pop() {
            let li = bigram.left as usize;
            let ri = bigram.right as usize;
            if symbols[li].len == 0
                || symbols[ri].len == 0
                || symbols[li].len + symbols[ri].len != bigram.size
            {
                continue;
            }
            symbols[li].len += symbols[ri].len;
            symbols[ri].len = 0;
            let next = symbols[ri].next;
            symbols[li].next = next;
            if next >= 0 {
                symbols[next as usize].prev = bigram.left;
            }
            bpe_try_add(
                symbols[li].prev,
                bigram.left,
                &symbols,
                word,
                &self.merges,
                &mut heap,
            )?;
            bpe_try_add(bigram.left, next, &symbols, word, &self.merges, &mut heap)?;
        }

        let mut i = 0i32;
        while i >= 0 {
            let sym = symbols[i as usize];
            i = sym.next;
            if sym.len == 0 {
                continue;
            }
            let slice = &word[sym.start..sym.start + sym.len];
            if let Some(id) = self.token_id(slice) {
                push_token(out, id, limit)?;
                continue;
            }
            // Byte fallback (GPT-2 vocab always contains the single-byte
            // tokens, but keep the same defensive behaviour as llama.cpp).
            for c in slice.chars() {
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                let id = self.token_id(s).ok_or(TokenizerError::BadVocab)?;
                push_token(out, id, limit)?;
            }
        }
        Ok(())
    }

    fn tokenize_spm(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        limit: usize,
    ) -> Result<(), TokenizerError> {
        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            len: usize,
            prev: i32,
            next: i32,
        }
        let mut symbols: Vec<Sym> = Vec::new();
        let char_count = text.chars().count();
        symbols
            .try_reserve_exact(char_count)
            .map_err(|_| TokenizerError::TooManyTokens)?;
        for (i, ch) in text.char_indices() {
            let idx = symbols.len() as i32;
            symbols.push(Sym {
                start: i,
                len: ch.len_utf8(),
                prev: idx - 1,
                next: -1,
            });
        }
        if symbols.is_empty() {
            return Ok(());
        }
        for i in 1..symbols.len() {
            symbols[i - 1].next = i as i32;
            symbols[i].prev = i as i32 - 1;
        }

        #[derive(Clone, Copy)]
        struct Bigram {
            left: i32,
            right: i32,
            score: f32,
            size: usize,
        }
        impl PartialEq for Bigram {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other) == Ordering::Equal
            }
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left.cmp(&self.left))
                    .then_with(|| other.right.cmp(&self.right))
                    .then_with(|| other.size.cmp(&self.size))
            }
        }

        let mut heap: alloc::collections::BinaryHeap<Bigram> =
            alloc::collections::BinaryHeap::new();
        // Sorted by token id; fallible keyed map for merged pairs.
        let mut rev_merge: Vec<(u32, (usize, usize))> = Vec::new();

        fn rev_merge_set(
            rev_merge: &mut Vec<(u32, (usize, usize))>,
            key: u32,
            value: (usize, usize),
        ) -> Result<(), TokenizerError> {
            match rev_merge.binary_search_by_key(&key, |&(k, _)| k) {
                Ok(i) => rev_merge[i].1 = value,
                Err(i) => {
                    rev_merge
                        .try_reserve(1)
                        .map_err(|_| TokenizerError::TooManyTokens)?;
                    rev_merge.insert(i, (key, value));
                }
            }
            Ok(())
        }

        fn rev_merge_get(rev_merge: &[(u32, (usize, usize))], key: u32) -> Option<(usize, usize)> {
            rev_merge
                .binary_search_by_key(&key, |&(k, _)| k)
                .ok()
                .map(|i| rev_merge[i].1)
        }

        #[allow(clippy::too_many_arguments)]
        fn try_add(
            left: i32,
            right: i32,
            symbols: &[Sym],
            escaped: &str,
            tok: &Tokenizer,
            heap: &mut alloc::collections::BinaryHeap<Bigram>,
            rev_merge: &mut Vec<(u32, (usize, usize))>,
        ) -> Result<(), TokenizerError> {
            if left < 0 || right < 0 {
                return Ok(());
            }
            let l = &symbols[left as usize];
            let r = &symbols[right as usize];
            if l.len == 0 || r.len == 0 {
                return Ok(());
            }
            let start = l.start;
            let end = start + l.len + r.len;
            let Some(text) = escaped.get(start..end) else {
                return Ok(());
            };
            if let Some(token) = tok.token_id(text) {
                if token as usize >= tok.tokens.len() {
                    return Ok(());
                }
                let bigram = Bigram {
                    left,
                    right,
                    score: tok.scores[token as usize],
                    size: text.len(),
                };
                heap.try_reserve(1)
                    .map_err(|_| TokenizerError::TooManyTokens)?;
                heap.push(bigram);
                rev_merge_set(rev_merge, token, (left as usize, right as usize))?;
            }
            Ok(())
        }

        for i in 1..symbols.len() {
            try_add(
                i as i32 - 1,
                i as i32,
                &symbols,
                text,
                self,
                &mut heap,
                &mut rev_merge,
            )?;
        }

        while let Some(bigram) = heap.pop() {
            let li = bigram.left as usize;
            let ri = bigram.right as usize;
            if symbols[li].len == 0
                || symbols[ri].len == 0
                || symbols[li].len + symbols[ri].len != bigram.size
            {
                continue;
            }
            symbols[li].len += symbols[ri].len;
            symbols[ri].len = 0;
            let next = symbols[ri].next;
            symbols[li].next = next;
            if next >= 0 {
                symbols[next as usize].prev = bigram.left;
            }
            try_add(
                symbols[li].prev,
                bigram.left,
                &symbols,
                text,
                self,
                &mut heap,
                &mut rev_merge,
            )?;
            try_add(
                bigram.left,
                next,
                &symbols,
                text,
                self,
                &mut heap,
                &mut rev_merge,
            )?;
        }

        let mut chain: Vec<usize> = Vec::new();
        chain
            .try_reserve_exact(symbols.len())
            .map_err(|_| TokenizerError::TooManyTokens)?;
        let mut i = 0i32;
        while i >= 0 {
            chain.push(i as usize);
            i = symbols[i as usize].next;
        }
        for &idx in &chain {
            // Iterative febvre-free resegment (mirrors llama.cpp's stack).
            let mut todo: Vec<usize> = Vec::new();
            try_push(&mut todo, idx)?;
            while let Some(cur) = todo.pop() {
                let sym = symbols[cur];
                let slice = &text[sym.start..sym.start + sym.len];
                if let Some(token) = self.token_id(slice) {
                    push_token(out, token, limit)?;
                    continue;
                }
                if let Some((l, r)) = self
                    .token_id(slice)
                    .and_then(|token| rev_merge_get(&rev_merge, token))
                {
                    try_push(&mut todo, r)?;
                    try_push(&mut todo, l)?;
                    continue;
                }
                for &b in slice.as_bytes() {
                    let id = self.byte_tokens[b as usize].ok_or(TokenizerError::BadVocab)?;
                    push_token(out, id, limit)?;
                }
            }
        }
        Ok(())
    }

    fn pretokenize_each(
        &self,
        chars: &[char],
        emit: &mut dyn FnMut(usize, usize) -> Result<(), TokenizerError>,
    ) -> Result<(), TokenizerError> {
        let n = chars.len();
        match self.pre {
            PreType::SmolLm => {
                let mut start = 0usize;
                let mut i = 0usize;
                while i < n {
                    if chars[i].is_numeric() {
                        if start < i {
                            emit_gpt2_word(chars, start, i, false, emit)?;
                        }
                        emit_gpt2_word(chars, i, i + 1, false, emit)?;
                        i += 1;
                        start = i;
                    } else {
                        i += 1;
                    }
                }
                if start < n {
                    emit_gpt2_word(chars, start, n, false, emit)?;
                }
                Ok(())
            }
            PreType::Gpt2Default => {
                let mut start = 0usize;
                let mut i = 0usize;
                while i < n {
                    if is_punct_or_symbol(chars[i]) {
                        if start < i {
                            emit_gpt2_word(chars, start, i, true, emit)?;
                        }
                        let run = i;
                        while i < n && is_punct_or_symbol(chars[i]) {
                            i += 1;
                        }
                        emit_gpt2_word(chars, run, i, true, emit)?;
                        start = i;
                    } else {
                        i += 1;
                    }
                }
                if start < n {
                    emit_gpt2_word(chars, start, n, true, emit)?;
                }
                Ok(())
            }
            PreType::Qwen35 => split_chars_each(chars, QWEN35_RULES, emit),
            PreType::Llama3 => split_chars_each(chars, LLAMA3_RULES, emit),
        }
    }
}

/// Applies GPT-2's `gpt2_split` to one base word and optionally the digit
/// split, emitting ranges through `emit` without collecting all pieces.
fn emit_gpt2_word(
    chars: &[char],
    start: usize,
    end: usize,
    digit_split: bool,
    emit: &mut dyn FnMut(usize, usize) -> Result<(), TokenizerError>,
) -> Result<(), TokenizerError> {
    let mut pos = start;
    gpt2_split_each(&chars[start..end], &mut |len| {
        if len == 0 {
            return Ok(());
        }
        let word_start = pos;
        let word_end = pos + len;
        pos = word_end;
        if !digit_split {
            return emit(word_start, word_end);
        }
        let mut i = word_start;
        let mut plain = word_start;
        while i < word_end {
            if chars[i].is_ascii_digit() {
                if plain < i {
                    emit(plain, i)?;
                }
                let run = i;
                while i < word_end && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let mut k = run;
                while k < i {
                    let chunk_end = core::cmp::min(k + 3, i);
                    emit(k, chunk_end)?;
                    k = chunk_end;
                }
                plain = i;
            } else {
                i += 1;
            }
        }
        if plain < word_end {
            emit(plain, word_end)?;
        }
        Ok(())
    })
}

fn gpt2_split_each(
    chars: &[char],
    emit: &mut dyn FnMut(usize) -> Result<(), TokenizerError>,
) -> Result<(), TokenizerError> {
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        // 's|'t|'re|'ve|'m|'ll|'d
        if c == '\'' && i + 1 < n {
            let n1 = chars[i + 1];
            if matches!(n1, 's' | 't' | 'm' | 'd') {
                emit(2)?;
                i += 2;
                continue;
            }
            if i + 2 < n && matches!((n1, chars[i + 2]), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                emit(3)?;
                i += 3;
                continue;
            }
        }
        let c2 = if c == ' ' && i + 1 < n {
            chars[i + 1]
        } else {
            c
        };
        if c2.is_alphabetic() {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            emit(i - start)?;
            continue;
        }
        if c2.is_numeric() {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && chars[i].is_numeric() {
                i += 1;
            }
            emit(i - start)?;
            continue;
        }
        if !c2.is_whitespace() && !c2.is_alphabetic() && !c2.is_numeric() {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n
                && !(chars[i].is_whitespace() || chars[i].is_alphabetic() || chars[i].is_numeric())
            {
                i += 1;
            }
            emit(i - start)?;
            continue;
        }
        let mut j = i;
        while j < n && chars[j].is_whitespace() {
            j += 1;
        }
        if j > i {
            let count = j - i;
            if count > 1 && j < n {
                i += count - 1;
                emit(count - 1)?;
            } else {
                i = j;
                emit(count)?;
            }
            continue;
        }
        emit(1)?;
        i += 1;
    }
    Ok(())
}

fn parse_hex2(a: u8, b: u8) -> Option<u8> {
    let hi = match a {
        b'0'..=b'9' => a - b'0',
        b'a'..=b'f' => a - b'a' + 10,
        b'A'..=b'F' => a - b'A' + 10,
        _ => return None,
    };
    let lo = match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => return None,
    };
    Some((hi << 4) | lo)
}

fn vec_f32_zero(n: usize) -> Result<Vec<f32>, TokenizerError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| TokenizerError::TooManyTokens)?;
    v.resize(n, 0.0);
    Ok(v)
}

/// Incremental detokenizer: feeds token bytes and yields only complete UTF-8,
/// buffering partial multi-byte sequences across tokens.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Pushes `bytes`; calls `emit` with the longest valid UTF-8 prefix.
    /// Invalid sequences are replaced by U+FFFD.
    pub fn push(&mut self, bytes: &[u8], emit: &mut dyn FnMut(&str)) {
        self.pending.extend_from_slice(bytes);
        let p = &self.pending;
        let mut i = 0usize;
        while i < p.len() {
            let b = p[i];
            let width = if b < 0x80 {
                1
            } else if (0xC2..=0xDF).contains(&b) {
                2
            } else if (0xE0..=0xEF).contains(&b) {
                3
            } else if (0xF0..=0xF4).contains(&b) {
                4
            } else {
                emit("\u{FFFD}");
                i += 1;
                continue;
            };
            if i + width > p.len() {
                let avail = p.len() - i;
                let cont = |x: u8| (0x80..=0xBF).contains(&x);
                let mut prefix_ok = true;
                if avail >= 2 {
                    let b1 = p[i + 1];
                    prefix_ok = match b {
                        0xE0 => (0xA0..=0xBF).contains(&b1),
                        0xED => (0x80..=0x9F).contains(&b1),
                        0xF0 => (0x90..=0xBF).contains(&b1),
                        0xF4 => (0x80..=0x8F).contains(&b1),
                        _ => cont(b1),
                    };
                }
                if prefix_ok && avail >= 3 && width == 4 {
                    prefix_ok = cont(p[i + 2]);
                }
                if prefix_ok {
                    break;
                }
                emit("\u{FFFD}");
                i += 1;
                continue;
            }
            match core::str::from_utf8(&p[i..i + width]) {
                Ok(s) => {
                    emit(s);
                    i += width;
                }
                Err(_) => {
                    emit("\u{FFFD}");
                    i += 1;
                }
            }
        }
        if i > 0 {
            self.pending.drain(..i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use model_format::{Gguf, Limits};

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, val);
    }
    fn kv_bool(out: &mut Vec<u8>, key: &str, val: bool) {
        push_str(out, key);
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(val as u8);
    }
    fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[&str]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(out, v);
        }
    }
    fn kv_f32_array(out: &mut Vec<u8>, key: &str, vals: &[f32]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn kv_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Small SPM vocab: 0=<unk>,1=<s>,2=</s>,3=▁,4..8=incremental ▁hello,
    /// 9..13=incremental ▁world, plus byte tokens <0x00>..<0xFF> starting at 14.
    fn test_gguf() -> Vec<u8> {
        let mut toks = vec![
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "\u{2581}h",
            "\u{2581}he",
            "\u{2581}hel",
            "\u{2581}hell",
            "\u{2581}hello",
            "\u{2581}w",
            "\u{2581}wo",
            "\u{2581}wor",
            "\u{2581}worl",
            "\u{2581}world",
        ];
        let mut kinds = vec![2i32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        let mut scores = vec![
            0.0f32, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -2.0, -1.5, -2.0, -2.0, -2.0, -2.0, -1.5,
        ];
        let mut byte_strings = Vec::new();
        for b in 0..=255u16 {
            let s = alloc::format!("<0x{:02X}>", b);
            byte_strings.push(s);
        }
        for s in &byte_strings {
            toks.push(s.as_str());
            kinds.push(6);
            scores.push(0.0);
        }
        let mut kv = Vec::new();
        kv_str(&mut kv, "tokenizer.ggml.model", "llama");
        kv_str_array(&mut kv, "tokenizer.ggml.tokens", &toks);
        kv_f32_array(&mut kv, "tokenizer.ggml.scores", &scores);
        kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &kinds);
        kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2);
        kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
        kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", true);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
        out.extend_from_slice(&kv);
        out
    }

    fn test_tok() -> Tokenizer {
        let bytes = test_gguf();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        Tokenizer::from_gguf(&g).unwrap()
    }

    /// Small GPT-2 BPE vocab with the `smollm` pre-tokenizer.
    fn test_gguf_bpe() -> Vec<u8> {
        test_gguf_bpe_with_pre("smollm")
    }

    fn test_gguf_bpe_with_pre(pre: &str) -> Vec<u8> {
        let toks = [
            "<unk>",
            "H",
            "e",
            "l",
            "o",
            "He",
            "Hel",
            "Hell",
            "Hello",
            "!",
            "1",
            "2",
            "3",
            "\u{120}",
            "\u{120}w",
            "\u{120}wo",
            "\u{120}wor",
            "\u{120}worl",
            "\u{120}world",
            "world",
        ];
        let kinds = [
            2i32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let merges = [
            "H e",
            "He l",
            "Hel l",
            "Hell o",
            "\u{120} w",
            "\u{120}w o",
            "\u{120}wo r",
            "\u{120}wor l",
            "\u{120}worl d",
            "w o",
            "wo r",
            "wor l",
            "worl d",
        ];
        let mut kv = Vec::new();
        kv_str(&mut kv, "tokenizer.ggml.model", "gpt2");
        kv_str(&mut kv, "tokenizer.ggml.pre", pre);
        kv_str_array(&mut kv, "tokenizer.ggml.tokens", &toks);
        kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &kinds);
        kv_str_array(&mut kv, "tokenizer.ggml.merges", &merges);
        kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 0);
        kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 0);
        kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
        kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", false);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
        out.extend_from_slice(&kv);
        out
    }

    #[test]
    fn gpt2_bpe_basic_and_byte_decode() {
        let bytes = test_gguf_bpe();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.vocab_size(), 20);
        assert_eq!(t.bos, Some(0));
        assert!(!t.add_bos);
        let mut out = Vec::new();
        t.encode("Hello", false, 64, &mut out).unwrap();
        assert_eq!(out, vec![8]);
        out.clear();
        t.encode("Hello!", false, 64, &mut out).unwrap();
        assert_eq!(out, vec![8, 9]);
        out.clear();
        // smollm pre-tokenizer splits every digit before BPE runs.
        t.encode("Hello123", false, 64, &mut out).unwrap();
        assert_eq!(out, vec![8, 10, 11, 12]);
        out.clear();
        t.encode("Hello world", false, 64, &mut out).unwrap();
        assert_eq!(out, vec![8, 18]);
        let mut b = Vec::new();
        t.piece_bytes(18, &mut b);
        assert_eq!(b, b" world");
        b.clear();
        t.piece_bytes(9, &mut b);
        assert_eq!(b, b"!");
    }

    #[test]
    fn metadata_and_basic_encode() {
        let t = test_tok();
        assert_eq!(t.vocab_size(), 270);
        assert_eq!(t.bos, Some(1));
        assert_eq!(t.eos, Some(2));
        assert_eq!(t.unk, Some(0));
        assert!(t.add_bos);
        assert_eq!(t.kind(1), TokenKind::Control);
        assert_eq!(t.kind(3), TokenKind::Normal);
        assert_eq!(t.kind(14 + 10), TokenKind::Byte);
        let mut out = Vec::new();
        t.encode("hello", true, 16, &mut out).unwrap();
        assert_eq!(out, vec![1, 8]);
        out.clear();
        t.encode("hello", false, 16, &mut out).unwrap();
        assert_eq!(out, vec![8]);
        out.clear();
        t.encode("hello world", true, 16, &mut out).unwrap();
        // ▁hello + ▁world
        assert_eq!(out, vec![1, 8, 13]);
        out.clear();
        t.encode("", true, 16, &mut out).unwrap();
        assert_eq!(out, vec![1]);
        out.clear();
        t.encode("", false, 16, &mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn special_tokens_and_byte_fallback() {
        let t = test_tok();
        let mut out = Vec::new();
        t.encode("hello<s>world", true, 32, &mut out).unwrap();
        assert_eq!(out, vec![1, 8, 1, 13]);
        out.clear();
        // Unknown unicode char falls back to byte tokens for its UTF-8 bytes.
        t.encode("é", false, 16, &mut out).unwrap();
        assert_eq!(out, vec![3, 14 + 0xC3, 14 + 0xA9]);
        out.clear();
        // unicode char not in vocab -> byte fallback
        t.encode("日", false, 16, &mut out).unwrap();
        assert_eq!(out, vec![3, 14 + 0xE6, 14 + 0x97, 14 + 0xA5]);
    }

    #[test]
    fn max_tokens_limit() {
        let t = test_tok();
        let mut out = vec![1];
        assert_eq!(
            t.encode("hello", true, 2, &mut out).unwrap_err(),
            TokenizerError::TooManyTokens
        );
        assert_eq!(out, vec![1]); // unchanged on error
        assert!(t.encode("hello", false, 3, &mut out).is_ok());
    }

    /// Granite GGUFs declare `tokenizer.ggml.pre = "refact"`; the pinned
    /// reference uses the same regexes as `smollm`, so encoding must match
    /// exactly. An unknown pre-tokenizer is still refused.
    #[test]
    fn refact_pre_tokenizes_like_smollm_and_unknown_is_refused() {
        let enc = |pre: &str| {
            let bytes = test_gguf_bpe_with_pre(pre);
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            let t = Tokenizer::from_gguf(&g).unwrap();
            let mut out = Vec::new();
            t.encode("Hello123 world!", false, 64, &mut out).unwrap();
            out
        };
        assert_eq!(enc("refact"), enc("smollm"));
        let bytes = test_gguf_bpe_with_pre("no-such-pre");
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(
            Tokenizer::from_gguf(&g).unwrap_err(),
            TokenizerError::UnsupportedModel
        );
    }

    #[test]
    fn oversized_input_fails_fast_and_incremental_limit() {
        extern crate std;
        use std::time::{Duration, Instant};

        let bytes = test_gguf_bpe_with_pre("qwen35");
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        // 8 MiB input with a 16-token limit is rejected by the byte bound
        // before any per-byte allocation.
        let huge = "a,".repeat(4 * 1024 * 1024);
        let mut out = Vec::new();
        let start = Instant::now();
        assert_eq!(
            t.encode(&huge, false, 16, &mut out).unwrap_err(),
            TokenizerError::TooManyTokens
        );
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(out.is_empty());

        // Short input that passes the byte bound but exceeds the token limit:
        // encoding stops at the limit and leaves `out` unchanged.
        let mut out = vec![0u32];
        let input = "Hello!".repeat(16); // 96 bytes <= max_token_len * 16
        assert!(input.len() <= t.max_token_len * 16);
        assert_eq!(
            t.encode(&input, false, 16, &mut out).unwrap_err(),
            TokenizerError::TooManyTokens
        );
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn piece_bytes_decoding() {
        let t = test_tok();
        let mut b = Vec::new();
        t.piece_bytes(8, &mut b);
        assert_eq!(b, b" hello");
        b.clear();
        t.piece_bytes(1, &mut b);
        assert!(b.is_empty());
        b.clear();
        t.piece_bytes(14 + 0xC3, &mut b);
        assert_eq!(b, vec![0xC3]);
    }

    #[test]
    fn utf8_stream_buffers_partial_and_replaces_invalid() {
        fn push(stream: &mut Utf8Stream, bytes: &[u8]) -> String {
            let mut got = String::new();
            stream.push(bytes, &mut |x| got.push_str(x));
            got
        }
        let mut s = Utf8Stream::default();
        assert_eq!(push(&mut s, &[0xE2]), "");
        assert_eq!(push(&mut s, &[0x96, 0x81]), "▁");
        assert_eq!(push(&mut s, b"ok\xFF!"), "ok\u{FFFD}!");
        assert_eq!(push(&mut s, &[0xF0, 0x9F]), "");
        assert_eq!(push(&mut s, &[0x98, 0x80]), "😀");
        // invalid lead / bad continuation
        assert_eq!(push(&mut s, &[0xC3, b'(']), "\u{FFFD}(");
        assert_eq!(push(&mut s, &[0xE2, 0x28, 0xA1]), "\u{FFFD}(\u{FFFD}");
    }

    #[test]
    fn qwen35_pre_type_is_selected() {
        let bytes = test_gguf_bpe_with_pre("qwen35");
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.pre, PreType::Qwen35);
        let mut out = Vec::new();
        t.encode("Hello", false, 64, &mut out).unwrap();
        assert_eq!(out, vec![8]);
    }

    #[test]
    fn llama3_rules_split_marks_and_long_numbers() {
        let split = |text: &str| {
            let chars: Vec<char> = text.chars().collect();
            let mut out: Vec<String> = Vec::new();
            split_chars_each(&chars, LLAMA3_RULES, &mut |s, e| {
                out.push(chars[s..e].iter().collect());
                Ok(())
            })
            .unwrap();
            out
        };
        assert_eq!(split("in 2026!"), ["in", " ", "202", "6", "!"]);
        assert_eq!(split("1234567"), ["123", "456", "7"]);
        // A combining mark does not continue a word here.
        assert_eq!(split("cafe\u{301} x"), ["cafe", "\u{301}", " x"]);
        assert_eq!(split("I'LL go\n\n ok"), ["I", "'LL", " go", "\n\n", " ok"]);
    }

    #[test]
    fn qwen35_split_contractions() {
        assert_eq!(split_qwen35("it's"), vec!["it", "'s"]);
        assert_eq!(split_qwen35("they'll"), vec!["they", "'ll"]);
        assert_eq!(split_qwen35("you're"), vec!["you", "'re"]);
        assert_eq!(split_qwen35("we've"), vec!["we", "'ve"]);
        assert_eq!(split_qwen35("I'm"), vec!["I", "'m"]);
        assert_eq!(split_qwen35("I'M"), vec!["I", "'M"]);
        assert_eq!(split_qwen35("WE'RE"), vec!["WE", "'RE"]);
        assert_eq!(split_qwen35("THEY'LL"), vec!["THEY", "'LL"]);
    }

    #[test]
    fn qwen35_split_spaces() {
        assert_eq!(split_qwen35("two  spaces"), vec!["two", " ", " spaces"]);
        assert_eq!(
            split_qwen35("three   spaces"),
            vec!["three", "  ", " spaces"]
        );
        assert_eq!(
            split_qwen35("many    spaces     here"),
            vec!["many", "   ", " spaces", "    ", " here"]
        );
        assert_eq!(
            split_qwen35(" leading and trailing "),
            vec![" leading", " and", " trailing", " "]
        );
        assert_eq!(split_qwen35("trailing "), vec!["trailing", " "]);
        assert_eq!(split_qwen35(" leading"), vec![" leading"]);
        assert_eq!(split_qwen35(" "), vec![" "]);
        assert_eq!(split_qwen35("  "), vec!["  "]);
        assert_eq!(split_qwen35("   "), vec!["   "]);
    }

    #[test]
    fn qwen35_split_newlines_and_tabs() {
        assert_eq!(
            split_qwen35("line1\nline2"),
            vec!["line", "1", "\n", "line", "2"]
        );
        assert_eq!(
            split_qwen35("line1\r\nline2"),
            vec!["line", "1", "\r\n", "line", "2"]
        );
        assert_eq!(split_qwen35("a \n b"), vec!["a", " \n", " b"]);
        assert_eq!(split_qwen35("\n\n\n"), vec!["\n\n\n"]);
        assert_eq!(split_qwen35("a\tb"), vec!["a", "\tb"]);
        assert_eq!(split_qwen35("a\t\tb"), vec!["a", "\t", "\tb"]);
    }

    #[test]
    fn qwen35_split_each_number_char() {
        assert_eq!(split_qwen35("0"), vec!["0"]);
        assert_eq!(split_qwen35("123"), vec!["1", "2", "3"]);
        assert_eq!(
            split_qwen35("2024-01-15"),
            vec!["2", "0", "2", "4", "-", "0", "1", "-", "1", "5"]
        );
        assert_eq!(split_qwen35("0xDEADBEEF"), vec!["0", "xDEADBEEF"]);
        assert_eq!(split_qwen35(" 12"), vec![" ", "1", "2"]);
    }

    #[test]
    fn qwen35_split_unicode_letters() {
        assert_eq!(split_qwen35("café"), vec!["café"]);
        assert_eq!(split_qwen35("日本語のテスト"), vec!["日本語のテスト"]);
        assert_eq!(
            split_qwen35("混合Englishと日本語のテキスト"),
            vec!["混合Englishと日本語のテキスト"]
        );
        assert_eq!(split_qwen35("한국어 테스트"), vec!["한국어", " 테스트"]);
        assert_eq!(split_qwen35("Ελληνικά"), vec!["Ελληνικά"]);
    }

    #[test]
    fn qwen35_split_cjk_punctuation_attaches_to_following_letters() {
        assert_eq!(split_qwen35("你好，世界！"), vec!["你好", "，世界", "！"]);
        assert_eq!(
            split_qwen35("日本語、中文、한국어"),
            vec!["日本語", "、中文", "、한국어"]
        );
        assert_eq!(split_qwen35("子曰：学而时习之，不亦说乎？").len(), 4);
    }

    #[test]
    fn qwen35_split_emoji_and_symbols() {
        assert_eq!(split_qwen35("🌏 アジア"), vec!["🌏", " アジア"]);
        assert_eq!(
            split_qwen35("Hello 👋 world 🌍"),
            vec!["Hello", " 👋", " world", " 🌍"]
        );
        assert_eq!(
            split_qwen35("👨\u{200d}👩\u{200d}👧\u{200d}👦"),
            vec!["👨\u{200d}👩\u{200d}👧\u{200d}👦"]
        );
        assert_eq!(split_qwen35("😀🚀🎉"), vec!["😀🚀🎉"]);
        assert_eq!(split_qwen35("❤️"), vec!["❤️"]);
        assert_eq!(split_qwen35("☕️🍰"), vec!["☕️", "🍰"]);
    }

    #[test]
    fn qwen35_split_punctuation_runs() {
        assert_eq!(
            split_qwen35("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(split_qwen35("()[]{}"), vec!["()[]{}"]);
        assert_eq!(split_qwen35("..."), vec!["..."]);
        assert_eq!(split_qwen35("two?!?!x"), vec!["two", "?!?!", "x"]);
        assert_eq!(split_qwen35("\"quoted\""), vec!["\"quoted", "\""]);
    }

    #[test]
    fn qwen35_split_combining_marks_group_with_letters() {
        assert_eq!(split_qwen35("cafe\u{301}"), vec!["cafe\u{301}"]);
        assert_eq!(split_qwen35("a\u{301}b"), vec!["a\u{301}b"]);
        assert_eq!(split_qwen35("\u{301}a"), vec!["\u{301}a"]);
        assert_eq!(split_qwen35("x \u{301}y"), vec!["x", " \u{301}y"]);
        assert_eq!(split_qwen35(""), Vec::<&str>::new());
    }

    #[test]
    fn nfc_quick_check_reports_decomposed_marks_without_panicking() {
        assert!(is_nfc_quick_check(""));
        assert!(is_nfc_quick_check("Hello, ASCII 123!\n"));
        assert!(is_nfc_quick_check("café naïve résumé"));
        assert!(is_nfc_quick_check("Ελληνικά"));
        assert!(is_nfc_quick_check("русский"));
        assert!(!is_nfc_quick_check("cafe\u{301}"));
        assert!(!is_nfc_quick_check("Ε\u{301}"));
        assert!(!is_nfc_quick_check("и\u{306}"));
        // Leading mark has no base to compose with; variation selectors after
        // symbols are flagged conservatively as "may need composition".
        assert!(is_nfc_quick_check("\u{301}"));
        assert!(!is_nfc_quick_check("❤\u{FE0F}"));
        // Arbitrary codepoints never panic.
        assert!(is_nfc_quick_check("\u{10FFFF}"));
    }

    /// `test_gguf` with the id under `key` replaced by a value of `ty`.
    fn with_id(key: &str, ty: u32, value: &[u8]) -> Result<Tokenizer, TokenizerError> {
        let mut bytes = test_gguf();
        let at = bytes
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .unwrap()
            + key.len();
        // The old entry is a type (u32) and a u32 value.
        let new: Vec<u8> = ty.to_le_bytes().iter().chain(value).copied().collect();
        bytes.splice(at..at + 8, new);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        Tokenizer::from_gguf(&g)
    }

    #[test]
    fn special_token_ids_outside_the_vocabulary_are_refused() {
        let vocab = 270;
        for key in [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.unknown_token_id",
        ] {
            let cases: [(u32, Vec<u8>, i128); 4] = [
                // Past the end, negative, wider than 32 bits, the widest.
                (4, 270u32.to_le_bytes().to_vec(), 270),
                (5, (-1i32).to_le_bytes().to_vec(), -1),
                (10, (1u64 << 32).to_le_bytes().to_vec(), 1 << 32),
                (10, u64::MAX.to_le_bytes().to_vec(), u64::MAX.into()),
            ];
            for (ty, value, id) in cases {
                assert_eq!(
                    with_id(key, ty, &value).err(),
                    Some(TokenizerError::BadTokenId { key, id, vocab }),
                );
            }
            assert!(with_id(key, 4, &269u32.to_le_bytes()).is_ok());
            assert_eq!(with_id(key, 7, &[1]).err(), Some(TokenizerError::BadVocab));
        }
    }
}
