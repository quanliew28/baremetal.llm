//! Splitting, terms, subject and value, and the write gates. Cue words are
//! English, Malay and Chinese; they are our own lists, not the paper's.

/// Distinct terms indexed per record.
pub const TERMS: usize = 20;

pub fn fnv(seed: u32, c: char) -> u32 {
    let mut h = seed;
    let mut b = [0u8; 4];
    for &x in c.encode_utf8(&mut b).as_bytes() {
        h = (h ^ u32::from(x)).wrapping_mul(0x0100_0193);
    }
    h
}

pub const FNV: u32 = 0x811c_9dc5;

pub fn hash_lower(s: &str) -> u32 {
    s.chars().fold(FNV, |h, c| fnv(h, c.to_ascii_lowercase()))
}

pub fn is_han(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}')
}

const STOP: &[&str] = &[
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "do",
    "does",
    "did",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "and",
    "or",
    "but",
    "with",
    "by",
    "from",
    "as",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "my",
    "our",
    "your",
    "his",
    "her",
    "their",
    "i",
    "we",
    "you",
    "he",
    "she",
    "they",
    "me",
    "us",
    "them",
    "what",
    "which",
    "who",
    "whom",
    "when",
    "where",
    "why",
    "how",
    "can",
    "could",
    "would",
    "should",
    "will",
    "shall",
    "may",
    "please",
    "tell",
    "remind",
    "give",
    "show",
    "say",
    "said",
    "about",
    "again",
    "now",
    "then",
    "so",
    "if",
    "not",
    "no",
    "yes",
    "have",
    "has",
    "had",
    "just",
    "also",
    "any",
    "some",
    // history and correction cues
    "previous",
    "previously",
    "before",
    "used",
    "earlier",
    "originally",
    "formerly",
    "old",
    "actually",
    "correction",
    "instead",
    "current",
    "currently",
    "latest",
    // Malay
    "yang",
    "dan",
    "di",
    "ke",
    "dari",
    "itu",
    "ini",
    "ialah",
    "adalah",
    "saya",
    "kami",
    "kita",
    "awak",
    "anda",
    "apa",
    "apakah",
    "bila",
    "mana",
    "siapa",
    "berapa",
    "bagaimana",
    "untuk",
    "dengan",
    "pada",
    "akan",
    "telah",
    "sudah",
    "sila",
    "tolong",
    "beritahu",
    "dahulu",
    "sebelum",
    "sebenarnya",
    "sekarang",
    "kini",
];

/// Chinese words that carry no subject. Longer ones come first.
const STOP_ZH: &[&str] = &[
    "实际上",
    "请问",
    "告诉",
    "什么",
    "多少",
    "哪个",
    "哪里",
    "现在",
    "目前",
    "以前",
    "之前",
    "原来",
    "其实",
    "不对",
    "更正",
    "最新",
    "我们",
    "一下",
    "改为",
    "改成",
    "改到",
    "换成",
    "换到",
    "定在",
    "定为",
    "设为",
];
const STOP_HAN: &str = "的是了我你他她它吗呢吧在和与为请问哪谁几个这那啊";

fn is_joiner(c: char) -> bool {
    matches!(
        c,
        '_' | '-' | '.' | '/' | '\\' | ':' | '@' | '$' | '#' | '%' | '+' | ',' | '\'' | '~'
    )
}

/// Whitespace-free Latin runs with the punctuation around them trimmed, as byte ranges.
pub fn words(s: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut at = 0;
    core::iter::from_fn(move || loop {
        let rest = &s[at..];
        let inside = |c: char| (c.is_alphanumeric() && !is_han(c)) || is_joiner(c);
        let start = at + rest.find(inside)?;
        let end = s[start..]
            .find(|c| !inside(c))
            .map_or(s.len(), |n| start + n);
        at = end;
        let raw = &s[start..end];
        let lead = raw.trim_start_matches(['.', ',', ':', '\'', '-', '+']);
        let start = start + (raw.len() - lead.len());
        let w = lead.trim_end_matches(['.', ',', ':', '\'', '-', '/', '\\']);
        if !w.is_empty() {
            return Some((start, w));
        }
    })
}

fn stem(w: &str) -> &str {
    let w = w.strip_suffix("'s").unwrap_or(w);
    if w.len() > 3
        && w.ends_with('s')
        && !w.ends_with("ss")
        && w.bytes().all(|b| b.is_ascii_alphabetic())
    {
        &w[..w.len() - 1]
    } else {
        w
    }
}

fn stopped(w: &str) -> bool {
    STOP.iter().any(|x| w.eq_ignore_ascii_case(x))
}

/// Calls `f(hash, strong)` for every content term. Strong terms look like
/// identifiers: they are kept first when a record has too many terms.
pub fn each_term(s: &str, f: &mut dyn FnMut(u32, bool)) {
    for (_, w) in words(s) {
        let w = w.strip_suffix("'s").unwrap_or(w);
        if stopped(w) {
            continue;
        }
        let strong = w.chars().any(|c| c.is_ascii_digit() || is_joiner(c));
        f(hash_lower(stem(w)), strong);
        if w.chars().any(is_joiner) {
            for p in w.split(is_joiner) {
                if p.chars().count() > 1 && !stopped(p) {
                    f(hash_lower(stem(p)), false);
                }
            }
        }
    }
    // Han text has no spaces: overlapping pairs stand in for words.
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    let mut skip_to = 0;
    for (i, c) in s.char_indices().chain([(s.len(), ' ')]) {
        if i < skip_to {
            continue;
        }
        let cue = STOP_ZH
            .iter()
            .find(|w| s[i.min(s.len())..].starts_with(**w));
        if let Some(w) = cue {
            skip_to = i + w.len();
        }
        if cue.is_some() || !is_han(c) || STOP_HAN.contains(c) {
            if let (1, Some(p)) = (run, prev) {
                f(fnv(FNV, p), false);
            }
            prev = None;
            run = 0;
            continue;
        }
        if let Some(p) = prev {
            f(fnv(fnv(FNV, p), c), false);
        }
        prev = Some(c);
        run += 1;
    }
}

/// Distinct terms of `s`, strong ones first.
pub fn terms(s: &str, out: &mut [u32; TERMS]) -> usize {
    let mut n = 0;
    for want in [true, false] {
        each_term(s, &mut |h, strong| {
            if strong == want && n < TERMS && !out[..n].contains(&h) {
                out[n] = h;
                n += 1;
            }
        });
    }
    n
}

pub fn asks_history(q: &str) -> bool {
    let mut prev = "";
    for (_, w) in words(q) {
        if [
            "previous",
            "previously",
            "before",
            "earlier",
            "originally",
            "formerly",
            "dahulu",
            "sebelum",
            "sebelumnya",
        ]
        .iter()
        .any(|x| w.eq_ignore_ascii_case(x))
            || (prev.eq_ignore_ascii_case("used") && w.eq_ignore_ascii_case("to"))
        {
            return true;
        }
        prev = w;
    }
    ["以前", "之前", "原来", "原先", "上次"]
        .iter()
        .any(|x| q.contains(x))
}

/// What a statement is about and what it says about it.
#[derive(Clone, Copy, Default)]
pub struct Claim {
    /// 0 when the statement has no `subject <marker> value` shape.
    pub subject: u32,
    pub value: u32,
    pub subject_terms: u32,
    pub possessive: bool,
    pub correction: bool,
    pub value_like: bool,
}

/// Byte range of the first word or sign that separates subject from value.
/// "was" and "were" are left out: they usually tell history, not an update.
fn marker(s: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut take = |at: usize, len: usize| {
        if best.is_none_or(|(b, _)| at < b) {
            best = Some((at, len));
        }
    };
    for m in [
        "是", "改为", "改成", "改到", "换成", "换到", "定在", "定为", "设为", "：", "=", ": ",
    ] {
        if let Some(at) = s.find(m) {
            take(at, m.len());
        }
    }
    let mut moved = false;
    for (at, w) in words(s) {
        let is = |x: &str| w.eq_ignore_ascii_case(x);
        if is("is") || is("are") || is("equals") || is("ialah") || is("adalah") {
            take(at, w.len());
            break;
        }
        if moved && (is("to") || is("kepada") || is("ke")) {
            take(at, w.len());
            break;
        }
        moved |= [
            "changed",
            "moved",
            "updated",
            "rescheduled",
            "set",
            "ditukar",
            "dipindahkan",
            "diubah",
        ]
        .iter()
        .any(|x| is(x));
    }
    best
}

fn has_word(s: &str, list: &[&str]) -> bool {
    words(s).any(|(_, w)| list.iter().any(|x| w.eq_ignore_ascii_case(x)))
}

fn has_sub(s: &str, list: &[&str]) -> bool {
    list.iter().any(|x| s.contains(x))
}

fn is_correction(s: &str) -> bool {
    has_word(
        s,
        &[
            "now",
            "sekarang",
            "kini",
            "actually",
            "correction",
            "instead",
            "sebenarnya",
            "pembetulan",
            "changed",
            "updated",
            "rescheduled",
            "ditukar",
            "diubah",
        ],
    ) || has_sub(
        s,
        &[
            "现在", "不对", "更正", "其实", "改为", "改成", "改到", "换成", "换到",
        ],
    )
}

fn is_possessive(s: &str) -> bool {
    has_word(s, &["my", "our", "saya", "kami", "kita"]) || has_sub(s, &["我"])
}

fn value_like(w: &str) -> bool {
    w.chars()
        .any(|c| c.is_ascii_digit() || matches!(c, '/' | '\\' | '_'))
        || w.chars().next().is_some_and(char::is_uppercase)
}

pub fn claim(s: &str) -> Claim {
    let mut c = Claim {
        possessive: is_possessive(s),
        correction: is_correction(s),
        ..Claim::default()
    };
    let Some((at, len)) = marker(s) else { return c };
    let (before, after) = (&s[..at], &s[at + len..]);
    // A short value with a figure or a name in it, not a description.
    let short = words(after).count() <= 3;
    // Order-independent: "port of alpha" and "alpha's port" are one subject.
    let mut set = [0u32; TERMS];
    let mut n = 0;
    each_term(before, &mut |h, _| {
        let verb = [
            "changed",
            "moved",
            "updated",
            "rescheduled",
            "ditukar",
            "dipindahkan",
            "diubah",
        ]
        .iter()
        .any(|w| h == hash_lower(w));
        if !verb && n < TERMS && !set[..n].contains(&h) {
            set[n] = h;
            n += 1;
        }
    });
    if n == 0 {
        return c;
    }
    set[..n].sort_unstable();
    c.subject = set[..n]
        .iter()
        .fold(FNV, |h, &t| (h ^ t).wrapping_mul(0x0100_0193))
        .max(1);
    c.subject_terms = n as u32;
    let mut v = FNV;
    for ch in after.chars().filter(|c| is_han(*c)) {
        if !"现在了的".contains(ch) {
            v = fnv(v, ch);
        }
    }
    for (_, w) in words(after) {
        if !["now", "sekarang", "kini"]
            .iter()
            .any(|x| w.eq_ignore_ascii_case(x))
        {
            v = w
                .chars()
                .fold(fnv(v, ' '), |h, c| fnv(h, c.to_ascii_lowercase()));
        }
        c.value_like |= short && value_like(w);
    }
    c.value = v;
    c
}

fn is_uuid(w: &str) -> bool {
    w.len() == 36
        && w.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

/// How much a statement looks like something to keep; 0 means drop it.
pub fn gate(s: &str) -> u8 {
    let (mut number, mut key, mut code, mut ident, mut name) = (false, false, false, false, false);
    for (at, w) in words(s) {
        let digit = w.bytes().any(|b| b.is_ascii_digit());
        let alpha = w.chars().any(char::is_alphabetic);
        number |= digit;
        key |= is_uuid(w) || (digit && w.len() >= 8 && w.bytes().all(|b| b.is_ascii_hexdigit()));
        code |= (alpha && w.contains(['/', '\\', '_', '@'])) || w.contains("::");
        code |= s[at + w.len()..].starts_with('(') && s[at + w.len()..].starts_with("()");
        let mut lower = false;
        for c in w.chars() {
            code |= lower && c.is_uppercase();
            lower = c.is_lowercase();
        }
        ident |= digit && alpha;
        // A capital after other words is a name; at the start it is just grammar.
        let before = s[..at].trim_end();
        let opening = before.is_empty() || before.ends_with([':', '"', '(', '-', '*']);
        name |= !opening
            && w != "I"
            && !w.starts_with("I'")
            && w.chars().next().is_some_and(char::is_uppercase);
    }
    code |= s.matches('`').count() >= 2;
    let when_or_money = has_word(
        s,
        &[
            "january",
            "february",
            "march",
            "april",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            "tomorrow",
            "tonight",
            "noon",
            "midnight",
            "dollar",
            "dollars",
            "ringgit",
            "januari",
            "februari",
            "mac",
            "mei",
            "julai",
            "ogos",
            "oktober",
            "disember",
            "isnin",
            "selasa",
            "rabu",
            "khamis",
            "jumaat",
            "sabtu",
            "ahad",
            "esok",
        ],
    ) || has_sub(
        s,
        &[
            "$", "€", "£", "¥", "元", "星期", "周一", "周二", "周三", "周四", "周五", "周六",
            "周日", "明天", "点钟",
        ],
    );
    let mine = is_possessive(s) || has_word(s, &["i"]);
    let preference = (mine
        && (has_word(
            s,
            &[
                "is", "are", "prefer", "prefers", "like", "love", "hate", "use", "want", "need",
                "ialah", "adalah", "suka", "lebih", "guna", "gunakan", "mahu",
            ],
        ) || has_sub(s, &["是", "喜欢", "偏好", "想要", "用"])))
        || has_word(s, &["prefer", "name", "nama"])
        || has_sub(s, &["名字", "叫", "喜欢"]);
    let decision = has_word(
        s,
        &[
            "decided",
            "decide",
            "agreed",
            "chose",
            "chosen",
            "must",
            "never",
            "always",
            "memutuskan",
            "setuju",
            "mesti",
            "jangan",
        ],
    ) || has_sub(
        s,
        &[
            "we will", "We will", "we'll", "决定", "同意", "必须", "不要",
        ],
    );
    u8::from(number) * 2
        + u8::from(key) * 2
        + u8::from(code) * 2
        + u8::from(ident)
        + u8::from(when_or_money)
        + u8::from(name)
        + u8::from(preference) * 2
        + u8::from(decision) * 2
        + u8::from(is_correction(s)) * 2
}

/// Statements of `text` as trimmed byte ranges. A boundary needs a newline, a
/// Chinese stop, or `.!?` before a space, so numbers, URLs and paths stay whole.
pub fn each_statement(text: &str, f: &mut dyn FnMut(usize, usize)) {
    let mut fenced = false;
    let mut line_at = 0;
    for line in text.split_inclusive('\n') {
        let base = line_at;
        line_at += line.len();
        let body = line.trim_end();
        let lead = body.trim_start();
        if lead.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        let code = fenced
            || body.starts_with("    ")
            || body.starts_with('\t')
            || body.ends_with([';', '{', '}']);
        let mut emit = |a: usize, b: usize| {
            let piece = &body[a..b];
            let start = a + (piece.len() - piece.trim_start().len());
            let len = piece.trim().len();
            if len > 0 {
                f(base + start, base + start + len);
            }
        };
        let mut from = 0;
        let (mut tick, mut quote) = (false, false);
        if !code {
            let mut it = body.char_indices().peekable();
            while let Some((i, c)) = it.next() {
                match c {
                    '`' => tick = !tick,
                    '"' if !tick => quote = !quote,
                    '“' => quote = true,
                    '”' => quote = false,
                    _ => {}
                }
                if tick || quote {
                    continue;
                }
                let spaced = it.peek().is_none_or(|&(_, n)| n.is_whitespace());
                let stop = match c {
                    '。' | '！' | '？' => true,
                    '!' | '?' => spaced,
                    '.' => spaced && !abbreviation(&body[from..i]),
                    _ => false,
                };
                if stop {
                    emit(from, i + c.len_utf8());
                    from = i + c.len_utf8();
                }
            }
        }
        emit(from, body.len());
    }
}

fn abbreviation(before: &str) -> bool {
    let w = before
        .rsplit(|c: char| c.is_whitespace() || c == '(')
        .next()
        .unwrap_or("");
    [
        "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "e.g", "i.e", "no", "jr", "sr",
        "approx", "en", "pn", "sdn", "bhd", "dll",
    ]
    .iter()
    .any(|a| w.eq_ignore_ascii_case(a))
}

/// A question asks for a fact; storing it would answer later questions with itself.
pub fn is_question(s: &str) -> bool {
    s.ends_with(['?', '？']) || s.ends_with("吗") || s.ends_with("吗。")
}
