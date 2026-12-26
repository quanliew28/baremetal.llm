//! Text to tokens, with the indents of blocks.
//!
//! A [`Line`] is one line of the program; brackets that are open at the end of
//! a line of text carry it on into the next.

use alloc::string::String;
use alloc::vec::Vec;

use crate::ast::MAX_BRACKETS;
use crate::diagnostic::Kind;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    /// A name or a word such as `if`; `&&` and `||` come as `and` and `or`.
    Name(String),
    /// Up to `2^63`, which only a minus before it makes valid.
    Int(u64),
    Float(f64),
    Text(String),
    /// An operator or mark.
    Mark(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
    pub column: u32,
}

/// What is wrong at a place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub line: u32,
    pub column: u32,
    pub kind: Kind,
    pub message: String,
    pub hint: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Line<'a> {
    pub number: u32,
    /// The spaces and tabs it begins with.
    pub indent: &'a str,
    pub tokens: Vec<Token>,
    /// The first thing on it that could not be read.
    pub fault: Option<Fault>,
}

const MARKS: &[(&str, &str)] = &[
    ("==", "=="),
    ("!=", "!="),
    ("<>", "!="),
    ("<=", "<="),
    (">=", ">="),
    ("+=", "+="),
    ("-=", "-="),
    ("*=", "*="),
    ("/=", "/="),
    ("(", "("),
    (")", ")"),
    ("[", "["),
    ("]", "]"),
    ("{", "{"),
    ("}", "}"),
    (",", ","),
    (":", ":"),
    (".", "."),
    ("=", "="),
    ("<", "<"),
    (">", ">"),
    ("+", "+"),
    ("-", "-"),
    ("*", "*"),
    ("/", "/"),
    ("%", "%"),
    ("!", "!"),
];

/// A line that starts one of these cannot be inside brackets.
const HEADS: &[&str] = &[
    "state", "fn", "def", "function", "view", "on", "test", "uses",
];

fn starts_block(raw: &str) -> bool {
    HEADS.iter().any(|head| {
        raw.strip_prefix(head).is_some_and(|rest| {
            rest.starts_with(':')
                || (rest.starts_with(' ') && {
                    let next = rest.trim_start().bytes().next();
                    next.is_some_and(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'"')
                })
        })
    })
}

fn fault(line: u32, column: u32, message: &str, hint: &str) -> Fault {
    Fault {
        line,
        column,
        kind: Kind::Syntax,
        message: message.into(),
        hint: (!hint.is_empty()).then(|| hint.into()),
    }
}

/// The lines that hold something. A ``` fence before the first of them and
/// after the last is skipped.
pub fn lex(source: &str) -> Vec<Line<'_>> {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let filled = |(_, raw): &(usize, &str)| !raw.trim().is_empty();
    let fence = |found: Option<(usize, &str)>| {
        found.and_then(|(i, raw)| raw.trim_start().starts_with("```").then_some(i))
    };
    let first = fence(source.lines().enumerate().find(filled));
    let last = fence(source.lines().enumerate().filter(filled).last());

    let mut lines: Vec<Line<'_>> = Vec::new();
    let mut open = 0usize;
    for (index, raw) in source.lines().enumerate() {
        if Some(index) == first || Some(index) == last {
            continue;
        }
        let number = u32::try_from(index).map_or(u32::MAX, |n| n.saturating_add(1));
        let body = raw.trim_start_matches([' ', '\t']);
        if open > 0 && starts_block(raw) {
            unclosed(&mut lines);
            open = 0;
        }
        if open == 0 {
            if body.trim_end().is_empty() || body.starts_with('#') {
                continue;
            }
            let indent = raw.get(..raw.len() - body.len()).unwrap_or("");
            lines.push(Line {
                number,
                indent,
                tokens: Vec::new(),
                fault: None,
            });
        }
        if let Some(line) = lines.last_mut() {
            let skipped = raw.len() - body.len();
            if let Err(found) = scan(body, number, skipped, &mut open, &mut line.tokens) {
                line.fault.get_or_insert(found);
                open = 0;
            }
        }
    }
    if open > 0 {
        unclosed(&mut lines);
    }
    lines
}

fn unclosed(lines: &mut [Line<'_>]) {
    if let Some(line) = lines.last_mut() {
        let number = line.number;
        line.fault.get_or_insert(fault(
            number,
            1,
            "a bracket opened on this line is never closed",
            "close every ( [ { on the same line",
        ));
    }
}

fn scan(
    mut rest: &str,
    line: u32,
    mut column: usize,
    open: &mut usize,
    tokens: &mut Vec<Token>,
) -> Result<(), Fault> {
    while let Some(c) = rest.chars().next() {
        let at = u32::try_from(column).map_or(u32::MAX, |n| n.saturating_add(1));
        let (tok, used) = if c == ' ' || c == '\t' || c == '\r' {
            (None, 1)
        } else if c == '#' {
            return Ok(());
        } else if c.is_ascii_alphabetic() || c == '_' {
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let word = rest.get(..end).unwrap_or("");
            (Some(Tok::Name(word.into())), end)
        } else if c.is_ascii_digit() {
            let (tok, used) = number(rest, line, at)?;
            (Some(tok), used)
        } else if c == '"' || c == '\'' {
            let (text, used) = string(rest, c, line, at)?;
            (Some(Tok::Text(text)), used)
        } else if rest.starts_with("&&") {
            (Some(Tok::Name("and".into())), 2)
        } else if rest.starts_with("||") {
            (Some(Tok::Name("or".into())), 2)
        } else if let Some((found, mark)) = MARKS.iter().find(|(m, _)| rest.starts_with(m)) {
            match *mark {
                "(" | "[" | "{" => {
                    *open += 1;
                    if *open > MAX_BRACKETS {
                        let mut deep = fault(
                            line,
                            at,
                            "brackets are nested too deep",
                            "split the expression into several lines",
                        );
                        deep.kind = Kind::TooLarge;
                        return Err(deep);
                    }
                }
                ")" | "]" | "}" => *open = open.saturating_sub(1),
                _ => {}
            }
            (Some(Tok::Mark(mark)), found.len())
        } else {
            let hint = match c {
                ';' => "write one statement on each line",
                '`' => "remove the ` marks",
                _ => "",
            };
            let mut found = fault(line, at, "this character has no meaning here", hint);
            found.message = alloc::format!("`{c}` has no meaning here");
            return Err(found);
        };
        if let Some(tok) = tok {
            tokens.push(Token {
                tok,
                line,
                column: at,
            });
        }
        column += rest.get(..used).map_or(1, |s| s.chars().count());
        rest = rest.get(used..).unwrap_or("");
    }
    Ok(())
}

fn number(rest: &str, line: u32, at: u32) -> Result<(Tok, usize), Fault> {
    let bytes = rest.as_bytes();
    let digits = |mut i: usize| {
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        i
    };
    let mut end = digits(0);
    let mut fraction = false;
    if bytes.get(end) == Some(&b'.') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
        end = digits(end + 1);
        fraction = true;
    }
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        let sign = usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
        if bytes.get(end + 1 + sign).is_some_and(u8::is_ascii_digit) {
            end = digits(end + 1 + sign);
            fraction = true;
        }
    }
    if bytes
        .get(end)
        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return Err(fault(
            line,
            at,
            "a number runs into a word",
            "write digits only, and put `*` between a number and a name",
        ));
    }
    let text = rest.get(..end).unwrap_or("");
    let too_large = || {
        let mut found = fault(line, at, "this number is too large", "use a smaller number");
        found.kind = Kind::TooLarge;
        found
    };
    let tok = if fraction {
        let value: f64 = text.parse().map_err(|_| too_large())?;
        if !value.is_finite() {
            return Err(too_large());
        }
        Tok::Float(value)
    } else {
        let value: u64 = text.parse().map_err(|_| too_large())?;
        if value > 1 << 63 {
            return Err(too_large());
        }
        Tok::Int(value)
    };
    Ok((tok, end))
}

fn string(rest: &str, quote: char, line: u32, at: u32) -> Result<(String, usize), Fault> {
    let mut text = String::new();
    let mut chars = rest.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        if c == quote {
            return Ok((text, i + c.len_utf8()));
        }
        if c == '\\' {
            text.push(match chars.next() {
                Some((_, 'n')) => '\n',
                Some((_, 't')) => '\t',
                Some((_, c @ ('"' | '\'' | '\\'))) => c,
                _ => {
                    return Err(fault(
                        line,
                        at,
                        "unknown `\\` in a text",
                        "only \\n \\t \\\" \\' and \\\\ are known",
                    ))
                }
            });
        } else if c.is_control() && c != '\t' {
            return Err(fault(line, at, "a control character in a text", ""));
        } else {
            text.push(c);
        }
    }
    Err(fault(
        line,
        at,
        "this text has no closing quote",
        "end the text with the quote it began with, on the same line",
    ))
}
