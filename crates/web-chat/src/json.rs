//! The JSON of the file API: strings that are escaped, and a reader of one flat
//! object, which is all that a request is.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// `text` as a JSON string, with its quotes.
pub fn string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            c if c < ' ' => out += &format!("\\u{:04x}", u32::from(c)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, PartialEq, Eq)]
pub enum Value {
    Text(String),
    Number(u64),
    Bool(bool),
    Null,
}

/// The members of one object. `None` for anything else: nesting, a name given
/// twice, a number that is no u64.
pub fn object(text: &[u8]) -> Option<Vec<(String, Value)>> {
    let mut p = Reader(core::str::from_utf8(text).ok()?);
    let mut out: Vec<(String, Value)> = Vec::new();
    p.expect('{')?;
    if p.expect('}').is_none() {
        loop {
            let name = p.text()?;
            p.expect(':')?;
            let value = p.value()?;
            // No request has more.
            if out.len() >= 8 || out.iter().any(|(n, _)| *n == name) {
                return None;
            }
            out.push((name, value));
            if p.expect(',').is_none() {
                p.expect('}')?;
                break;
            }
        }
    }
    p.space();
    p.0.is_empty().then_some(out)
}

struct Reader<'a>(&'a str);

impl Reader<'_> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn expect(&mut self, c: char) -> Option<()> {
        self.space();
        self.0 = self.0.strip_prefix(c)?;
        Some(())
    }

    fn value(&mut self) -> Option<Value> {
        self.space();
        for (word, value) in [
            ("true", Value::Bool(true)),
            ("false", Value::Bool(false)),
            ("null", Value::Null),
        ] {
            if let Some(rest) = self.0.strip_prefix(word) {
                self.0 = rest;
                return Some(value);
            }
        }
        if self.0.starts_with('"') {
            return self.text().map(Value::Text);
        }
        let end = self.0.find(|c: char| !c.is_ascii_digit());
        let (digits, rest) = self.0.split_at(end.unwrap_or(self.0.len()));
        self.0 = rest;
        digits.parse().ok().map(Value::Number)
    }

    fn text(&mut self) -> Option<String> {
        self.expect('"')?;
        let mut out = String::new();
        let mut chars = self.0.chars();
        loop {
            match chars.next()? {
                '"' => break,
                '\\' => out.push(match chars.next()? {
                    c @ ('"' | '\\' | '/') => c,
                    'b' => '\u{8}',
                    'f' => '\u{c}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        let mut unit = || {
                            let mut v = 0;
                            for _ in 0..4 {
                                v = v * 16 + chars.next()?.to_digit(16)?;
                            }
                            Some(v)
                        };
                        let mut v = unit()?;
                        if (0xd800..0xdc00).contains(&v) {
                            if chars.next()? != '\\' || chars.next()? != 'u' {
                                return None;
                            }
                            let mut low = 0;
                            for _ in 0..4 {
                                low = low * 16 + chars.next()?.to_digit(16)?;
                            }
                            if !(0xdc00..0xe000).contains(&low) {
                                return None;
                            }
                            v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                        }
                        char::from_u32(v)?
                    }
                    _ => return None,
                }),
                c if c < ' ' => return None,
                c => out.push(c),
            }
        }
        self.0 = chars.as_str();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_go_there_and_back() {
        for text in ["", "a\"b\\c", "\u{1}\n<>", "模型 🙂"] {
            let json = format!("{{\"p\":{}}}", string(text));
            let got = object(json.as_bytes()).unwrap();
            assert_eq!(got, [("p".into(), Value::Text(text.into()))]);
        }
        assert_eq!(
            object(br#" {"a": "\ud83d\ude42", "b":12, "c":true,"d":null} "#)
                .unwrap()
                .len(),
            4
        );
        for bad in [
            "",
            "[]",
            "{",
            "{}x",
            "{\"a\":1,}",
            "{\"a\":1,\"a\":2}",
            "{\"a\":{}}",
            "{\"a\":-1}",
            "{\"a\":1.5}",
            "{\"a\":18446744073709551616}",
            "{\"a\":\"\\ud800\"}",
            "{\"a\":\"\\ud800\\u0041\"}",
            "{\"a\":\"\n\"}",
        ] {
            assert_eq!(object(bad.as_bytes()), None, "{bad:?}");
        }
    }
}
