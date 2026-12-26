//! A small reader of XML with namespaces, for the three request bodies of
//! WebDAV, and the escaping of what goes out. No DTD and no entity of its own,
//! so that a short body cannot become a long one; limits on everything else.

use alloc::string::String;
use alloc::vec::Vec;

const MAX_DEPTH: usize = 16;
const MAX_ELEMENTS: usize = 512;
const MAX_ATTRIBUTES: usize = 32;
const MAX_NAME: usize = 128;

#[derive(Debug, PartialEq, Eq)]
pub struct Bad;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Element {
    /// The namespace's URI, not the prefix that the sender chose.
    pub ns: String,
    pub name: String,
    pub children: Vec<Element>,
    /// The text directly in it, in one.
    pub text: String,
}

impl Element {
    pub fn is(&self, ns: &str, name: &str) -> bool {
        self.ns == ns && self.name == name
    }

    pub fn child(&self, ns: &str, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.is(ns, name))
    }

    /// As XML that stands on its own, to be given back.
    pub fn write(&self, out: &mut String) {
        out.push('<');
        out.push_str(&self.name);
        out.push_str(" xmlns=\"");
        escape(&self.ns, out);
        out.push_str("\">");
        escape(&self.text, out);
        self.children.iter().for_each(|c| c.write(out));
        out.push_str("</");
        out.push_str(&self.name);
        out.push('>');
    }
}

/// Text as it may stand in an element or a quoted attribute.
pub fn escape(text: &str, out: &mut String) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Not characters of XML at all.
            c if !allowed(c) => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
}

fn allowed(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | ' '..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..)
}

struct Reader<'a> {
    text: &'a str,
    /// Always on a character boundary: it moves over whole matches.
    at: usize,
    /// Prefix and URI, the newest last.
    spaces: Vec<(String, String)>,
    elements: usize,
}

/// The root element of `bytes`.
pub fn parse(bytes: &[u8]) -> Result<Element, Bad> {
    let text = core::str::from_utf8(bytes).map_err(|_| Bad)?;
    let mut reader = Reader {
        text: text.strip_prefix('\u{feff}').unwrap_or(text),
        at: 0,
        spaces: Vec::new(),
        elements: 0,
    };
    reader.misc()?;
    let root = reader.element(0)?;
    reader.misc()?;
    match reader.rest().is_empty() {
        true => Ok(root),
        false => Err(Bad),
    }
}

impl<'a> Reader<'a> {
    fn rest(&self) -> &'a str {
        self.text.get(self.at..).unwrap_or("")
    }

    fn eat(&mut self, what: &str) -> bool {
        let found = self.rest().starts_with(what);
        if found {
            self.at += what.len();
        }
        found
    }

    fn space(&mut self) {
        let rest = self.rest();
        self.at += rest.len() - rest.trim_start_matches([' ', '\t', '\r', '\n']).len();
    }

    /// Everything up to `end`, which is passed too.
    fn until(&mut self, end: &str) -> Result<&'a str, Bad> {
        let rest = self.rest();
        let n = rest.find(end).ok_or(Bad)?;
        self.at += n + end.len();
        Ok(&rest[..n])
    }

    /// Space, comments and instructions outside the root. Anything else that
    /// begins with `<!` is a DTD, and is refused where the root is expected.
    fn misc(&mut self) -> Result<(), Bad> {
        loop {
            self.space();
            if self.eat("<?") {
                self.until("?>")?;
            } else if self.eat("<!--") {
                self.until("-->")?;
            } else {
                return Ok(());
            }
        }
    }

    fn name(&mut self) -> Result<&'a str, Bad> {
        let rest = self.rest();
        let part = |c: char| {
            c.is_ascii_alphanumeric() || "_-.:".contains(c) || !c.is_ascii() && allowed(c)
        };
        let n = rest.find(|c| !part(c)).unwrap_or(rest.len());
        let first = rest.chars().next().ok_or(Bad)?;
        if n == 0 || n > MAX_NAME || first.is_ascii_digit() || "-.".contains(first) {
            return Err(Bad);
        }
        self.at += n;
        Ok(&rest[..n])
    }

    fn element(&mut self, depth: usize) -> Result<Element, Bad> {
        self.elements += 1;
        if depth >= MAX_DEPTH || self.elements > MAX_ELEMENTS || !self.eat("<") {
            return Err(Bad);
        }
        let qualified = self.name()?;
        let outer = self.spaces.len();
        let mut attributes = 0;
        let closed = loop {
            let before = self.at;
            self.space();
            if self.eat("/>") {
                break true;
            }
            if self.eat(">") {
                break false;
            }
            attributes += 1;
            if attributes > MAX_ATTRIBUTES || before == self.at {
                return Err(Bad);
            }
            let name = self.name()?;
            self.space();
            if !self.eat("=") {
                return Err(Bad);
            }
            self.space();
            let quote = if self.eat("\"") {
                "\""
            } else if self.eat("'") {
                "'"
            } else {
                return Err(Bad);
            };
            let raw = self.until(quote)?;
            if raw.contains('<') {
                return Err(Bad);
            }
            let mut value = String::new();
            unescape(raw, &mut value)?;
            let prefix = match name.split_once(':') {
                Some(("xmlns", p)) if !p.is_empty() => Some(p),
                None if name == "xmlns" => Some(""),
                _ => None,
            };
            if let Some(prefix) = prefix {
                // Only the default namespace can be taken away again.
                if value.is_empty() && !prefix.is_empty() {
                    return Err(Bad);
                }
                self.spaces.push((prefix.into(), value));
            }
        };
        let (prefix, name) = qualified.split_once(':').unwrap_or(("", qualified));
        if name.is_empty() || name.contains(':') {
            return Err(Bad);
        }
        let found = self.spaces.iter().rev().find(|(p, _)| p == prefix);
        let ns = match found {
            Some((_, uri)) => uri.clone(),
            None if prefix.is_empty() => String::new(),
            None if prefix == "xml" => "http://www.w3.org/XML/1998/namespace".into(),
            None => return Err(Bad),
        };
        let mut element = Element {
            ns,
            name: name.into(),
            ..Element::default()
        };
        loop {
            if closed {
                break;
            }
            let rest = self.rest();
            let n = rest.find('<').ok_or(Bad)?;
            unescape(&rest[..n], &mut element.text)?;
            self.at += n;
            if self.eat("</") {
                if self.name()? != qualified {
                    return Err(Bad);
                }
                self.space();
                if !self.eat(">") {
                    return Err(Bad);
                }
                break;
            } else if self.eat("<!--") {
                self.until("-->")?;
            } else if self.eat("<![CDATA[") {
                let data = self.until("]]>")?;
                if !data.chars().all(allowed) {
                    return Err(Bad);
                }
                element.text.push_str(data);
            } else if self.eat("<?") {
                self.until("?>")?;
            } else {
                element.children.push(self.element(depth + 1)?);
            }
        }
        self.spaces.truncate(outer);
        Ok(element)
    }
}

/// Text with the five entities and character references put back.
fn unescape(mut raw: &str, out: &mut String) -> Result<(), Bad> {
    if !raw.chars().all(allowed) {
        return Err(Bad);
    }
    while let Some((before, after)) = raw.split_once('&') {
        out.push_str(before);
        let (name, rest) = after.split_once(';').ok_or(Bad)?;
        let c = match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let number = name.strip_prefix('#').ok_or(Bad)?;
                let (digits, radix) = match number.strip_prefix('x') {
                    Some(hex) => (hex, 16),
                    None => (number, 10),
                };
                if !digits.bytes().all(|b| (b as char).is_digit(radix)) {
                    return Err(Bad);
                }
                let code = u32::from_str_radix(digits, radix).map_err(|_| Bad)?;
                char::from_u32(code).filter(|&c| allowed(c)).ok_or(Bad)?
            }
        };
        out.push(c);
        raw = rest;
    }
    out.push_str(raw);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    /// A `PROPFIND` of macOS's WebDAV file system.
    const MACOS: &str = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<D:propfind xmlns:D=\"DAV:\">\n<D:prop>\n<D:getlastmodified/>\n<D:getcontentlength/>\n<D:creationdate/>\n<D:resourcetype/>\n</D:prop>\n</D:propfind>\n";
    /// A `PROPPATCH` of Windows' redirector.
    const WINDOWS: &str = "<?xml version=\"1.0\" encoding=\"utf-8\" ?><D:propertyupdate xmlns:D=\"DAV:\" xmlns:Z=\"urn:schemas-microsoft-com:\"><D:set><D:prop><Z:Win32CreationTime>Thu, 24 Dec 2026 10:00:00 GMT</Z:Win32CreationTime><Z:Win32FileAttributes>00000020</Z:Win32FileAttributes></D:prop></D:set></D:propertyupdate>";

    #[test]
    fn any_prefix_names_the_same_thing() {
        for text in [
            "<D:propfind xmlns:D=\"DAV:\"><D:allprop/></D:propfind>",
            "<propfind xmlns='DAV:'><allprop /></propfind>",
            "<a:propfind xmlns:a=\"DAV:\"><b:allprop xmlns:b=\"DAV:\"></b:allprop></a:propfind>",
        ] {
            let root = parse(text.as_bytes()).unwrap();
            assert!(root.is("DAV:", "propfind"), "{text}");
            assert!(root.child("DAV:", "allprop").is_some(), "{text}");
        }
        let root = parse(MACOS.as_bytes()).unwrap();
        assert_eq!(root.child("DAV:", "prop").unwrap().children.len(), 4);
        let root = parse(WINDOWS.as_bytes()).unwrap();
        let prop = root
            .child("DAV:", "set")
            .and_then(|s| s.child("DAV:", "prop"));
        assert_eq!(prop.unwrap().children[1].text, "00000020");
    }

    #[test]
    fn text_and_entities() {
        let text = "<a>&lt;&amp;&#x1F600;&#65;<!-- x --><![CDATA[<b>]]></a>";
        assert_eq!(parse(text.as_bytes()).unwrap().text, "<&\u{1f600}A<b>");
        let mut out = String::new();
        parse(b"<o xmlns='x'><h>a&amp;\"</h></o>")
            .unwrap()
            .write(&mut out);
        assert_eq!(parse(out.as_bytes()).unwrap().children[0].text, "a&\"");
    }

    #[test]
    fn what_is_refused() {
        for text in [
            "<D:propfind xmlns:D=\"DAV:\"><D:prop><b:foo xmlns:b=\"\"/></D:prop></D:propfind>",
            "",
            "text",
            "<a>",
            "<a></b>",
            "<a/><b/>",
            "<!DOCTYPE a><a/>",
            "<!DOCTYPE a [<!ENTITY x \"y\">]><a>&x;</a>",
            "<a>&x;</a>",
            "<a>&#0;</a>",
            "<a>&#xD800;</a>",
            "<a>&#+1;</a>",
            "<p:a/>",
            "<a x=1/>",
            "<a x=\"<\"/>",
            "<a x=\"1\"y=\"2\"/>",
            "<1/>",
        ] {
            assert_eq!(parse(text.as_bytes()), Err(Bad), "{text}");
        }
        assert!(parse(b"\xff<a/>").is_err());
        let deep = |n| format!("{}{}", "<a>".repeat(n), "</a>".repeat(n));
        assert!(parse(deep(MAX_DEPTH).as_bytes()).is_ok());
        assert!(parse(deep(MAX_DEPTH + 1).as_bytes()).is_err());
        let wide = format!("<a>{}</a>", "<b/>".repeat(MAX_ELEMENTS));
        assert!(parse(wide.as_bytes()).is_err());
        assert!(parse(format!("<{}/>", "n".repeat(MAX_NAME + 1)).as_bytes()).is_err());
    }

    #[test]
    fn no_bytes_make_the_reader_panic() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize
        };
        for text in [MACOS, WINDOWS] {
            for n in 0..text.len() {
                let _ = parse(&text.as_bytes()[..n]);
            }
        }
        for i in 0..100_000 {
            let mut b = [MACOS, WINDOWS][i % 2].as_bytes().to_vec();
            for _ in 0..=next() % 6 {
                let at = next() % b.len();
                match next() % 3 {
                    0 => b[at] = next() as u8,
                    1 => b.truncate(at.max(1)),
                    _ => b.insert(at, b"<>/&;:=\"'!?[]-"[next() % 14]),
                }
            }
            let _ = parse(&b);
            let noise: Vec<u8> = (0..next() % 40).map(|_| next() as u8).collect();
            let _ = parse(&noise);
        }
    }
}
