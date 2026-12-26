//! `http` and `https` addresses, strictly.

use crate::Error;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// The longest address taken.
pub const MAX_URL: usize = 8192;
const MAX_HOST: usize = 253;
const MAX_LABEL: usize = 63;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Http,
    Https,
}

impl Scheme {
    pub fn name(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }

    pub fn port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Host {
    /// Lower case.
    Name(String),
    V4([u8; 4]),
}

impl fmt::Display for Host {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => f.write_str(name),
            Self::V4([a, b, c, d]) => write!(f, "{a}.{b}.{c}.{d}"),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Url {
    pub scheme: Scheme,
    pub host: Host,
    pub port: u16,
    /// Begins with `/`; percent signs are left as they are.
    pub path: String,
    /// Without the `?`. Often a secret, so `Debug` hides it.
    pub query: Option<String>,
}

impl fmt::Debug for Url {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let query = if self.query.is_some() { "?…" } else { "" };
        write!(f, "{}{query}", self.without_query())
    }
}

/// `text` as a `String`, or no memory.
pub(crate) fn copy(text: &str) -> Result<String, Error> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())
        .map_err(|_| Error::Memory)?;
    out.push_str(text);
    Ok(out)
}

/// Printable ASCII but no space or `\`: the rest must be percent-encoded.
fn clean(text: &str) -> bool {
    text.len() <= MAX_URL && text.bytes().all(|b| b.is_ascii_graphic() && b != b'\\')
}

impl Url {
    /// A fragment is dropped; user names and IPv6 are refused.
    pub fn parse(text: &str) -> Result<Url, Error> {
        if !clean(text) {
            return Err(Error::BadUrl);
        }
        let (scheme, rest) = text.split_once("://").ok_or(Error::BadUrl)?;
        let scheme = if scheme.eq_ignore_ascii_case("http") {
            Scheme::Http
        } else if scheme.eq_ignore_ascii_case("https") {
            Scheme::Https
        } else {
            return Err(Error::BadUrl);
        };
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, tail) = rest.split_at(end);
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => (host, parse_port(port)?),
            None => (authority, scheme.port()),
        };
        let tail = tail.split('#').next().unwrap_or("");
        let (path, query) = match tail.split_once('?') {
            Some((path, query)) => (path, Some(copy(query)?)),
            None => (tail, None),
        };
        Ok(Url {
            scheme,
            host: parse_host(host)?,
            port,
            path: copy(if path.is_empty() { "/" } else { path })?,
            query,
        })
    }

    /// Where a `Location` on this address points.
    pub fn resolve(&self, location: &str) -> Result<Url, Error> {
        if !clean(location) {
            return Err(Error::BadUrl);
        }
        let location = location.split('#').next().unwrap_or("");
        let first = location.split(['/', '?']).next().unwrap_or("");
        if first.contains(':') {
            return Url::parse(location);
        }
        if location.starts_with("//") {
            return Url::parse(&format!("{}:{location}", self.scheme.name()));
        }
        let mut next = self.clone();
        if location.is_empty() {
            return Ok(next);
        }
        let (path, query) = match location.split_once('?') {
            Some((path, query)) => (path, Some(copy(query)?)),
            None => (location, None),
        };
        next.query = query;
        if path.starts_with('/') {
            next.path = remove_dots(path)?;
        } else if !path.is_empty() {
            let folder = self.path.rfind('/').map_or("/", |at| &self.path[..=at]);
            next.path = remove_dots(&format!("{folder}{path}"))?;
        }
        if next.text_len() > MAX_URL {
            return Err(Error::BadUrl);
        }
        Ok(next)
    }

    /// The host, with the port if it is not the scheme's: the `Host` header.
    pub fn authority(&self) -> String {
        if self.port == self.scheme.port() {
            format!("{}", self.host)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Safe to show and to store.
    pub fn without_query(&self) -> String {
        format!("{}://{}{}", self.scheme.name(), self.authority(), self.path)
    }

    /// All of it, query included.
    pub fn text(&self) -> String {
        let mut out = self.without_query();
        if let Some(query) = &self.query {
            out.push('?');
            out.push_str(query);
        }
        out
    }

    fn text_len(&self) -> usize {
        self.path.len() + self.query.as_ref().map_or(0, |q| q.len() + 1) + MAX_HOST + 16
    }

    /// Scheme, host and port: what credentials are bound to.
    pub fn same_origin(&self, other: &Url) -> bool {
        self.scheme == other.scheme && self.host == other.host && self.port == other.port
    }
}

fn parse_port(text: &str) -> Result<u16, Error> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::BadUrl);
    }
    text.parse()
        .ok()
        .filter(|&port| port != 0)
        .ok_or(Error::BadUrl)
}

fn parse_host(text: &str) -> Result<Host, Error> {
    let label = |l: &str| {
        !l.is_empty()
            && l.len() <= MAX_LABEL
            && l.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    };
    if text.len() > MAX_HOST || !text.split('.').all(label) {
        return Err(Error::BadUrl);
    }
    let last = text.rsplit('.').next().unwrap_or("");
    // A name that looks like a number must be a plain dotted quad: `127.1`,
    // `0x7f000001` and `010.0.0.1` mean different things to different readers.
    let numeric = last.bytes().all(|b| b.is_ascii_digit())
        || last.starts_with("0x")
        || last.starts_with("0X");
    if !numeric {
        let mut name = copy(text)?;
        name.make_ascii_lowercase();
        return Ok(Host::Name(name));
    }
    let mut address = [0; 4];
    let mut parts = text.split('.');
    for byte in &mut address {
        let part = parts.next().ok_or(Error::BadUrl)?;
        let plain =
            part.bytes().all(|b| b.is_ascii_digit()) && !(part.len() > 1 && part.starts_with('0'));
        *byte = part.parse().ok().filter(|_| plain).ok_or(Error::BadUrl)?;
    }
    if parts.next().is_some() {
        return Err(Error::BadUrl);
    }
    Ok(Host::V4(address))
}

/// `.` and `..` taken out of an absolute path.
fn remove_dots(path: &str) -> Result<String, Error> {
    let mut parts: Vec<&str> = Vec::new();
    let mut folder = false;
    for part in path.split('/').skip(1) {
        folder = matches!(part, "." | "..");
        match part {
            "." => {}
            ".." => {
                parts.pop();
            }
            part => {
                parts.try_reserve(1).map_err(|_| Error::Memory)?;
                parts.push(part);
            }
        }
    }
    if folder {
        parts.push("");
    }
    Ok(format!("/{}", parts.join("/")))
}

#[cfg(test)]
mod tests;
