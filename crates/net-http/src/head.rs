//! The status line and headers of a response.

use crate::{Error, Protocol};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// The whole head, the empty line included.
pub const MAX_HEAD: usize = 32 * 1024;
pub const MAX_RESPONSE_HEADERS: usize = 100;

pub struct Head {
    pub status: u16,
    /// The `x` of `HTTP/1.x`.
    pub minor: u8,
    headers: Vec<(String, String)>,
}

/// Names only: `Location` and cookies can be secrets.
impl fmt::Debug for Head {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Head {}", self.status)?;
        for (name, _) in &self.headers {
            write!(f, " {name}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentRange {
    pub start: u64,
    /// The last byte, counted.
    pub end: u64,
    pub total: Option<u64>,
}

/// Only digits: no sign, no space, no overflow.
pub(crate) fn number(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn text(bytes: &[u8]) -> Result<String, Error> {
    let mut out = String::new();
    // Every byte as one character, so nothing is lost or refused.
    let wide = bytes.iter().filter(|b| !b.is_ascii()).count();
    out.try_reserve_exact(bytes.len() + wide)
        .map_err(|_| Error::Memory)?;
    out.extend(bytes.iter().map(|&b| char::from(b)));
    Ok(out)
}

const BAD: Error = Error::Protocol(Protocol::BadHead);

impl Head {
    /// From bytes that end with the empty line. The caller has refused bare CR,
    /// bare LF and NUL.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Head, Error> {
        let bytes = bytes.strip_suffix(b"\r\n\r\n").ok_or(BAD)?;
        let mut lines = bytes.split(|&b| b == b'\n').map(|l| {
            let l: &[u8] = l.strip_suffix(b"\r").unwrap_or(l);
            l
        });
        let status = lines.next().ok_or(BAD)?;
        let rest = status
            .strip_prefix(b"HTTP/1.")
            .ok_or(Error::Protocol(Protocol::Version))?;
        let [minor @ (b'0' | b'1'), b' ', a @ b'1'..=b'9', b @ b'0'..=b'9', c @ b'0'..=b'9', tail @ ..] =
            rest
        else {
            return Err(BAD);
        };
        if !matches!(tail.first(), None | Some(b' ')) {
            return Err(BAD);
        }
        let digit = |d: &u8| u16::from(d - b'0');
        let mut head = Head {
            status: digit(a) * 100 + digit(b) * 10 + digit(c),
            minor: minor - b'0',
            headers: Vec::new(),
        };
        for line in lines {
            // Folded lines are refused with the rest.
            let colon = line.iter().position(|&b| b == b':').ok_or(BAD)?;
            let (name, value) = line.split_at(colon);
            let token = |&b: &u8| b.is_ascii_graphic() && !b"\"(),/;<=>?@[\\]{}".contains(&b);
            if name.is_empty() || !name.iter().all(token) {
                return Err(BAD);
            }
            let value = value[1..].trim_ascii();
            if head.headers.len() >= MAX_RESPONSE_HEADERS {
                return Err(Error::Protocol(Protocol::HeadTooLong));
            }
            head.headers.try_reserve(1).map_err(|_| Error::Memory)?;
            head.headers.push((text(name)?, text(value)?));
        }
        Ok(head)
    }

    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.headers
            .iter()
            .filter(move |(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// The first of that name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// `Content-Length`; repeats must agree.
    pub fn length(&self) -> Result<Option<u64>, Error> {
        let mut found = None;
        for value in self.all("content-length") {
            let n = number(value).ok_or(Error::Protocol(Protocol::BadLength))?;
            if found.is_some_and(|f| f != n) {
                return Err(Error::Protocol(Protocol::Framing));
            }
            found = Some(n);
        }
        Ok(found)
    }

    /// `Content-Range: bytes S-E/T`, if it is there and makes sense.
    pub fn content_range(&self) -> Option<ContentRange> {
        let value = self.header("content-range")?.strip_prefix("bytes ")?;
        let (range, total) = value.split_once('/')?;
        let (start, end) = range.split_once('-')?;
        let range = ContentRange {
            start: number(start)?,
            end: number(end)?,
            total: match total {
                "*" => None,
                total => Some(number(total)?),
            },
        };
        let fits = range.total.is_none_or(|t| range.end < t);
        (range.start <= range.end && fits).then_some(range)
    }

    /// The `ETag` if it is a strong one.
    pub fn strong_etag(&self) -> Option<&str> {
        let tag = self.header("etag")?;
        (tag.len() >= 2 && tag.starts_with('"') && tag.ends_with('"')).then_some(tag)
    }

    /// `Retry-After` in milliseconds. A date needs the time of day.
    pub fn retry_after_ms(&self, unix_s: Option<u64>) -> Option<u64> {
        let value = self.header("retry-after")?;
        let seconds = match number(value) {
            Some(s) => s,
            None => http_date(value)?.saturating_sub(unix_s?),
        };
        Some(seconds.saturating_mul(1000))
    }
}

/// `Sun, 06 Nov 1994 08:49:37 GMT` in seconds since 1970.
fn http_date(text: &str) -> Option<u64> {
    let mut words = text.split(' ').skip(1);
    let day = number(words.next()?)?;
    let month = words.next()?;
    let month = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    .iter()
    .position(|&m| m == month)? as u64
        + 1;
    let year = number(words.next()?)?;
    let mut clock = words.next()?.split(':').map(number);
    let (h, m, s) = (clock.next()??, clock.next()??, clock.next()??);
    if words.next() != Some("GMT") || !(1970..=9999).contains(&year) {
        return None;
    }
    if !(1..=31).contains(&day) || h > 23 || m > 59 || s > 60 {
        return None;
    }
    // Days from 1970, counting years from March.
    let y = if month < 3 { year - 1 } else { year };
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let days = y * 365 + y / 4 - y / 100 + y / 400 + of_year - 719_468;
    Some(days * 86_400 + h * 3600 + m * 60 + s)
}

#[cfg(test)]
mod tests;
