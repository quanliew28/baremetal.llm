//! A request, checked so that nothing in it can start another line.

use crate::url::{copy, Url};
use crate::Error;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write};

pub const MAX_HEADERS: usize = 32;
pub const MAX_HEADER_NAME: usize = 64;
pub const MAX_HEADER_VALUE: usize = 8192;
/// The request line and all headers.
pub const MAX_REQUEST_HEAD: usize = 16 * 1024;
/// A body given whole; a longer one is streamed.
pub const MAX_WHOLE_BODY: usize = 16 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Head,
    Post,
    Put,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Head => "HEAD",
            Self::Post => "POST",
            Self::Put => "PUT",
        }
    }

    /// May be sent again without changing anything.
    pub fn repeatable(self) -> bool {
        matches!(self, Self::Get | Self::Head)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub enum Body {
    Empty,
    Whole(Vec<u8>),
    /// This many bytes, given to [`crate::Exchange::supply`] as they go out.
    Streamed(u64),
}

impl fmt::Debug for Body {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Body({} bytes)", self.len())
    }
}

impl Body {
    pub fn len(&self) -> u64 {
        match self {
            Self::Empty => 0,
            Self::Whole(bytes) => bytes.len() as u64,
            Self::Streamed(len) => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Header {
    pub name: String,
    pub value: String,
    /// Never shown, and not carried to another origin.
    pub secret: bool,
}

impl fmt::Debug for Header {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = if self.secret { "…" } else { &self.value };
        write!(f, "{}: {value}", self.name)
    }
}

#[derive(Clone)]
pub struct Request {
    pub method: Method,
    pub url: Url,
    pub(crate) headers: Vec<Header>,
    pub(crate) body: Body,
    pub(crate) accept_compressed: bool,
}

impl fmt::Debug for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:?}", self.method.name(), self.url)?;
        for h in &self.headers {
            write!(f, " [{h:?}]")?;
        }
        write!(f, " body {}", self.body.len())
    }
}

/// Headers that this crate writes itself.
const OWN: [&str; 4] = ["host", "content-length", "transfer-encoding", "connection"];
/// Secret even when added as ordinary ones.
const ALWAYS_SECRET: [&str; 3] = ["authorization", "proxy-authorization", "cookie"];

fn is_token(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_HEADER_NAME
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn is_value(value: &str) -> bool {
    value.len() <= MAX_HEADER_VALUE && value.bytes().all(|b| b == b'\t' || !b.is_ascii_control())
}

impl Request {
    pub fn new(method: Method, url: Url) -> Self {
        Self {
            method,
            url,
            headers: Vec::new(),
            body: Body::Empty,
            accept_compressed: false,
        }
    }

    pub fn get(url: Url) -> Self {
        Self::new(Method::Get, url)
    }

    fn add(&mut self, name: &str, value: &str, secret: bool) -> Result<(), Error> {
        let own = OWN.iter().any(|o| name.eq_ignore_ascii_case(o));
        if own || !is_token(name) || !is_value(value) {
            return Err(Error::BadRequest);
        }
        if self.headers.len() >= MAX_HEADERS {
            return Err(Error::BadRequest);
        }
        let secret = secret || ALWAYS_SECRET.iter().any(|s| name.eq_ignore_ascii_case(s));
        let header = Header {
            name: copy(name)?,
            value: copy(value)?,
            secret,
        };
        self.headers.try_reserve(1).map_err(|_| Error::Memory)?;
        self.headers.push(header);
        Ok(())
    }

    pub fn header(&mut self, name: &str, value: &str) -> Result<(), Error> {
        self.add(name, value, false)
    }

    pub fn secret(&mut self, name: &str, value: &str) -> Result<(), Error> {
        self.add(name, value, true)
    }

    pub fn headers(&self) -> &[Header] {
        &self.headers
    }

    /// Bytes `from` to `to`, both counted; to the end without `to`.
    pub fn range(&mut self, from: u64, to: Option<u64>) -> Result<(), Error> {
        let mut value = String::new();
        match to {
            Some(to) if to < from => return Err(Error::BadRequest),
            Some(to) => write!(value, "bytes={from}-{to}"),
            None => write!(value, "bytes={from}-"),
        }
        .map_err(|_| Error::Memory)?;
        self.header("Range", &value)
    }

    pub fn if_range(&mut self, validator: &str) -> Result<(), Error> {
        self.header("If-Range", validator)
    }

    pub fn if_none_match(&mut self, etag: &str) -> Result<(), Error> {
        self.header("If-None-Match", etag)
    }

    pub fn body(&mut self, body: Body) -> Result<(), Error> {
        if matches!(&body, Body::Whole(bytes) if bytes.len() > MAX_WHOLE_BODY) {
            return Err(Error::BadRequest);
        }
        self.body = body;
        Ok(())
    }

    /// Takes a compressed response as it comes; nothing here unpacks it.
    pub fn accept_compressed(&mut self) {
        self.accept_compressed = true;
    }

    /// The request line and headers as they go out.
    pub(crate) fn head_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = String::new();
        out.try_reserve(1024).map_err(|_| Error::Memory)?;
        let query = self.url.query.as_deref();
        let length = self.url.path.len()
            + query.map_or(0, str::len)
            + self
                .headers
                .iter()
                .map(|h| h.name.len() + h.value.len() + 4)
                .sum::<usize>();
        if length > MAX_REQUEST_HEAD - 512 {
            return Err(Error::BadRequest);
        }
        out.try_reserve(length + 512).map_err(|_| Error::Memory)?;
        let w = &mut out;
        let fail = |_| Error::Memory;
        write!(w, "{} {}", self.method.name(), self.url.path).map_err(fail)?;
        if let Some(query) = query {
            write!(w, "?{query}").map_err(fail)?;
        }
        write!(
            w,
            " HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            self.url.authority()
        )
        .map_err(fail)?;
        let wants_length = matches!(self.method, Method::Post | Method::Put);
        if wants_length || !self.body.is_empty() {
            write!(w, "Content-Length: {}\r\n", self.body.len()).map_err(fail)?;
        }
        let has = |name: &str| {
            self.headers
                .iter()
                .any(|h| h.name.eq_ignore_ascii_case(name))
        };
        if !self.accept_compressed && !has("accept-encoding") {
            w.push_str("Accept-Encoding: identity\r\n");
        }
        for h in &self.headers {
            write!(w, "{}: {}\r\n", h.name, h.value).map_err(fail)?;
        }
        w.push_str("\r\n");
        Ok(out.into_bytes())
    }
}

#[cfg(test)]
mod tests;
